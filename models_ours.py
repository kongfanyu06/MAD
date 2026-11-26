"""MAD architecture (paper Sections III-C--E); MISA name kept for CLI compatibility."""
import math

import torch
from torch import nn
from transformers import BertModel


def masked_mean(tensor, mask, dim):
    mask = mask.to(tensor.dtype)
    return (tensor * mask).sum(dim) / mask.sum(dim).clamp_min(1)


def masked_max(tensor, mask, dim):
    return tensor.masked_fill(~mask.bool(), -torch.inf).max(dim)


def make_encoder(size, heads, layers, dropout):
    layer = nn.TransformerEncoderLayer(size, heads, dim_feedforward=4 * size,
                                       dropout=dropout, activation='gelu', norm_first=True)
    return nn.TransformerEncoder(layer, layers, norm=nn.LayerNorm(size))


class TemporalEncoder(nn.Module):
    """Time-major inputs; sinusoidal positions and padding-aware utterance pooling."""
    def __init__(self, input_size, size, heads, layers, dropout):
        super().__init__()
        self.input_projection = nn.Linear(input_size, size)
        self.encoder = make_encoder(size, heads, layers, dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, sequence, lengths):
        h = self.input_projection(sequence)
        steps, batch, size = h.shape
        positions = torch.arange(steps, device=h.device, dtype=h.dtype).unsqueeze(1)
        rates = torch.exp(torch.arange(0, size, 2, device=h.device, dtype=h.dtype)
                          * (-math.log(10000.0) / size))
        pe = torch.zeros(steps, size, device=h.device, dtype=h.dtype)
        pe[:, 0::2] = torch.sin(positions * rates)
        pe[:, 1::2] = torch.cos(positions * rates[:size // 2])
        if lengths.numel() != batch or (lengths <= 0).any() or (lengths > steps).any():
            raise ValueError('Sequence lengths must be in [1, sequence length].')
        padding = torch.arange(steps, device=h.device)[None, :] >= lengths.to(h.device)[:, None]
        h = self.encoder(self.dropout(h + pe[:, None]), src_key_padding_mask=padding)
        return masked_mean(h, (~padding).T.unsqueeze(-1), dim=0)


class JointSpecificEncoder(nn.Module):
    """Eq. 6: independent MLPs and branch embeddings, jointly encoded as two tokens."""
    def __init__(self, size, heads, layers, dropout):
        super().__init__()
        self.affective = nn.Sequential(nn.Linear(size, size), nn.GELU())
        self.irrelevant = nn.Sequential(nn.Linear(size, size), nn.GELU())
        self.branch_embeddings = nn.Parameter(torch.empty(2, 1, size))
        nn.init.normal_(self.branch_embeddings, std=0.02)
        self.encoder = make_encoder(size, heads, layers, dropout)

    def forward(self, features):
        tokens = torch.stack((self.affective(features), self.irrelevant(features)))
        tokens = self.encoder(tokens + self.branch_embeddings)
        return tokens[0], tokens[1]


class InteractionAlignment(nn.Module):
    """One branch attends to all four representations (Eqs. 14--17)."""
    def __init__(self, size, dropout):
        super().__init__()
        self.query = nn.Linear(size, size, bias=False)
        self.key = nn.Linear(size, size, bias=False)
        self.value = nn.Linear(size, size, bias=False)
        self.residual_norm = nn.LayerNorm(size)
        self.ffn_norm = nn.LayerNorm(size)
        self.ffn = nn.Sequential(nn.Linear(size, 4 * size), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(4 * size, size))

    def forward(self, branch, all_features):
        logits = torch.einsum('bd,bkd->bk', self.query(branch), self.key(all_features))
        context = torch.einsum('bk,bkd->bd', logits.softmax(-1), self.value(all_features))
        aligned = self.residual_norm(branch + context)
        return aligned + self.ffn(self.ffn_norm(aligned))


class AdaptiveAttentionFusion(nn.Module):
    def __init__(self, size, dropout):
        super().__init__()
        self.alignment = nn.ModuleList([InteractionAlignment(size, dropout) for _ in range(4)])
        self.score = nn.Sequential(nn.Linear(size, size), nn.Tanh(), nn.Linear(size, 1, bias=False))

    def forward(self, shared_t, shared_v, shared_a, private_t, private_v, private_a):
        # Paper order: invariant sum, visual, acoustic, text.
        features = torch.stack((shared_t + shared_v + shared_a, private_v, private_a, private_t), dim=1)
        aligned = torch.stack([block(features[:, i], features)
                               for i, block in enumerate(self.alignment)], dim=1)
        weights = self.score(aligned).softmax(dim=1)
        return (weights * aligned).sum(dim=1), weights.squeeze(-1)


class MISA(nn.Module):
    """MAD implementation, preserving the historical ours forward tuple contract."""
    def __init__(self, config):
        super().__init__()
        self.config = config
        if not getattr(config, 'use_cmd_sim', True):
            raise ValueError('MAD uses CMD consistency; set --use_cmd_sim True.')
        size = self.hidden_size = config.hidden_size
        heads = getattr(config, 'ours_attention_heads', 2)
        layers = getattr(config, 'ours_encoder_layers', 8)
        specific_layers = getattr(config, 'ours_specific_layers', 8)
        shared_layers = getattr(config, 'ours_shared_layers', 1)
        dropout = config.dropout
        if size % heads:
            raise ValueError('hidden_size must be divisible by ours_attention_heads')
        if config.use_bert:
            self.bertmodel = BertModel.from_pretrained('bert-base-uncased')
            text_size = self.bertmodel.config.hidden_size
        else:
            self.embed = nn.Embedding(len(config.word2id), config.embedding_size)
            self.text_encoder = TemporalEncoder(config.embedding_size, size, heads, layers, dropout)
            text_size = size
        self.visual_encoder = TemporalEncoder(config.visual_size, size, heads, layers, dropout)
        self.acoustic_encoder = TemporalEncoder(config.acoustic_size, size, heads, layers, dropout)
        def project(input_size):
            return nn.Sequential(nn.Linear(input_size, size), config.activation(), nn.LayerNorm(size))
        self.project_t = project(text_size)
        self.project_v = project(size)
        self.project_a = project(size)
        self.shared = make_encoder(size, heads, shared_layers, dropout)
        self.private_t = JointSpecificEncoder(size, heads, specific_layers, dropout)
        self.private_v = JointSpecificEncoder(size, heads, specific_layers, dropout)
        self.private_a = JointSpecificEncoder(size, heads, specific_layers, dropout)
        # All three components participate in reconstruction (Eq. 11).
        self.recon_t = nn.Linear(3 * size, size)
        self.recon_v = nn.Linear(3 * size, size)
        self.recon_a = nn.Linear(3 * size, size)
        self.adaptive_fusion = AdaptiveAttentionFusion(size, dropout)
        self.fusion = nn.Sequential(nn.Linear(size, size), config.activation(), nn.Dropout(dropout),
                                    nn.Linear(size, config.num_classes))
        self.classifier = nn.Sequential(nn.Linear(3 * size, size), config.activation(), nn.Dropout(dropout),
                                        nn.Linear(size, config.num_classes))
        # Uniform fixed prior by default; solver replaces it with the training-set prior.
        self.register_buffer('noise_class_prior', torch.full((config.num_classes,), 1.0 / config.num_classes))

    def shared_private(self, utterance_t, utterance_v, utterance_a):
        for modality, utterance in zip(('t', 'v', 'a'), (utterance_t, utterance_v, utterance_a)):
            features = getattr(self, 'project_' + modality)(utterance)
            setattr(self, 'utt_' + modality + '_orig', features)
            specific, noise = getattr(self, 'private_' + modality)(features)
            setattr(self, 'utt_private_' + modality, specific)
            setattr(self, 'utt_noise_' + modality, noise)
            # Separate calls share weights but never attend across batch examples or modalities.
            setattr(self, 'utt_shared_' + modality, self.shared(features.unsqueeze(0)).squeeze(0))

    def reconstruct(self):
        for modality in ('t', 'v', 'a'):
            components = torch.cat([getattr(self, prefix + modality)
                                    for prefix in ('utt_shared_', 'utt_private_', 'utt_noise_')], dim=-1)
            setattr(self, 'utt_' + modality, components)
            setattr(self, 'utt_' + modality + '_recon', getattr(self, 'recon_' + modality)(components))

    def forward(self, sentences, video, acoustic, lengths, bert_sent, bert_sent_type, bert_sent_mask,
                bert_inputs_embeds=None):
        if self.config.use_bert:
            inputs = {'input_ids': bert_sent} if bert_inputs_embeds is None else {'inputs_embeds': bert_inputs_embeds}
            text = self.bertmodel(attention_mask=bert_sent_mask, token_type_ids=bert_sent_type, **inputs)[0]
            text = masked_mean(text, bert_sent_mask.unsqueeze(-1), dim=1)
        else:
            text = self.text_encoder(self.embed(sentences), lengths)
        self.shared_private(text, self.visual_encoder(video, lengths), self.acoustic_encoder(acoustic, lengths))
        self.reconstruct()
        private = [getattr(self, 'utt_private_' + m) for m in ('t', 'v', 'a')]
        shared = [getattr(self, 'utt_shared_' + m) for m in ('t', 'v', 'a')]
        noise = [getattr(self, 'utt_noise_' + m) for m in ('t', 'v', 'a')]
        fused, self.attention_weights = self.adaptive_fusion(*shared, *private)
        prediction = self.fusion(fused)
        if self.config.is_train:
            return prediction, self.classifier(torch.cat(noise, dim=-1))
        return (prediction, *private, *shared, *noise)


MAD = MISA
