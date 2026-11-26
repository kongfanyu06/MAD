import os
import math
import csv
import html
from math import isnan
import re
import pickle
import numpy as np
from tqdm import tqdm
from tqdm import tqdm_notebook
from sklearn.metrics import classification_report, accuracy_score, f1_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import precision_recall_fscore_support
from scipy.special import expit

import torch
import torch.nn as nn
from torch.nn import functional as F

torch.manual_seed(123)
torch.cuda.manual_seed_all(123)

from utils import time_desc_decorator, MSE
import models_ours
from time import perf_counter
from losses_ours import HSIC, NormalizedCMD, noise_objective

class Solver(object):
    def __init__(self, train_config, dev_config, test_config, train_data_loader, dev_data_loader, test_data_loader,
                 is_train=True, model=None):

        self.train_config = train_config
        self.epoch_i = 0
        self.train_data_loader = train_data_loader
        self.dev_data_loader = dev_data_loader
        self.test_data_loader = test_data_loader
        self.is_train = is_train
        self.model = model

    def _to_device(self, tensor):
        return tensor.to(next(self.model.parameters()).device)

    @time_desc_decorator('Build Graph')
    def build(self, cuda=True):

        if self.model is None:
            self.model = getattr(models_ours, self.train_config.model)(self.train_config)

        # Final list
        for name, param in self.model.named_parameters():

            if 'weight_hh' in name:
                nn.init.orthogonal_(param)
            print('\t' + name, param.requires_grad)

        # Initialize weight of Embedding matrix with Glove embeddings
        if not self.train_config.use_bert:
            if self.train_config.pretrained_emb is not None:
                self.model.embed.weight.data = self.train_config.pretrained_emb
            self.model.embed.weight.requires_grad = False

        if torch.cuda.is_available() and cuda:
            self.model.cuda()

        if self.is_train:
            self.optimizer = self.train_config.optimizer(
                filter(lambda p: p.requires_grad, self.model.parameters()),
                lr=self.train_config.learning_rate)

    @time_desc_decorator('Training Start!')
    def train(self):
        curr_patience = patience = self.train_config.patience
        num_trials = 1

        # self.criterion = criterion = nn.L1Loss(reduction="mean")
        if self.train_config.data in ("ur_funny", "meld"):
            self.criterion = criterion = nn.CrossEntropyLoss(reduction="mean")
        else:  # mosi and mosei are regression datasets
            self.criterion = criterion = nn.MSELoss(reduction="mean")


        self.loss_diff = HSIC()
        self.loss_recon = MSE()
        self.loss_cmd = NormalizedCMD()
        self._set_noise_class_prior()

        best_valid_loss = float('inf')
        lr_scheduler = torch.optim.lr_scheduler.ExponentialLR(self.optimizer, gamma=0.5)

        train_losses = []
        valid_losses = []

        for e in range(self.train_config.n_epoch):
            self.model.train()

            train_loss_cls, train_loss_noise, train_loss_sim, train_loss_diff_p, train_loss_diff = [], [], [], [], []
            train_loss_recon = []
            train_loss_sp = []
            train_loss = []
            start_time = perf_counter()
            for batch in self.train_data_loader:
                self.model.zero_grad()
                t, v, a, y, l, bert_sent, bert_sent_type, bert_sent_mask, *_ = batch
                if self.train_config.data in ("ur_funny", "meld"):
                    y = y.to(torch.long)
                batch_size = t.size(0)
                t = self._to_device(t)
                v = self._to_device(v)
                a = self._to_device(a)
                y = self._to_device(y)
                l = self._to_device(l)
                bert_sent = self._to_device(bert_sent)
                bert_sent_type = self._to_device(bert_sent_type)
                bert_sent_mask = self._to_device(bert_sent_mask)

                y_tilde, noise = self.model(t, v, a, l, bert_sent, bert_sent_type, bert_sent_mask)

                if self.train_config.data in ("ur_funny", "meld"):
                    y = y.reshape(-1)

                cls_loss = criterion(y_tilde, y)
                noise_lose = noise_objective(noise, y, self.model.noise_class_prior)
                diff_loss = self.get_diff_loss()
                recon_loss = self.get_recon_loss()
                cmd_loss = self.get_cmd_loss()

                similarity_loss = cmd_loss

                loss = cls_loss + \
                       self.train_config.noise_weight * noise_lose + \
                       self.train_config.diff_weight * diff_loss + \
                       self.train_config.sim_weight * similarity_loss + \
                       self.train_config.recon_weight * recon_loss

                loss.backward()

                torch.nn.utils.clip_grad_value_([param for param in self.model.parameters() if param.requires_grad],
                                                self.train_config.clip)
                self.optimizer.step()

                train_loss_cls.append(cls_loss.item())
                train_loss_noise.append(noise_lose.item())
                train_loss_diff.append(diff_loss.item())
                train_loss_recon.append(recon_loss.item())
                train_loss.append(loss.item())
                train_loss_sim.append(similarity_loss.item())
            if next(self.model.parameters()).is_cuda:
                torch.cuda.synchronize()
            curr_time = (perf_counter() - start_time) * 1000  # 毫秒
            print("train:", curr_time)
            train_losses.append(train_loss)
            print(
                f"Training loss: {round(np.mean(train_loss), 4)},"
                f"{round(np.mean(train_loss_cls), 4)},"
                f"{round(np.mean(train_loss_noise), 4)},"
                f"{round(np.mean(train_loss_diff), 4)},"
                f"{round(np.mean(train_loss_recon), 4)},"
                f"{round(np.mean(train_loss_sim), 4)}")

            valid_loss, valid_acc = self.eval(mode="dev")

            print(f"Current patience: {curr_patience}, current trial: {num_trials}.")
            if valid_loss <= best_valid_loss:
                best_valid_loss = valid_loss
                print("Found new best model on dev set!")
                if not os.path.exists('checkpoints'): os.makedirs('checkpoints')
                torch.save(self.model.state_dict(), f'checkpoints/model_{self.train_config.name}.std')
                torch.save(self.optimizer.state_dict(), f'checkpoints/optim_{self.train_config.name}.std')
                curr_patience = patience
            else:
                curr_patience -= 1
                if curr_patience <= -1:
                    print("Running out of patience, loading previous best model.")
                    num_trials -= 1
                    curr_patience = patience
                    self.model.load_state_dict(torch.load(f'checkpoints/model_{self.train_config.name}.std', map_location=next(self.model.parameters()).device))
                    self.optimizer.load_state_dict(torch.load(f'checkpoints/optim_{self.train_config.name}.std', map_location=next(self.model.parameters()).device))
                    lr_scheduler.step()
                    print(f"Current learning rate: {self.optimizer.state_dict()['param_groups'][0]['lr']}")

            if num_trials <= 0:
                print("Running out of patience, early stopping.")
                break

        self.eval(mode="test", to_print=True)

    def eval(self, mode=None, to_print=False):
        assert (mode is not None)
        curr_patience = patience = self.train_config.patience
        num_trials = 1

        # self.criterion = criterion = nn.L1Loss(reduction="mean")
        if self.train_config.data in ("ur_funny", "meld"):
            self.criterion = criterion = nn.CrossEntropyLoss(reduction="mean")
        else:  # mosi and mosei are regression datasets
            self.criterion = criterion = nn.MSELoss(reduction="mean")

        self.model.eval()

        y_true, y_pred = [], []
        eval_loss, eval_loss_diff = [], []

        if mode == "dev":
            dataloader = self.dev_data_loader
        elif mode == "test":
            dataloader = self.test_data_loader

            if to_print:
                self.model.load_state_dict(torch.load(
                    f'checkpoints/model_{self.train_config.name}.std', map_location=next(self.model.parameters()).device))

        def count_parameters(model):
            total_params = sum(p.numel() for p in model.parameters())
            trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"总参数量: {total_params / 1e6:.2f} M")
            print(f"可训练参数量: {trainable_params / 1e6:.2f} M")
            return total_params, trainable_params

        count_parameters(self.model)

        with torch.no_grad():
            train_loss_cls, train_loss_noise, train_loss_sim, train_loss_diff_p, train_loss_diff = [], [], [], [], []
            train_loss_recon = []
            train_loss_sp = []
            train_loss = []

            timings = []
            is_cal_gflops = False
            for batch in dataloader:
                self.model.zero_grad()
                t, v, a, y, l, bert_sent, bert_sent_type, bert_sent_mask, *_ = batch
                if self.train_config.data in ("ur_funny", "meld"):
                    y = y.to(torch.long)
                t = self._to_device(t)
                v = self._to_device(v)
                a = self._to_device(a)
                y = self._to_device(y)
                l = self._to_device(l)
                bert_sent = self._to_device(bert_sent)
                bert_sent_type = self._to_device(bert_sent_type)
                bert_sent_mask = self._to_device(bert_sent_mask)

                start_time = perf_counter()
                if self.model.config.is_train:
                    y_tilde, noise = self.model(t, v, a, l, bert_sent, bert_sent_type, bert_sent_mask)
                else:
                    y_tilde, _, _, _, _, _, _, _, _, _ = self.model(t, v, a, l, bert_sent, bert_sent_type, bert_sent_mask)

                if next(self.model.parameters()).is_cuda:
                    torch.cuda.synchronize()
                curr_time = (perf_counter() - start_time) * 1000  # 毫秒
                timings.append(curr_time / y.size(0))

                if self.train_config.data in ("ur_funny", "meld"):
                    y = y.reshape(-1)

                cls_loss = criterion(y_tilde, y)

                loss = cls_loss

                train_loss_cls.append(cls_loss.item())
                train_loss.append(loss.item())

                eval_loss.append(cls_loss.item())
                y_pred.append(y_tilde.detach().cpu().numpy())
                y_true.append(y.detach().cpu().numpy())
            print(f"{mode} task loss: {np.mean(train_loss):.4f}")

        avg_time = sum(timings) / len(timings)
        print(f"平均推理时间: {avg_time:.3f} ms")

        eval_loss = np.mean(eval_loss)
        y_true = np.concatenate(y_true, axis=0).reshape(-1)
        y_pred = np.concatenate(y_pred, axis=0)
        if self.train_config.data not in ('ur_funny', 'meld'):
            y_pred = y_pred.reshape(-1)

        accuracy = self.calc_metrics(y_true, y_pred, mode, to_print)
        if mode == "test" and to_print and getattr(self.train_config, "explain", False):
            self.explain_text_attributions(dataloader)

        return eval_loss, accuracy

    def eval_and_save_feature(self, mode=None, to_print=False):
        assert (mode is not None)
        curr_patience = patience = self.train_config.patience
        num_trials = 1

        # self.criterion = criterion = nn.L1Loss(reduction="mean")
        if self.train_config.data in ("ur_funny", "meld"):
            self.criterion = criterion = nn.CrossEntropyLoss(reduction="mean")
        else:  # mosi and mosei are regression datasets
            self.criterion = criterion = nn.MSELoss(reduction="mean")

        self.model.eval()

        y_true, y_pred = [], []
        eval_loss, eval_loss_diff = [], []

        if mode == "dev":
            dataloader = self.dev_data_loader
        elif mode == "test":
            dataloader = self.test_data_loader

            if to_print:
                self.model.load_state_dict(torch.load(
                    f'checkpoints/model_{self.train_config.name}.std', map_location=next(self.model.parameters()).device))

        # utt_private_t_all, utt_private_v_all, utt_private_a_all, utt_shared_t_all, utt_shared_v_all, utt_shared_a_all = [], [], [], [], [], []
        feature_all = []
        y_label_all = []
        with ((torch.no_grad())):

            for batch in dataloader:
                self.model.zero_grad()
                t, v, a, y, l, bert_sent, bert_sent_type, bert_sent_mask, *_ = batch
                if self.train_config.data in ("ur_funny", "meld"):
                    y = y.to(torch.long)
                data_size = y.shape[0]
                t = self._to_device(t)
                v = self._to_device(v)
                a = self._to_device(a)
                y = self._to_device(y)
                l = self._to_device(l)
                bert_sent = self._to_device(bert_sent)
                bert_sent_type = self._to_device(bert_sent_type)
                bert_sent_mask = self._to_device(bert_sent_mask)

                y_tilde, utt_private_t, utt_private_v, utt_private_a, utt_shared_t, utt_shared_v, utt_shared_a, utt_noise_t, utt_noise_v, utt_noise_a = self.model(
                    t, v, a, l, bert_sent, bert_sent_type, bert_sent_mask)

                feature_batch = np.vstack((utt_private_t.cpu(), utt_private_v.cpu(), utt_private_a.cpu(),
                                           utt_shared_t.cpu(), utt_shared_v.cpu(), utt_shared_a.cpu(),
                                           utt_noise_t.cpu(), utt_noise_v.cpu(), utt_noise_a.cpu()))
                feature_all.append(feature_batch)

                y_label_batch = np.ones(data_size * 9)
                for i in range(9):
                    y_label_batch[data_size * i:data_size * (i + 1)] *= i
                y_label_all.append(y_label_batch)

                if self.train_config.data in ("ur_funny", "meld"):
                    y = y.reshape(-1)

                cls_loss = self.criterion(y_tilde, y)
                loss = cls_loss

                eval_loss.append(loss.item())
                y_pred.append(y_tilde.detach().cpu().numpy())
                y_true.append(y.detach().cpu().numpy())
        feature_all = np.vstack(feature_all)
        y_label_all = np.hstack(y_label_all)
        y_label_all = np.expand_dims(y_label_all, axis=1)
        merge = np.hstack((feature_all, y_label_all))
        # np.save(file="csv/" + self.train_config.data + "_ours.npy", arr=merge)
        np.save(file="csv/" + self.train_config.data + "_ours_fusion.npy", arr=merge)
        # np.save(file="csv/" + self.train_config.data + "_ours_noise.npy", arr=merge)
        eval_loss = np.mean(eval_loss)
        y_true = np.concatenate(y_true, axis=0).reshape(-1)
        y_pred = np.concatenate(y_pred, axis=0)
        if self.train_config.data not in ('ur_funny', 'meld'):
            y_pred = y_pred.reshape(-1)

        accuracy = self.calc_metrics(y_true, y_pred, mode, to_print)

        return eval_loss, accuracy

    def multiclass_acc(self, preds, truths):
        """
        Compute the multiclass accuracy w.r.t. groundtruth
        :param preds: Float array representing the predictions, dimension (N,)
        :param truths: Float/int array representing the groundtruth classes, dimension (N,)
        :return: Classification accuracy
        """
        return np.sum(np.round(preds) == np.round(truths)) / float(len(truths))

    def calc_metrics(self, y_true, y_pred, mode=None, to_print=False):
        """
        Metric scheme adapted from:
        https://github.com/yaohungt/Multimodal-Transformer/blob/master/src/eval_metrics.py
        """

        if self.train_config.data in ("ur_funny", "meld"):
            test_preds = np.argmax(y_pred, 1)
            test_truth = y_true

            if to_print:
                print("Weighted F1:", f1_score(test_truth, test_preds, average='weighted', zero_division=0))

            if to_print:
                print("Confusion Matrix (pos/neg) :")
                print(confusion_matrix(test_truth, test_preds))
                print("Classification Report (pos/neg) :")
                print(classification_report(test_truth, test_preds, digits=5, zero_division=0))
                print("Accuracy (pos/neg) ", accuracy_score(test_truth, test_preds))

            return accuracy_score(test_truth, test_preds)

        else:
            test_preds = y_pred
            test_truth = y_true

            non_zeros = np.array([i for i, e in enumerate(test_truth) if e != 0])

            test_preds_a7 = np.clip(test_preds, a_min=-3., a_max=3.)
            test_truth_a7 = np.clip(test_truth, a_min=-3., a_max=3.)
            test_preds_a5 = np.clip(test_preds, a_min=-2., a_max=2.)
            test_truth_a5 = np.clip(test_truth, a_min=-2., a_max=2.)

            mae = np.mean(np.absolute(test_preds - test_truth))  # Average L1 distance between preds and truths
            corr = np.corrcoef(test_preds, test_truth)[0][1]
            mult_a7 = self.multiclass_acc(test_preds_a7, test_truth_a7)
            mult_a5 = self.multiclass_acc(test_preds_a5, test_truth_a5)

            f_score = f1_score((test_truth[non_zeros] > 0), (test_preds[non_zeros] > 0), average='weighted', zero_division=0)

            # pos - neg
            binary_truth = (test_truth[non_zeros] > 0)
            binary_preds = (test_preds[non_zeros] > 0)

            if to_print:
                print("mae: ", mae)
                print("corr: ", corr)
                print("mult_acc: ", mult_a7)
                print("Weighted F1 (pos/neg):", f_score)
                print("Classification Report (pos/neg) :")
                print(classification_report(binary_truth, binary_preds, digits=5, zero_division=0))
                print("Accuracy (pos/neg) ", accuracy_score(binary_truth, binary_preds))

            # non-neg - neg
            binary_truth = (test_truth >= 0)
            binary_preds = (test_preds >= 0)

            if to_print:
                print("Weighted F1 (non-neg/neg):", f1_score(binary_truth, binary_preds, average='weighted', zero_division=0))
                print("Classification Report (non-neg/neg) :")
                print(classification_report(binary_truth, binary_preds, digits=5, zero_division=0))
                print("Accuracy (non-neg/neg) ", accuracy_score(binary_truth, binary_preds))

            return accuracy_score(binary_truth, binary_preds)

    def explain_text_attributions(self, dataloader):
        if not self.train_config.use_bert:
            raise ValueError("Text attribution currently supports --use_bert True only.")

        output_dir = os.path.abspath(os.path.join(self.train_config.explain_output_dir, self.train_config.data,
                                                  self.train_config.name))
        os.makedirs(output_dir, exist_ok=True)

        rows = []
        html_blocks = []
        explained = 0
        max_samples = self.train_config.explain_max_samples
        steps = self.train_config.explain_steps

        self.model.eval()
        with torch.backends.cudnn.flags(enabled=False):
            for batch in dataloader:
                if explained >= max_samples:
                    break

                t, v, a, y, l, bert_sent, bert_sent_type, bert_sent_mask, metadata = batch
                t = self._to_device(t)
                v = self._to_device(v)
                a = self._to_device(a)
                y = self._to_device(y)
                l = self._to_device(l)
                bert_sent = self._to_device(bert_sent)
                bert_sent_type = self._to_device(bert_sent_type)
                bert_sent_mask = self._to_device(bert_sent_mask)

                batch_size = bert_sent.size(0)
                for sample_i in range(batch_size):
                    if explained >= max_samples:
                        break

                    sample = self._slice_batch_for_explanation(
                        t, v, a, y, l, bert_sent, bert_sent_type, bert_sent_mask, sample_i)
                    sample_meta = self._slice_metadata(metadata, sample_i)
                    result = self._integrated_gradients_for_sample(*sample, steps=steps)
                    rows.extend(self._attribution_rows(explained, sample_meta, result))
                    html_blocks.append(self._attribution_html(explained, sample_meta, result))
                    explained += 1

        csv_path = os.path.join(output_dir, "explanations.csv")
        html_path = os.path.join(output_dir, "explanations.html")
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=[
                "sample_index", "sample_id", "text", "predicted_label", "target_label",
                "token_index", "token", "task_attr", "noise_attr", "task_attr_norm", "noise_attr_norm"])
            writer.writeheader()
            writer.writerows(rows)

        with open(html_path, "w", encoding="utf-8") as f:
            f.write(self._wrap_attribution_html(html_blocks))

        print(f"Saved text attribution CSV to {csv_path}")
        print(f"Saved text attribution HTML to {html_path}")

    def _slice_batch_for_explanation(self, t, v, a, y, l, bert_sent, bert_sent_type, bert_sent_mask, sample_i):
        return (
            t[:, sample_i:sample_i + 1].contiguous(),
            v[:, sample_i:sample_i + 1].contiguous(),
            a[:, sample_i:sample_i + 1].contiguous(),
            y[sample_i:sample_i + 1].contiguous(),
            l[sample_i:sample_i + 1].contiguous(),
            bert_sent[sample_i:sample_i + 1].contiguous(),
            bert_sent_type[sample_i:sample_i + 1].contiguous(),
            bert_sent_mask[sample_i:sample_i + 1].contiguous(),
        )

    def _slice_metadata(self, metadata, sample_i):
        if not metadata:
            return {"text": "", "sample_id": str(sample_i)}
        return {
            "text": metadata.get("documents", [""])[sample_i],
            "sample_id": metadata.get("sample_ids", [str(sample_i)])[sample_i],
        }

    def _integrated_gradients_for_sample(self, t, v, a, y, l, bert_sent, bert_sent_type, bert_sent_mask, steps=24):
        embedding_layer = self.model.bertmodel.embeddings.word_embeddings
        input_embeds = embedding_layer(bert_sent).detach()
        baseline = torch.zeros_like(input_embeds)
        delta = input_embeds - baseline
        task_grads = torch.zeros_like(input_embeds)
        noise_grads = torch.zeros_like(input_embeds)

        with torch.no_grad():
            outputs = self.model(t, v, a, l, bert_sent, bert_sent_type, bert_sent_mask)
            task_logits = outputs[0]
            predicted_label = self._predicted_label(task_logits)
            target_label = self._target_label(task_logits, predicted_label)

        for step in range(1, steps + 1):
            scaled_embeds = (baseline + float(step) / steps * delta).detach()
            scaled_embeds.requires_grad_(True)

            outputs = self.model(t, v, a, l, bert_sent, bert_sent_type, bert_sent_mask,
                                 bert_inputs_embeds=scaled_embeds)
            task_logits = outputs[0]
            noise_logits = self.model.classifier(torch.cat([getattr(self.model, 'utt_noise_' + m)
                                                             for m in ('t', 'v', 'a')], dim=1))

            task_score = self._select_score(task_logits, target_label)
            noise_score = self._select_score(noise_logits, target_label)

            self.model.zero_grad()
            if scaled_embeds.grad is not None:
                scaled_embeds.grad.zero_()
            task_score.backward(retain_graph=True)
            task_grads += scaled_embeds.grad.detach()

            scaled_embeds.grad.zero_()
            noise_score.backward()
            noise_grads += scaled_embeds.grad.detach()

        task_attr = (delta * task_grads / steps).sum(dim=-1).squeeze(0)
        noise_attr = (delta * noise_grads / steps).sum(dim=-1).squeeze(0)

        valid_positions = bert_sent_mask.squeeze(0).bool()
        token_ids = bert_sent.squeeze(0)[valid_positions].detach().cpu().tolist()
        from data_loader import bert_tokenizer
        tokens = bert_tokenizer.convert_ids_to_tokens(token_ids)

        task_attr = task_attr[valid_positions].detach().cpu().numpy()
        noise_attr = noise_attr[valid_positions].detach().cpu().numpy()
        keep = [i for i, token in enumerate(tokens) if token not in ("[CLS]", "[SEP]", "[PAD]")]
        tokens, task_attr, noise_attr = self._merge_wordpieces(
            [tokens[i] for i in keep], task_attr[keep], noise_attr[keep])

        return {
            "tokens": tokens,
            "task_attr": task_attr,
            "noise_attr": noise_attr,
            "task_norm": self._normalize_attrs(task_attr),
            "noise_norm": self._normalize_attrs(noise_attr),
            "predicted_label": predicted_label,
            "target_label": target_label,
        }

    def _merge_wordpieces(self, tokens, task_attr, noise_attr):
        merged_tokens = []
        merged_task = []
        merged_noise = []
        for token, task_value, noise_value in zip(tokens, task_attr, noise_attr):
            if token.startswith("##") and merged_tokens:
                merged_tokens[-1] += token[2:]
                merged_task[-1] += task_value
                merged_noise[-1] += noise_value
            else:
                merged_tokens.append(token[2:] if token.startswith("##") else token)
                merged_task.append(task_value)
                merged_noise.append(noise_value)
        return merged_tokens, np.asarray(merged_task), np.asarray(merged_noise)

    def _predicted_label(self, logits):
        if logits.size(1) == 1:
            return "positive" if logits.item() >= 0 else "negative"
        return int(torch.argmax(logits, dim=1).item())

    def _target_label(self, logits, predicted_label):
        target = self.train_config.explain_target
        if logits.size(1) == 1:
            if target == "negative":
                return "negative"
            if target == "positive":
                return "positive"
            return predicted_label
        if target == "positive":
            return 1
        if target == "negative":
            return 0
        return predicted_label

    def _select_score(self, logits, target_label):
        if logits.size(1) == 1:
            score = logits[:, 0].sum()
            return -score if target_label == "negative" else score
        return logits[:, int(target_label)].sum()

    def _normalize_attrs(self, attrs):
        if len(attrs) == 0:
            return attrs
        max_abs = np.max(np.abs(attrs))
        if max_abs < 1e-12:
            return np.zeros_like(attrs)
        return attrs / max_abs

    def _attribution_rows(self, sample_index, metadata, result):
        rows = []
        for token_i, token in enumerate(result["tokens"]):
            rows.append({
                "sample_index": sample_index,
                "sample_id": metadata["sample_id"],
                "text": metadata["text"],
                "predicted_label": result["predicted_label"],
                "target_label": result["target_label"],
                "token_index": token_i,
                "token": token,
                "task_attr": float(result["task_attr"][token_i]),
                "noise_attr": float(result["noise_attr"][token_i]),
                "task_attr_norm": float(result["task_norm"][token_i]),
                "noise_attr_norm": float(result["noise_norm"][token_i]),
            })
        return rows

    def _attribution_html(self, sample_index, metadata, result):
        task_tokens = self._html_tokens(result["tokens"], result["task_norm"])
        noise_tokens = self._html_tokens(result["tokens"], result["noise_norm"])
        return f"""
        <section class="sample">
          <h2>Sample {sample_index} | id={html.escape(metadata["sample_id"])}</h2>
          <p class="meta">predicted={html.escape(str(result["predicted_label"]))}, target={html.escape(str(result["target_label"]))}</p>
          <p class="text">{html.escape(metadata["text"])}</p>
          <h3>Task-related fusion head</h3>
          <p class="tokens">{task_tokens}</p>
          <h3>Task-irrelevant noise head</h3>
          <p class="tokens">{noise_tokens}</p>
        </section>
        """

    def _html_tokens(self, tokens, scores):
        spans = []
        for token, score in zip(tokens, scores):
            color = "220, 53, 69" if score >= 0 else "13, 110, 253"
            alpha = min(0.88, 0.12 + abs(float(score)) * 0.76)
            spans.append(
                f'<span title="{float(score):.4f}" style="background: rgba({color}, {alpha:.3f});">'
                f'{html.escape(token)}</span>')
        return " ".join(spans)

    def _wrap_attribution_html(self, blocks):
        return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Text Attributions</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 24px; color: #202124; }}
    .sample {{ border-bottom: 1px solid #ddd; padding: 18px 0 26px; }}
    h2 {{ font-size: 18px; margin: 0 0 4px; }}
    h3 {{ font-size: 15px; margin: 18px 0 8px; }}
    .meta {{ color: #666; margin: 0 0 8px; }}
    .text {{ color: #444; line-height: 1.55; }}
    .tokens {{ line-height: 2.25; }}
    span {{ border-radius: 4px; padding: 4px 6px; margin: 2px; display: inline-block; }}
    .legend {{ margin-bottom: 16px; }}
  </style>
</head>
<body>
  <h1>Text Attributions</h1>
  <p class="legend">Red tokens increase the selected sentiment score; blue tokens suppress it. Darker color means larger absolute attribution.</p>
  {''.join(blocks)}
</body>
</html>
"""

    def get_cmd_loss(self):
        loss = self.loss_cmd(self.model.utt_shared_t, self.model.utt_shared_v, 5)
        loss = loss + self.loss_cmd(self.model.utt_shared_t, self.model.utt_shared_a, 5)
        loss = loss + self.loss_cmd(self.model.utt_shared_a, self.model.utt_shared_v, 5)
        return loss / 3.0

    def get_diff_loss(self):
        private = [getattr(self.model, 'utt_private_' + m) for m in ('t', 'v', 'a')]
        shared = [getattr(self.model, 'utt_shared_' + m) for m in ('t', 'v', 'a')]
        noise = [getattr(self.model, 'utt_noise_' + m) for m in ('t', 'v', 'a')]
        across = sum(self.loss_diff(private[i], private[j]) for i, j in ((0, 1), (0, 2), (1, 2))) / 3
        invariant = sum(self.loss_diff(s, p) for s, p in zip(shared, private)) / 3
        irrelevant = sum(self.loss_diff(n, p) for n, p in zip(noise, private)) / 3
        return across + invariant + irrelevant

    def _set_noise_class_prior(self):
        """Estimate once from training labels only; persist the fixed prior in checkpoints."""
        if self.train_config.data not in ('ur_funny', 'meld'):
            return
        labels = []
        for sample in self.train_data_loader.dataset:
            label = sample['label'] if isinstance(sample, dict) else sample[1]
            labels.extend(torch.as_tensor(label).reshape(-1).long().tolist())
        labels = torch.tensor(labels, device=self.model.noise_class_prior.device)
        classes = self.model.noise_class_prior.numel()
        if labels.numel() == 0 or (labels < 0).any() or (labels >= classes).any():
            raise ValueError('Training labels are empty or outside the configured class range.')
        counts = torch.bincount(labels, minlength=classes).to(self.model.noise_class_prior.dtype)
        self.model.noise_class_prior.copy_(counts / counts.sum())

    def get_recon_loss(self, ):

        loss = self.loss_recon(self.model.utt_t_recon, self.model.utt_t_orig)
        loss += self.loss_recon(self.model.utt_v_recon, self.model.utt_v_orig)
        loss += self.loss_recon(self.model.utt_a_recon, self.model.utt_a_orig)
        loss = loss / 3.0
        return loss
