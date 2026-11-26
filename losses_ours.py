"""Paper-specific MAD objectives, isolated from baseline implementations."""
import torch
from torch import nn
from torch.nn import functional as F


class HSIC(nn.Module):
    """Biased RBF HSIC, Tr(KHLH)/(B-1)^2 (Eq. 9).

    The paper does not prescribe a kernel/bandwidth; use a detached median
    squared-distance bandwidth per batch, with an epsilon floor.
    """
    def kernel(self, x):
        distances = torch.cdist(x, x).square()
        positive = distances.detach()[distances.detach() > 0]
        bandwidth = positive.median() if positive.numel() else distances.new_tensor(1.0)
        return torch.exp(-distances / (2 * bandwidth.clamp_min(1e-6)))

    def forward(self, x, y):
        if x.size(0) < 2:
            return (x.sum() + y.sum()) * 0
        k, l = self.kernel(x), self.kernel(y)
        centered = k - k.mean(0, keepdim=True) - k.mean(1, keepdim=True) + k.mean()
        return (centered * l).sum() / (x.size(0) - 1) ** 2


class NormalizedCMD(nn.Module):
    """Eq. 7 with common empirical range; detached range avoids scale gaming."""
    def forward(self, x, y, n_moments=5):
        width = (torch.maximum(x.detach().max(), y.detach().max())
                 - torch.minimum(x.detach().min(), y.detach().min())).clamp_min(1e-6)
        x, y = x / width, y / width
        mx, my = x.mean(0), y.mean(0)
        loss = torch.linalg.vector_norm(mx - my)
        for order in range(2, n_moments + 1):
            loss = loss + torch.linalg.vector_norm(((x - mx) ** order).mean(0)
                                                  - ((y - my) ** order).mean(0))
        return loss


def noise_objective(prediction, target, class_prior=None):
    """Eq. 13: squared Pearson, or CE to a fixed class prior; no GRL."""
    if prediction.size(-1) > 1:
        if class_prior is None:
            class_prior = prediction.new_full((prediction.size(-1),), 1 / prediction.size(-1))
        return -(class_prior.detach() * F.log_softmax(prediction, dim=-1)).sum(-1).mean()
    x, y = prediction.reshape(-1), target.reshape(-1).to(prediction.dtype)
    x, y = x - x.mean(), y - y.mean()
    # Constant labels/predictions and singleton batches give a finite zero proxy.
    return (x * y).sum().square() / (x.square().sum() * y.square().sum()).clamp_min(1e-12)
