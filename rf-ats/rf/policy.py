# rf/policy.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
# no need to import torch.distributions for log_prob/entropy (we'll still use it for sampling)

class PolicyNet(nn.Module):
    """
    Small conv policy that maps image x -> (a,b) per sample (paper notation).
    Output shapes: a (B,), b (B,)
    """
    def __init__(self, in_channels=1, hidden=128):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, hidden//2, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden//2, hidden, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1)
        )
        self.fc = nn.Linear(hidden, 2)

    def forward(self, x):
        B = x.shape[0]
        h = self.conv(x).view(B, -1)
        out = self.fc(h)
        out = F.softplus(out) + 1e-4
        a = out[:,0]
        b = out[:,1]
        return a, b

def beta_sample_from_ab(a: torch.Tensor, b: torch.Tensor):
    """
    MPS/CPU/CUDA-safe Beta sampling.

    - Samples t on CPU using numpy.random.beta from a.detach() and b.detach() (sampling is non-differentiable).
    - Computes analytic log_prob and entropy on-device using tensors a,b (so they have gradient paths to policy params).
    - Returns:
        t: Tensor (B,) on same device as a (requires_grad=False)
        log_prob: Tensor (B,) on same device as a, with grad w.r.t. a,b
        entropy: Tensor (B,) on same device as a, with grad w.r.t. a,b
    """
    device = a.device
    dtype = a.dtype

    # Ensure a,b are 1D tensors with same batch dim
    a = a.contiguous().view(-1)
    b = b.contiguous().view(-1)
    B = a.shape[0]

    # 1) sample on CPU with numpy (safe)
    a_np = a.detach().cpu().numpy()
    b_np = b.detach().cpu().numpy()
    # numpy's beta supports elementwise broadcasting; use vectorized call
    t_np = np.random.beta(a_np, b_np)  # shape (B,)
    t = torch.from_numpy(t_np).to(device=device, dtype=dtype)

    # clamp for numerical stability
    eps = 1e-7
    t_clamped = t.clamp(min=eps, max=1.0 - eps)

    # 2) analytic log_prob (depends on a,b so gradients flow)
    # log p(t) = (a-1) log t + (b-1) log(1-t) - (lgamma(a)+lgamma(b)-lgamma(a+b))
    logp = (a - 1.0) * torch.log(t_clamped) + (b - 1.0) * torch.log1p(-t_clamped)
    log_norm = torch.lgamma(a) + torch.lgamma(b) - torch.lgamma(a + b)
    log_prob = logp - log_norm

    # 3) analytic entropy of Beta
    psi = torch.digamma
    entropy = log_norm - (a - 1.0) * psi(a) - (b - 1.0) * psi(b) + (a + b - 2.0) * psi(a + b)

    # t is sampled (no grad), log_prob & entropy are tensors depending on a,b
    return t, log_prob, entropy
