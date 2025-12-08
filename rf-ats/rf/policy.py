import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Beta

class PolicyNet(nn.Module):
    """
    Small policy net: x -> (a,b) parameters for Beta distribution.
    Designed to be lightweight.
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
        """
        Input: x shape (B, C, H, W) -> returns a,b tensors shape (B,)
        Ensure positivity with softplus + small bias.
        """
        B = x.shape[0]
        h = self.conv(x).view(B, -1)
        out = self.fc(h)
        out = F.softplus(out) + 1e-4
        a = out[:, 0]
        b = out[:, 1]
        return a, b

def beta_sample_from_ab(a, b, device):
    """
    Sample t from Beta(a,b) in a device-agnostic way that keeps log_prob differentiable
    wrt a and b.

    - a,b: torch tensors (maybe require_grad)
    - device: torch.device for final tensors

    Returns:
      t: tensor on device (no grad)
      log_prob: tensor (requires_grad through a,b)
      entropy: tensor (requires_grad through a,b)
    """
    # Ensure a and b are on the correct device
    a = a.to(device)
    b = b.to(device)

    # sample on CPU to avoid MPS sampling ops if needed
    a_cpu = a.detach().cpu()
    b_cpu = b.detach().cpu()
    dist_cpu = Beta(a_cpu, b_cpu)
    t_cpu = dist_cpu.sample()
    t = t_cpu.to(device)

    # compute log_prob & entropy on device with graph to a,b
    dist = Beta(a, b)
    log_prob = dist.log_prob(t)
    entropy = dist.entropy()
    return t, log_prob, entropy
