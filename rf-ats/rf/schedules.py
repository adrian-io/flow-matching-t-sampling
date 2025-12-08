import torch

def sample_nonadaptive_t(mode, bsize, device):
    """
    Sample t according to different non-adaptive modes:
      - 'uniform'
      - 'ln' (logit-normal): t = sigmoid(N(0,1))
      - 'sinusoidal'
      - 'quadratic'
    Returns tensor shape (bsize,) on device
    """
    if mode == "ln":
        nt = torch.randn((bsize,), device=device)
        t = torch.sigmoid(nt)
    elif mode == "sinusoidal":
        u = torch.rand((bsize,), device=device)
        t = 0.5 + 0.5 * torch.sin(torch.pi * (u - 0.5))
    elif mode == "quadratic":
        u = torch.rand((bsize,), device=device)
        t = u ** 2
    else:
        t = torch.rand((bsize,), device=device)
    return torch.clamp(t, max=1.0 - 1e-6, min=0.0)
