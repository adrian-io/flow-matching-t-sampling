# rf/rf_model.py
import torch
from torch.distributions import Beta
from .policy import beta_sample_from_ab
from .feature_queue import FeatureQueue
import numpy as np

def clamp_01(t):
    return torch.clamp(t, min=0.0, max=1.0 - 1e-6)

class RFWrapper:
    def __init__(self, model, policy_nn=None, t_sampling="adaptive", timesteps=100,
                 policy_mode="both", device="cpu", queue_size=20):
        self.model = model
        self.policy_nn = policy_nn
        self.t_sampling = t_sampling
        self.timesteps = timesteps
        self.device = device
        self.policy_mode = policy_mode  # 'nn' | 'paper' | 'both'
        # feature queue for paper mode
        self.queue = FeatureQueue(T=timesteps, Q_max=queue_size)
        # buffers for last sampled policy outputs (when using adaptive)
        self.last_logprob = None
        self.last_entropy = None
        self.last_a = None
        self.last_b = None
        self.last_t = None
        # baseline for REINFORCE as EMA
        self._baseline = None
        self.ema_momentum = 0.95

    def sample_t_policy_nn(self, x):
        # a,b are outputs of the policy NN (require grad w.r.t. policy params)
        a, b = self.policy_nn(x)  # shape (B,), both on correct device
        t, logprob, entropy = beta_sample_from_ab(a, b)  # returns t (no grad), logprob/entropy (with grad w.r.t. a,b)
        # store WITHOUT detach so policy update has gradient path
        self.last_a = a     # keep tensors with grad (if used)
        self.last_b = b
        self.last_logprob = logprob
        self.last_entropy = entropy
        self.last_t = t
        return t


    # paper-mode: global a,b computed from queue statistics (linear regression on past deltas)
    def sample_t_policy_paper(self):
        # Fit linear regression on queue and get top S indices? But paper suggests using feature selection in appendix.
        # Here, we approximate: compute global (a,b) via simple heuristics from queue: mean Delta per t
        # Simpler: if queue empty -> uniform Beta(1,1)
        if self.queue.size() < 2:
            a = torch.ones(1, device=self.device)
            b = torch.ones(1, device=self.device)
            dist = Beta(a, b)
            t = dist.sample().squeeze()
            self.last_a = a
            self.last_b = b
            self.last_t = t
            self.last_logprob = dist.log_prob(t)
            self.last_entropy = dist.entropy()
            return t
        # aggregate mean delta across rows to obtain a heuristic: timesteps with larger mean delta -> put more mass there
        X = np.vstack([row for row, _ in self.queue.queue])  # (n, T)
        mean_deltas = X.mean(axis=0)  # (T,)
        # convert mean_deltas into a simple Beta(a,b) by mapping its histogram's center/variance
        # compute mean position mu in [0,1]
        T = X.shape[1]
        positions = np.arange(T) / max(1, T-1)
        mu = np.sum(positions * (mean_deltas.clip(min=0)))  # non-negative mass
        if mu == 0:
            mu = 0.5
        var = np.var(positions)
        # simple mapping to a,b via method-of-moments (assume var ~ 1/(a+b+1) scaled) -> use fixed concentration
        concentration = 5.0
        a_val = mu * concentration
        b_val = (1 - mu) * concentration
        a = torch.tensor([a_val], device=self.device)
        b = torch.tensor([b_val], device=self.device)
        dist = Beta(a, b)
        t = dist.sample().squeeze()
        self.last_a = a
        self.last_b = b
        self.last_logprob = dist.log_prob(t)
        self.last_entropy = dist.entropy()
        self.last_t = t
        return t

    def t_sampling_method(self, bsize, device, x=None):
        if self.t_sampling == "adaptive":
            if self.policy_mode in ("nn", "both") and (self.policy_nn is not None) and x is not None:
                return self.sample_t_policy_nn(x)
            elif self.policy_mode in ("paper", "both"):
                # sample scalar and expand to batch
                t = self.sample_t_policy_paper()
                return t.repeat(bsize).to(device)
            else:
                # fallback to uniform
                return torch.rand((bsize,), device=device)
        if self.t_sampling == "ln":
            nt = torch.randn((bsize,), device=device)
            t = torch.sigmoid(nt)
        elif self.t_sampling == "sinusoidal":
            u = torch.rand((bsize,), device=device)
            t = 0.5 + 0.5 * torch.sin(torch.pi * (u - 0.5))
        elif self.t_sampling == "quadratic":
            u = torch.rand((bsize,), device=device)
            t = u ** 2
        else:
            t = torch.rand((bsize,), device=device)
        return clamp_01(t)

    def forward(self, x, cond):
        b = x.size(0)
        # sample t: if adaptive and using NN, we need x; else sampling uses batch size
        if self.t_sampling == "adaptive" and self.policy_mode in ("nn", "both"):
            t = self.t_sampling_method(b, x.device, x)
            # ensure shape (B,)
            if t.dim() > 1:
                t = t.view(b)
        else:
            t = self.t_sampling_method(b, x.device, None)
        t_exp = t.view([b, *([1] * (len(x.shape) - 1))])
        z1 = torch.randn_like(x)
        zt = (1 - t_exp) * x + t_exp * z1
        vtheta = self.model(zt, t, cond)
        reduce_dims = list(range(1, len(x.shape)))
        per_sample_mse = ((z1 - x - vtheta) ** 2).mean(dim=reduce_dims)  # (B,)
        batch_loss = per_sample_mse.mean()
        # package list for logging
        blsct = [(t[i].detach().cpu(), per_sample_mse.detach().cpu()[i].item()) for i in range(b)]
        return batch_loss, blsct, per_sample_mse.detach()

    # baseline utilities
    def baseline_update(self, rewards, momentum=0.95):
        r = float(rewards.mean().item()) if hasattr(rewards, "mean") else float(rewards)
        if self._baseline is None:
            self._baseline = r
        else:
            self._baseline = momentum * self._baseline + (1 - momentum) * r
        return self._baseline

    def baseline_value(self):
        return 0.0 if self._baseline is None else float(self._baseline)

    # Queue operations for paper-mode use
    def push_queue(self, delta_vec, Delta_scalar):
        # delta_vec should be numpy array of length timesteps
        self.queue.push(delta_vec, Delta_scalar)
