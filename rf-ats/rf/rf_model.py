import torch
import numpy as np
from torch.distributions import Beta
from .policy import beta_sample_from_ab
from .feature_queue_fast import FeatureQueueFast
from .schedules import sample_nonadaptive_t

def clamp_01(t):
    return torch.clamp(t, min=0.0, max=1.0 - 1e-6)

class RFWrapper:
    """
    Wrapper that provides:
      - non-adaptive sampling (uniform / ln / sinusoidal / quadratic)
      - ATS-based sampling (policy network to sample t for a selected x0)
      - Algorithm 2: feature-queue based approximation of Delta^t_k
    """

    def __init__(self, model, policy_nn=None, t_sampling="uniform", timesteps=100,
                 policy_mode="ats", device="cpu", queue_size=200, top_M=5):
        self.model = model
        self.policy_nn = policy_nn
        self.t_sampling = t_sampling
        self.timesteps = int(timesteps)
        self.device = torch.device(device)
        self.policy_mode = policy_mode  # 'nonadaptive' or 'ats'
        # queue used by Algorithm 2
        self.queue = FeatureQueueFast(T=self.timesteps, Q_max=queue_size)
        self.top_M = top_M

        # store last policy outputs for REINFORCE (for the single x0 used)
        self.last_a = None
        self.last_b = None
        self.last_logprob = None
        self.last_entropy = None
        self.last_t = None

        # EMA baseline for reward
        self._baseline = None
        self.ema_momentum = 0.95

    # ----------------
    # Sampling helpers
    # ----------------
    def sample_t_nonadaptive(self, bsize):
        return sample_nonadaptive_t(self.t_sampling, bsize, self.device)

    def sample_t_policy_for_x0(self, x0):
        """
        Given one sample x0 (shape C,H,W) returns:
          - t scalar tensor on device
          - stores a,b and last_logprob (tied to these a,b)
        This follows Algorithm 1: sample a,b ~ pi_phi(.|x0), t ~ Beta(a,b)
        """
        if self.policy_nn is None:
            raise RuntimeError("Policy network missing for ATS mode")

        x0_batch = x0.unsqueeze(0).to(self.device)  # (1, C, H, W)
        a, b = self.policy_nn(x0_batch)              # shape (1,)
        a = a.squeeze(0)
        b = b.squeeze(0)
        # sample t in a way compatible with MPS / CPU
        t, log_prob, entropy = beta_sample_from_ab(a, b, device=self.device)
        # t is shape () or (1,) - convert to scalar tensor
        if t.dim() > 0:
            t = t.squeeze(0)
        # store for policy update
        self.last_a = a
        self.last_b = b
        self.last_logprob = log_prob
        self.last_entropy = entropy
        self.last_t = t
        return t

    def sample_t_policy(self, x):
        """
        Sample t for the entire batch using the policy network.
        Returns:
          - t tensor of shape (B,)
          - stores a, b, log_prob, and entropy for the batch
        """
        if self.policy_nn is None:
            raise RuntimeError("Policy network missing for ATS mode")

        a, b = self.policy_nn(x)  # a, b are tensors of shape (B,)
        t, log_prob, entropy = beta_sample_from_ab(a, b, device=self.device)

        # Store the last policy outputs for REINFORCE updates
        self.last_a = a
        self.last_b = b
        self.last_logprob = log_prob
        self.last_entropy = entropy
        self.last_t = t

        return t

    # ----------------
    # Forward / loss
    # ----------------
    def forward(self, x, cond, t=None):
        """
        Forward pass for the model.
        If t is None, samples t for the entire batch using the policy or nonadaptive sampling.
        Returns:
          - batch_loss (scalar tensor)
          - blsct list for logging: [(t_i, loss_i), ...] length B
          - per_sample_mse tensor shape (B,)
        """
        b = x.size(0)
        device = x.device

        if t is None:
            if self.policy_mode == "nonadaptive":
                t = self.sample_t_nonadaptive(b).to(device)
            elif self.policy_mode == "ats":
                t = self.sample_t_policy(x)  # Sample t for the entire batch
            else:
                t = self.sample_t_nonadaptive(b).to(device)
        else:
            # Ensure t has the correct shape (B,)
            if not isinstance(t, torch.Tensor):
                t = torch.tensor([float(t)] * b, device=device)
            elif t.dim() == 0:
                t = t.repeat(b).to(device)
            elif t.numel() == 1:
                t = t.repeat(b).to(device)
            else:
                t = t.to(device)

        t_exp = t.view([b, *([1] * (len(x.shape) - 1))])
        z1 = torch.randn_like(x).to(device)
        zt = (1 - t_exp) * x + t_exp * z1
        vtheta = self.model(zt, t, cond)
        reduce_dims = list(range(1, len(x.shape)))
        per_sample_mse = ((z1 - x - vtheta) ** 2).mean(dim=reduce_dims)  # (B,)
        batch_loss = per_sample_mse.mean()

        blsct = [(float(t[i].detach().cpu().item()), float(per_sample_mse.detach().cpu()[i].item())) for i in range(b)]
        return batch_loss, blsct, per_sample_mse.detach()

    # ----------------
    # Algorithm 2: compute delta row for a single sample
    # ----------------
    @torch.no_grad()
    def compute_delta_row(self, x0, cond0, t_tensor, use_same_noise=True):
        """
        Compute delta_{t_k, tau_j} vector for a single example x0.
        x0: tensor (C,H,W), cond0: scalar-or-tensor
        t_tensor: tensor of shape (B,) from the forward step
        Returns numpy array of length self.timesteps
        """
        device = x0.device
        T = self.timesteps
        taus = np.linspace(0.0, 1.0, T, endpoint=False).astype(np.float32)

        # Sample shared noise z1 for fairness (paper suggests same z1)
        z1 = torch.randn_like(x0).to(device) if use_same_noise else None

        # Loss at t
        t_scalar = t_tensor[0]  # Use the first t value for x0
        t_tensor = torch.tensor([float(t_scalar)], dtype=torch.float32, device=device)
        texp = t_tensor.view([1, *([1] * (len(x0.shape) - 1))])
        if z1 is None:
            z1 = torch.randn_like(x0).to(device)

        zt = (1 - texp) * x0.unsqueeze(0) + texp * z1.unsqueeze(0)
        v_t = self.model(zt, t_tensor, cond0.unsqueeze(0))
        reduce_dims = list(range(1, len(x0.shape)))
        loss_t = ((z1 - x0 - v_t.squeeze(0)) ** 2).mean(dim=reduce_dims).cpu().numpy()  # scalar

        # Compute losses across taus
        delta_row = np.zeros((T,), dtype=np.float32)
        for i, tau in enumerate(taus):
            tau_tensor = torch.tensor([float(tau)], dtype=torch.float32, device=device)
            tauexp = tau_tensor.view([1, *([1] * (len(x0.shape) - 1))])
            z_tau = (1 - tauexp) * x0.unsqueeze(0) + tauexp * z1.unsqueeze(0)
            v_tau = self.model(z_tau, tau_tensor, cond0.unsqueeze(0))
            loss_tau = ((z1 - x0 - v_tau.squeeze(0)) ** 2).mean(dim=reduce_dims).cpu().numpy()
            delta_row[i] = float(loss_t - loss_tau)
        return delta_row

    # ----------------
    # Queue interface and Algorithm 2 wrapper
    # ----------------
    def push_queue(self, delta_row, Delta_scalar=np.nan):
        self.queue.push(delta_row, Delta_scalar)

    def select_top_M_and_compute_hat_delta(self, delta_row_current):
        S = self.queue.select_top_M(self.top_M)
        hat_delta = self.queue.approx_delta_for_current(delta_row_current, S)
        return hat_delta, S

    # ----------------
    # Baseline EMA
    # ----------------
    def baseline_update(self, reward, momentum=None):
        if momentum is None:
            momentum = self.ema_momentum
        r = float(reward) if not hasattr(reward, "cpu") else float(reward.detach().cpu().item())
        if self._baseline is None:
            self._baseline = r
        else:
            self._baseline = float(momentum * self._baseline + (1.0 - momentum) * r)
        return self._baseline

    def baseline_value(self):
        return 0.0 if self._baseline is None else float(self._baseline)
