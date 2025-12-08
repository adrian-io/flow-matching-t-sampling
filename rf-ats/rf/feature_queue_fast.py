import numpy as np
import torch

class FeatureQueueFast:
    """
    Fixed-size queue storing delta vectors (shape T) and optional Delta labels.
    Purpose: provide enough past examples to compute stable F-statistics for feature selection.
    """

    def __init__(self, T, Q_max=200):
        self.T = int(T)
        self.Q_max = int(Q_max)
        self.delta_buf = np.zeros((self.Q_max, self.T), dtype=np.float32)
        # optionally store true Delta label if computed for some entries
        self.delta_label = np.full((self.Q_max,), np.nan, dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def push(self, delta_row, Delta_scalar=np.nan):
        delta_row = np.asarray(delta_row, dtype=np.float32)
        assert delta_row.shape == (self.T,), "delta_row shape mismatch"
        self.delta_buf[self.ptr] = delta_row
        self.delta_label[self.ptr] = np.float32(Delta_scalar) if np.isfinite(Delta_scalar) else np.nan
        self.ptr = (self.ptr + 1) % self.Q_max
        self.size = min(self.size + 1, self.Q_max)

    def get_matrix(self, device=None):
        if self.size == 0:
            X = np.zeros((0, self.T), dtype=np.float32)
            y = np.zeros((0,), dtype=np.float32)
        elif self.size < self.Q_max:
            X = self.delta_buf[:self.size].copy()
            y = self.delta_label[:self.size].copy()
        else:
            idx = np.concatenate([np.arange(self.ptr, self.Q_max), np.arange(0, self.ptr)])
            X = self.delta_buf[idx].copy()
            y = self.delta_label[idx].copy()
        
        # Move to device if specified
        if device:
            X = torch.tensor(X, device=device)
            y = torch.tensor(y, device=device)
        return X, y

    def compute_f_scores(self, eps=1e-12):
        """
        Compute F-statistic for each column (τ).
        Vectorized, numerically stable.
        If insufficient labeled Δ values (n < 3), fallback to column variance heuristic.
        Returns array shape (T,) with larger = more predictive.
        """
        X, y = self.get_matrix()
        mask = np.isfinite(y)
        Xf = X[mask]
        yf = y[mask]
        n = Xf.shape[0]
        if n < 3:
            # fallback to selecting features with highest variance across queue
            var_cols = X.var(axis=0)
            return var_cols
        # center
        Xc = Xf - Xf.mean(axis=0, keepdims=True)
        yc = yf - yf.mean()
        # covariance per column
        cov = (Xc.T @ yc) / (n - 1)            # (T,)
        var_x = (Xc**2).sum(axis=0) / (n - 1)  # (T,)
        var_y = (yc**2).sum() / (n - 1)        # scalar
        denom = np.maximum(var_x * var_y, eps)
        r = cov / np.sqrt(denom)
        r2 = np.minimum(r * r, 1.0 - eps)
        F = (r2 / (1.0 - r2)) * max(0.0, (n - 2))
        return F

    def select_top_M(self, M=5):
        F = self.compute_f_scores()
        if F.size == 0:
            return []
        idx = np.argsort(F)[-M:][::-1]
        return idx.tolist()

    def approx_delta_for_current(self, delta_row_current, S):
        """
        Given the newest delta_row_current (T,), and selected indices S,
        return the approximation hat_Delta = mean_{tau in S} delta_row_current[tau].
        """
        if len(S) == 0:
            return float(np.mean(delta_row_current))
        return float(np.mean(delta_row_current[S]))
