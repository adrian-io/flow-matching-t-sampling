# rf/feature_queue.py
"""
FeatureQueue: implements queue Q of past delta vectors and performs
feature selection using linear regression F-statistic as described in paper appendix.

Queue stores pairs (delta_vector, Delta_scalar).
Feature selection: compute per-column F-statistic for predicting Delta from delta columns,
then select top-|S| indices.
"""
import numpy as np
from collections import deque
from scipy import stats

class FeatureQueue:
    def __init__(self, T, Q_max=20):
        """
        T: number of timesteps (length of delta vectors)
        Q_max: maximum queue size
        """
        self.T = T
        self.Q_max = Q_max
        self.queue = deque(maxlen=Q_max)  # stores (delta_vec (T,), Delta_scalar)

    def push(self, delta_vec, Delta_scalar):
        """
        delta_vec: numpy array shape (T,)
        Delta_scalar: scalar
        """
        self.queue.append((np.asarray(delta_vec).astype(np.float32), float(Delta_scalar)))

    def size(self):
        return len(self.queue)

    def topS_by_F(self, S):
        """
        Perform univariate linear regression F-statistics for each column.
        Returns indices of top S timesteps (0-based).
        """
        if len(self.queue) < 3:  # not enough data to compute statistics
            # fallback: choose evenly spaced indices
            return list(np.linspace(0, self.T-1, num=S, dtype=int))
        X = np.vstack([row for row, _ in self.queue])  # shape (n, T)
        y = np.array([val for _, val in self.queue])   # shape (n,)
        n = X.shape[0]
        F_scores = np.zeros(self.T)
        # compute per-column Pearson r then convert to F
        y_mean = y.mean()
        y_var = y.var(ddof=0)
        for j in range(self.T):
            col = X[:, j]
            col_mean = col.mean()
            num = np.sum((col - col_mean) * (y - y_mean))
            den = np.sqrt(np.sum((col - col_mean)**2) * np.sum((y - y_mean)**2))
            if den == 0:
                r = 0.0
            else:
                r = num / den
            # Convert to F statistic: F = r^2/(1-r^2) * (n-2)
            if abs(r) >= 1.0:
                F_scores[j] = np.inf
            else:
                F_scores[j] = (r*r) / max(1e-12, (1 - r*r)) * max(0, n-2)
        # pick top S indices
        idxs = np.argsort(-F_scores)[:S]
        return idxs.tolist()
