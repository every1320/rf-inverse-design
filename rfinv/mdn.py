"""Numpy inference for the trained mixture density network (no PyTorch needed)."""
from pathlib import Path
import numpy as np

MODEL_DIR = Path(__file__).resolve().parents[1] / "models"


def _silu(x):
    return x / (1 + np.exp(-x))


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


class MDN:
    def __init__(self, name, model_dir=MODEL_DIR):
        z = np.load(Path(model_dir) / f"{name}.npz")
        self.K, self.d, self.nl = int(z["K"]), int(z["d"]), int(z["n_layers"])
        self.mean, self.std = z["x_mean"].astype(np.float64), z["x_std"].astype(np.float64)
        self.W = [(z[f"W{i}"].astype(np.float64), z[f"b{i}"].astype(np.float64)) for i in range(self.nl)]

    def mixture(self, cond):
        """cond: (B, c) -> weights (B, K), mu (B, K, d), sigma (B, K, d) in logit space."""
        h = (np.atleast_2d(cond).astype(np.float64) - self.mean) / self.std
        for W, b in self.W[:-1]:
            h = _silu(h @ W + b)
        o = h @ self.W[-1][0] + self.W[-1][1]
        K, d = self.K, self.d
        lw = o[:, :K]
        w = np.exp(lw - lw.max(1, keepdims=True))
        w /= w.sum(1, keepdims=True)
        mu = o[:, K : K + K * d].reshape(-1, K, d)
        sig = np.exp(np.clip(o[:, K + K * d :], -7, 2)).reshape(-1, K, d)
        return w, mu, sig

    def candidates(self, cond, n_samples=56, rng=None, temperature=1.0):
        """Design candidates for ONE target: the K component means (most likely first) + random draws."""
        rng = rng or np.random.default_rng(0)
        w, mu, sig = (a[0] for a in self.mixture(cond))
        order = np.argsort(-w)
        means = _sigmoid(mu[order])
        comp = rng.choice(self.K, n_samples, p=w)
        draws = _sigmoid(mu[comp] + temperature * sig[comp] * rng.standard_normal((n_samples, self.d)))
        return np.vstack([means, draws]), w[order]
