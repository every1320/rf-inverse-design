"""Conventional optimisers on the same objective (goal-based least-squares error, as in ADS / AWR):
multi-start Nelder-Mead (local) and differential evolution (global). Both stop at the first passing design."""
import time
import numpy as np
from scipy.optimize import minimize, differential_evolution

from .specs import TOL_DB


class _Done(Exception):
    pass


class _Counter:
    def __init__(self, top, target):
        self.top, self.target, self.n, self.u = top, target, 0, None

    def __call__(self, x):
        X = np.atleast_2d(x) if np.ndim(x) == 1 else np.asarray(x).T   # DE vectorised passes (d, S)
        self.n += len(X)
        J, v, _ = self.target.evaluate(self.top, X)
        i = int(np.argmin(v))
        if v[i] <= TOL_DB:
            self.u = X[i].copy()
            raise _Done
        return J if np.ndim(x) > 1 else float(J[0])


def nelder_mead(top, target, budget=4000, per_start=400, rng=None):
    rng = rng or np.random.default_rng(0)
    c, t0 = _Counter(top, target), time.perf_counter()
    try:
        while c.n < budget:
            minimize(c, rng.uniform(size=top.d), method="Nelder-Mead", bounds=[(0, 1)] * top.d,
                     options=dict(maxfev=min(per_start, budget - c.n), xatol=1e-5, fatol=1e-10))
    except _Done:
        pass
    return dict(success=c.u is not None, nfev=c.n, time=time.perf_counter() - t0, u=c.u)


def diff_evolution(top, target, budget=4000, popsize=15, rng=None):
    rng = rng or np.random.default_rng(0)
    c, t0 = _Counter(top, target), time.perf_counter()
    S = popsize * top.d
    try:
        differential_evolution(c, [(0, 1)] * top.d, popsize=popsize, maxiter=max(budget // S - 1, 1), tol=0,
                               polish=False, vectorized=True, updating="deferred",
                               seed=int(rng.integers(1 << 31)))
    except _Done:
        pass
    return dict(success=c.u is not None, nfev=c.n, time=time.perf_counter() - t0, u=c.u)
