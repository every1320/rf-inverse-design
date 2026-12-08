"""AI design pipeline: generate candidates -> exact simulation (one parallel batch) -> rank -> optional polish."""
import time
import numpy as np
from scipy.optimize import minimize

from .specs import TOL_DB, stretched


class _Done(Exception):
    pass


def rank(J, vmax, aux):
    """Passing designs first, then by mask error, then by tie-breaker (worst in-band / passband |S11|)."""
    return np.lexsort((aux, J, vmax > TOL_DB))


def distinct(U, thr=0.12):
    """Greedy clustering in the unit box; returns indices of mutually distinct designs."""
    keep = []
    for i in range(len(U)):
        if all(np.linalg.norm(U[i] - U[j]) / np.sqrt(U.shape[1]) > thr for j in keep):
            keep.append(i)
    return keep


def ai_design(top, target, model, n_samples=56, rng=None, polish=True, polish_fev=150, polish_starts=3,
              staged=False, cond=None):
    """staged=True : simulate the K mixture means first and stop if one passes (fewest simulations).
    staged=False: always simulate all K + n_samples candidates (needed for multiple solutions / yield pick).
    cond       : optional AI input override (e.g. for a tabulated load); candidates are always scored on `target`."""
    t0 = time.perf_counter()
    U, w = model.candidates(target.cond() if cond is None else cond, n_samples=n_samples, rng=rng)
    if staged:
        J, vmax, aux = target.evaluate(top, U[: model.K])
        if vmax.min() <= TOL_DB:
            U = U[: model.K]
        else:
            J2, v2, a2 = target.evaluate(top, U[model.K :])
            J, vmax, aux = np.concatenate([J, J2]), np.concatenate([vmax, v2]), np.concatenate([aux, a2])
    else:
        J, vmax, aux = target.evaluate(top, U)
    order = rank(J, vmax, aux)
    U, J, vmax, aux = U[order], J[order], vmax[order], aux[order]
    nfev = len(U)
    res = dict(U=U, J=J, vmax=vmax, aux=aux, nfev_ai=nfev, success_ai=bool(vmax[0] <= TOL_DB),
               n_means=model.K, mean_weights=w)
    res["time_ai"] = time.perf_counter() - t0
    passing = np.where(vmax <= TOL_DB)[0]
    res["n_pass"] = len(passing)
    res["n_distinct"] = len(distinct(U[passing])) if len(passing) else 0
    best_u, success, fev = U[0], res["success_ai"], nfev
    if polish and not success:
        state = dict(n=0, best=None)

        def fun(x):
            state["n"] += 1
            j, v, _ = target.evaluate(top, x[None])
            if v[0] <= TOL_DB:
                state["best"] = x.copy()
                raise _Done
            return float(j[0])

        for k in range(min(polish_starts, len(U))):
            try:
                minimize(fun, U[k], method="Nelder-Mead", bounds=[(0, 1)] * top.d,
                         options=dict(maxfev=polish_fev, xatol=1e-5, fatol=1e-10, initial_simplex=None))
            except _Done:
                best_u, success = state["best"], True
                break
        fev += state["n"]
    res.update(u=best_u, success=success, nfev=fev, time=time.perf_counter() - t0)
    return res


def means_only(top, target, model):
    """Pure one-shot: simulate only the K mixture means."""
    w, mu, _ = model.mixture(target.cond())
    U = 1 / (1 + np.exp(-mu[0]))
    J, vmax, aux = target.evaluate(top, U)
    return bool(vmax.min() <= TOL_DB), len(U)


def ai_design_margin(top, target, model, rng=None, levels=(0, 1, 2), n_per_level=13):
    """Margin-aware AI: ask the generator for the target and for progressively harder versions of it
    (same total of ~64 simulations), verify all candidates on the REAL target, and return the passing design
    that came from the hardest request (ties: best in-band return loss). No Monte Carlo needed."""
    rng = rng or np.random.default_rng(0)
    U, lev = [], []
    for L in levels:
        c, _ = model.candidates(stretched(target, L).cond(), n_samples=n_per_level, rng=rng)
        U.append(c); lev += [L] * len(c)
    U, lev = np.vstack(U), np.array(lev)
    J, vmax, aux = target.evaluate(top, U)
    ok = vmax <= TOL_DB
    if not ok.any():
        k = int(np.lexsort((aux, J, vmax))[0])
        return dict(u=U[k], success=False, nfev=len(U), level=int(lev[k]))
    idx = np.where(ok)[0]
    k = idx[np.lexsort((aux[idx], -lev[idx]))[0]]
    return dict(u=U[k], success=True, nfev=len(U), level=int(lev[k]))
