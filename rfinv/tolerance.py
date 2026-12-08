"""Manufacturing tolerance: snap lumped parts to E24 values, then Monte-Carlo yield.

Assumed tolerances (typical, adjustable):
  inductors   : +-max(3 %, 0.1 nH)        capacitors : +-max(2 %, 0.05 pF)
  microstrip  : width and length +-15 um (etching), eps_r 3.66 +-0.05, h 0.254 +-0.018 mm
All uniform distributions; substrate variation is common to the whole board.
"""
import numpy as np

from . import microstrip as ms
from .specs import TOL_DB

E24 = np.array([1.0, 1.1, 1.2, 1.3, 1.5, 1.6, 1.8, 2.0, 2.2, 2.4, 2.7, 3.0,
                3.3, 3.6, 3.9, 4.3, 4.7, 5.1, 5.6, 6.2, 6.8, 7.5, 8.2, 9.1])


def snap_e24(x):
    x = np.asarray(x, float)
    dec = np.floor(np.log10(x))
    m = x / 10**dec
    cand = np.concatenate([E24, [10.0]])
    i = np.argmin(np.abs(np.log(m[..., None]) - np.log(cand)), -1)
    return cand[i] * 10**dec


def as_built(top, p):
    """Nominal physical design as it would be ordered/drawn (E24 parts; 1 um drawing grid)."""
    p = np.array(p, float, copy=True)
    if top.tech == "LC":
        return snap_e24(p)
    return np.round(p, 3)


def mc_samples(top, p, n, rng):
    p = np.atleast_2d(p)
    P = np.repeat(p, n, 0)
    if top.tech == "LC":
        is_l = np.array([u == "nH" for u in top.phys_units])
        tol = np.where(is_l, np.maximum(0.03 * P, 0.1), np.maximum(0.02 * P, 0.05))
        P = P + rng.uniform(-1, 1, P.shape) * tol
        return np.maximum(P, 1e-3), ms.SUBSTRATE
    P = P + rng.uniform(-0.015, 0.015, P.shape)
    sub = dict(ms.SUBSTRATE)
    sub["er"] = (sub["er"] + rng.uniform(-0.05, 0.05, n))[:, None]
    sub["h_mm"] = (sub["h_mm"] + rng.uniform(-0.018, 0.018, n))[:, None]
    return np.maximum(P, 0.02), sub


def yield_mc(top, target, p_nominal, n=200, rng=None):
    rng = rng or np.random.default_rng(0)
    P, sub = mc_samples(top, as_built(top, p_nominal), n, rng)
    _, v, _ = target.evaluate(top, P=P, sub=sub)
    return float(np.mean(v <= TOL_DB))
