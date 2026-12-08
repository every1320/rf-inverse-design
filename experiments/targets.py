"""Benchmark targets (fixed seeds, shared by all experiments).

Matching : loads taken from held-out designs (seed 2), so every target is solvable by its topology;
           bandwidth requested = 90 % of what that design achieves (capped at 40 %).
Filters  : 'user-like' ideal 3rd-order Chebyshev specifications drawn from each topology's practical range.
           These are NOT guaranteed to be realisable (finite Q, width limits) - see 'solved by any method'.
"""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rfinv import topologies as T, data as D
from rfinv.specs import Load, MatchTarget, FilterTarget

# skirt=None -> ideal Chebyshev N=3 skirt + 15 %; the stub filter gets a relaxed skirt spec.
# Ranges keep the -20 dB point (skirt * fbw in y units) at or below 1.2, so every target has a stopband to check.
FILTER_RANGES = {
    "filter_lc_bp3": dict(f0=(1.2e9, 5.5e9), fbw=(0.10, 0.35), rl=(12.0, 20.0), skirt=None),
    "filter_ms_stub3": dict(f0=(5e9, 38e9), fbw=(0.20, 0.32), rl=(12.0, 20.0), skirt=(3.0, 3.75)),
}


def make_targets(name, n, seed=7):
    top = T.TOPOLOGIES[name]
    rng = np.random.default_rng(seed)
    out = []
    if top.kind == "match":
        d = dict(np.load(ROOT / f"data/{name}_test.npz"))
        for i in rng.permutation(len(d["u"])):
            ok = [k for k in range(3) if d["bw"][i, k] >= 0.01]
            if not ok:
                continue
            k = int(rng.choice(ok))
            g = d["g"][i]
            zl0 = 50 * (1 + g) / (1 - g)
            f0 = float(d["f0"][i])
            out.append(MatchTarget(Load(complex(zl0), f0, "parallel" if d["kp"][i] else "series"), f0,
                                   D.RL_GOALS[k], float(min(0.9 * d["bw"][i, k], 0.4))))
            if len(out) == n:
                break
    else:
        r = FILTER_RANGES[name]
        for _ in range(n):
            f0 = float(np.exp(rng.uniform(*np.log(r["f0"]))))
            fbw = float(np.exp(rng.uniform(*np.log(r["fbw"]))))
            rl = float(rng.uniform(*r["rl"]))
            sk = float(rng.uniform(*r["skirt"])) if r["skirt"] else None
            out.append(FilterTarget(f0, fbw, rl, sk))
    return out


def describe(t):
    if isinstance(t, MatchTarget):
        return dict(f0_GHz=t.f0 / 1e9, ZL=[t.load.zl0.real, t.load.zl0.imag], load_kind=t.load.kind, rl_db=t.rl_db, bw=t.bw)
    return dict(f0_GHz=t.f0 / 1e9, fbw_ripple=t.fbw_ripple, rl_db=t.rl_db, skirt_req=t.skirt_req)
