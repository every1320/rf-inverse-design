"""Generate training sets (seed 1) and held-out benchmark pools (seed 2) for all five topologies.
Output: data/<topology>_train.npz, data/<topology>_test.npz. Takes ~10 min on a laptop CPU."""
import sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rfinv import topologies as T, data as D

RAW = {"match_lc_lp": 700_000, "match_lc_hp": 600_000, "match_ms_stub": 300_000,
       "filter_lc_bp3": 400_000, "filter_ms_stub3": 450_000}


def build(name, n_raw, seed):
    top = T.TOPOLOGIES[name]
    rng = np.random.default_rng(seed)
    if top.kind == "match":
        return D.gen_match(top, n_raw, rng)
    return (D.gen_filter_lc if top.tech == "LC" else D.gen_filter_ms)(top, n_raw, rng)


if __name__ == "__main__":
    (ROOT / "data").mkdir(exist_ok=True)
    names = sys.argv[1:] or list(RAW)
    for name in names:
        t = time.time()
        tr = build(name, RAW[name], seed=1)
        te = build(name, max(RAW[name] // 50, 8000), seed=2)
        np.savez_compressed(ROOT / f"data/{name}_train.npz", **tr)
        np.savez_compressed(ROOT / f"data/{name}_test.npz", **te)
        print(f"{name}: {len(tr['u'])} train rows, {len(te['u'])} test rows, {time.time() - t:.0f}s", flush=True)
