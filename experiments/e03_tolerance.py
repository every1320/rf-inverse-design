"""E03 - manufacturing yield of the designs each method returns.

  * Nelder-Mead / Diff. evolution : the first passing design found in E02
  * AI (nominal)                  : best-margin passing candidate of the plain 64-candidate run
  * AI (margin-aware)             : ~64 candidates generated for the target AND for harder versions of it
                                    (wider bandwidth / higher return loss), verified on the real target; the
                                    passing design from the hardest request is returned. Same simulation cost,
                                    no Monte Carlo in the loop.
Yield: 400-run Monte Carlo, parts snapped to E24 values first (lumped). Means are PAIRED: only targets where
every method produced a passing design. Writes results/e03_<topology>.json.
"""
import sys, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments"))
from rfinv import topologies as T
from rfinv.mdn import MDN
from rfinv.designer import ai_design, ai_design_margin
from rfinv.tolerance import yield_mc
from targets import make_targets

N = 60
KEYS = ("nm", "de", "ai_nominal", "ai_margin")


def run(name):
    top, model = T.TOPOLOGIES[name], MDN(name)
    e02 = json.load(open(ROOT / f"results/e02_{name}.json"))["records"]
    out = []
    for i, tg in enumerate(make_targets(name, N)):
        rep = lambda u: yield_mc(top, tg, top.to_phys(np.array([u]), np.array([tg.f0]))[0], n=400,
                                 rng=np.random.default_rng(5000 + i))
        ai = ai_design(top, tg, model, rng=np.random.default_rng(100 + i), polish=False)
        am = ai_design_margin(top, tg, model, rng=np.random.default_rng(100 + i))
        rec = dict(ai_nominal=rep(ai["U"][0]) if ai["success_ai"] else None,
                   ai_margin=rep(am["u"]) if am["success"] else None, margin_level=am["level"],
                   ai_margin_sims=am["nfev"])
        for m in ("de", "nm"):
            u = e02[i][m]["u"]
            rec[m] = None if u is None else rep(u)
        out.append(rec)
    paired = [r for r in out if all(r[k] is not None for k in KEYS)]
    summ = {k: float(np.mean([r[k] for r in paired])) for k in KEYS} if paired else {}
    summ["n_paired"] = len(paired)
    json.dump(dict(topology=name, paired_mean=summ, records=out), open(ROOT / f"results/e03_{name}.json", "w"), indent=1)
    print(name, {k: round(v, 3) for k, v in summ.items()}, flush=True)


if __name__ == "__main__":
    for name in sys.argv[1:] or list(T.TOPOLOGIES):
        run(name)
