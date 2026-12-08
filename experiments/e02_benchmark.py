"""E02 - AI vs conventional optimisers on identical targets and objective.

Methods
  AI (8 means)   : simulate only the 8 mixture means (pure one-shot)
  AI (64)        : 8 means + 56 samples (explore mode: all 64 simulated -> also gives multiple solutions)
  AI fast        : staged - 8 means; if none passes, the 56 samples; if still none, Nelder-Mead polish from the
                   3 best candidates (<= 150 sims each). This is the AI method compared with the optimisers.
  Nelder-Mead    : multi-start local search from random points (400 sims per start, budget 4000)
  Diff. evolution: global search (population 15*d, budget 4000)
Each method stops at its first passing design.
"Rounds" = sequential simulation steps if any number of simulations could run in parallel
(AI: 1-2 batches + polish steps; Nelder-Mead: every evaluation; DE: generations).
Writes results/e02_<topology>.json.
"""
import sys, json, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments"))
from rfinv import topologies as T
from rfinv.mdn import MDN
from rfinv.designer import ai_design, means_only
from rfinv.baselines import nelder_mead, diff_evolution
from targets import make_targets, describe

N_TARGETS = 120
BUDGET = 4000


def run(name, n=N_TARGETS):
    top, model = T.TOPOLOGIES[name], MDN(name)
    recs, t0 = [], time.time()
    for i, tg in enumerate(make_targets(name, n)):
        rng = np.random.default_rng(100 + i)
        mo_ok, mo_n = means_only(top, tg, model)
        ai = ai_design(top, tg, model, rng=rng)                                   # explore (64)
        af = ai_design(top, tg, model, rng=np.random.default_rng(100 + i), staged=True)
        rounds_ai = (1 if af["nfev_ai"] <= model.K else 2) + (af["nfev"] - af["nfev_ai"])
        nm = nelder_mead(top, tg, budget=BUDGET, rng=np.random.default_rng(200 + i))
        de = diff_evolution(top, tg, budget=BUDGET, rng=np.random.default_rng(300 + i))
        recs.append(dict(target=describe(tg),
                         ai8=dict(success=mo_ok, nfev=mo_n),
                         ai64=dict(success=ai["success_ai"], nfev=ai["nfev_ai"], time=ai["time_ai"],
                                   n_pass=ai["n_pass"], n_distinct=ai["n_distinct"]),
                         ai_fast=dict(success=af["success"], nfev=af["nfev"], rounds=rounds_ai, time=af["time"],
                                      u=af["u"].tolist()),
                         nm=dict(success=nm["success"], nfev=nm["nfev"], rounds=nm["nfev"], time=nm["time"],
                                 u=None if nm["u"] is None else nm["u"].tolist()),
                         de=dict(success=de["success"], nfev=de["nfev"], rounds=int(np.ceil(de["nfev"] / (15 * top.d))),
                                 time=de["time"],
                                 u=None if de["u"] is None else de["u"].tolist())))
        if (i + 1) % 20 == 0:
            s = {k: np.mean([r[k]["success"] for r in recs]) for k in ("ai8", "ai64", "ai_fast", "nm", "de")}
            print(name, i + 1, {k: round(v, 2) for k, v in s.items()}, f"{time.time() - t0:.0f}s", flush=True)
    json.dump(dict(topology=name, budget=BUDGET, records=recs), open(ROOT / f"results/e02_{name}.json", "w"))


if __name__ == "__main__":
    for name in sys.argv[1:] or list(T.TOPOLOGIES):
        run(name)
