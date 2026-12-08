"""Figures + results/summary.json + results/summary.md from the E01-E03 result files."""
import sys, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments"))
from rfinv import topologies as T
from rfinv.mdn import MDN
from rfinv.designer import ai_design, distinct
from rfinv.network import s_params, zin, gamma, db
from rfinv.specs import Load, MatchTarget, FilterTarget, TOL_DB

FIG = ROOT / "figures"; FIG.mkdir(exist_ok=True)
NAMES = list(T.TOPOLOGIES)
SHORT = {"match_lc_lp": "Match\nLC LP-Pi", "match_lc_hp": "Match\nLC HP-Pi", "match_ms_stub": "Match\nMS stub",
         "filter_lc_bp3": "Filter\nLC 3rd", "filter_ms_stub3": "Filter\nMS 3-stub"}
METH = [("ai_fast", "AI (staged, + polish)", "#1f77b4"), ("nm", "Nelder-Mead multi-start", "#ff7f0e"),
        ("de", "Differential evolution", "#2ca02c")]
TRAIN_SIMS = {}
plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})


def load(name, e):
    p = ROOT / f"results/{e}_{name}.json"
    return json.load(open(p))["records"] if p.exists() else None


def summary():
    rows = []
    for n in NAMES:
        r = load(n, "e02")
        if r is None:
            continue
        row = {"Topology": T.TOPOLOGIES[n].label, "Targets": len(r)}
        any_ok = np.mean([max(x["ai_fast"]["success"], x["nm"]["success"], x["de"]["success"]) for x in r])
        for k, lab in [("ai8", "AI 8 means"), ("ai_fast", "AI"), ("nm", "NM"), ("de", "DE")]:
            row[f"{lab} success"] = float(np.mean([x[k]["success"] for x in r]))
            if k != "ai8":
                ok = [x[k] for x in r if x[k]["success"]]
                row[f"{lab} median sims"] = float(np.median([o["nfev"] for o in ok])) if ok else None
                row[f"{lab} median rounds"] = float(np.median([o["rounds"] for o in ok])) if ok else None
                row[f"{lab} mean sims"] = float(np.mean([o["nfev"] for o in ok])) if ok else None
        row["Solved by any"] = float(any_ok)
        row["AI distinct passing designs (mean)"] = float(np.mean([x["ai64"]["n_distinct"] for x in r]))
        yp = ROOT / f"results/e03_{n}.json"
        if yp.exists():
            pm = json.load(open(yp))["paired_mean"]
            for k in ("nm", "de", "ai_nominal", "ai_margin"):
                row[f"yield {k}"] = pm.get(k)
            row["yield targets"] = pm["n_paired"]
        log = json.load(open(ROOT / f"models/{n}_train_log.json"))
        row["training rows"] = log["rows"]; row["training seconds"] = log["train_seconds"]
        rows.append(row)
    return rows


def fig_benchmark(rows):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    x = np.arange(len(rows)); w = 0.26
    labs = [SHORT[n] for n in NAMES[: len(rows)]]
    for j, (k, lab, c) in enumerate(METH):
        key = {"ai_fast": "AI", "nm": "NM", "de": "DE"}[k]
        ax[0].bar(x + (j - 1) * w, [r[f"{key} success"] * 100 for r in rows], w, color=c, label=lab)
        ax[1].bar(x + (j - 1) * w, [r[f"{key} median sims"] or np.nan for r in rows], w, color=c)
        ax[2].bar(x + (j - 1) * w, [r[f"{key} median rounds"] or np.nan for r in rows], w, color=c)
        for i, r in enumerate(rows):
            v = r[f"{key} median sims"]
            if v:
                ax[1].text(x[i] + (j - 1) * w, v * 1.12, f"{v:.0f}", ha="center", fontsize=7)
    ax[0].set_ylabel("Targets met (%)"); ax[0].set_ylim(0, 105); ax[0].set_title("(a) Success rate (budget 4,000 sims)")
    ax[1].set_yscale("log"); ax[1].set_ylabel("Simulations to first passing design"); ax[1].set_ylim(1, 1e4)
    ax[1].set_title("(b) Cost: simulations (median of successes)")
    ax[2].set_yscale("log"); ax[2].set_ylabel("Sequential rounds"); ax[2].set_ylim(0.5, 1e4)
    ax[2].set_title("(c) Latency: sequential rounds (unlimited parallel sims)")
    for a in ax:
        a.set_xticks(x); a.set_xticklabels(labs, fontsize=8)
    ax[0].legend(fontsize=8, loc="lower left")
    fig.tight_layout(); fig.savefig(FIG / "benchmark.png", dpi=150); plt.close(fig)


def fig_yield(rows):
    rows = [r for r in rows if r.get("yield ai_margin") is not None]
    fig, ax = plt.subplots(figsize=(11, 4.2))
    x = np.arange(len(rows)); w = 0.2
    ser = [("yield nm", "Nelder-Mead (first passing design)", "#ff7f0e"), ("yield de", "Diff. evolution (first passing)", "#2ca02c"),
           ("yield ai_nominal", "AI: plain (best nominal margin)", "#9ecae1"),
           ("yield ai_margin", "AI: margin-aware (asks for a harder target)", "#1f77b4")]
    for j, (k, lab, c) in enumerate(ser):
        vals = [(r[k] or 0) * 100 for r in rows]
        ax.bar(x + (j - 1.5) * w, vals, w, color=c, label=lab)
        for i, v in enumerate(vals):
            ax.text(x[i] + (j - 1.5) * w, v + 1, f"{v:.0f}", ha="center", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT[n] + f"\n(n={r['yield targets']})" for n in NAMES for r in rows if r["Topology"] == T.TOPOLOGIES[n].label], fontsize=8)
    ax.set_ylabel("Monte-Carlo yield (%)"); ax.set_ylim(0, 110)
    ax.set_title("Manufacturing yield, paired targets (E24 parts / etching + substrate tolerance, 400 MC runs)")
    ax.legend(fontsize=8, ncol=2, loc="upper left")
    fig.tight_layout(); fig.savefig(FIG / "yield.png", dpi=150); plt.close(fig)


def _match_panel(ax, name, tg, title, n_show):
    top, m = T.TOPOLOGIES[name], MDN(name)
    r = ai_design(top, tg, m, rng=np.random.default_rng(0), polish=False)
    idx = np.where(r["vmax"] <= TOL_DB)[0]
    keep = idx[distinct(r["U"][idx])][:n_show]
    f = tg.f0 * np.linspace(0.6, 1.4, 401)
    ax.axvspan(tg.f0 * (1 - tg.bw / 2) / 1e9, tg.f0 * (1 + tg.bw / 2) / 1e9, color="g", alpha=0.12)
    ax.axhline(-tg.rl_db, color="g", ls="--", lw=1)
    ax.plot(f / 1e9, db(gamma(tg.load.z(f))), color="grey", ls=":", label="load alone")
    for j, k in enumerate(keep):
        g = gamma(zin(top.abcd(r["U"][k][None], np.array([tg.f0]), f[None]), tg.load.z(f)))[0]
        bom = ", ".join(f"{v:.2f} {un}" for _, v, un in top.bom(r["U"][k], tg.f0))
        ax.plot(f / 1e9, db(g), lw=2, label=f"AI design {j + 1}: {bom}")
    ax.set_ylim(-40, 0); ax.set_xlabel("Frequency (GHz)"); ax.set_ylabel("|S11| (dB)"); ax.set_title(title, fontsize=10)
    ax.legend(fontsize=7, loc="lower left")
    return len(idx), len(keep)


def _filter_panel(ax, name, tg, title):
    top, m = T.TOPOLOGIES[name], MDN(name)
    r = ai_design(top, tg, m, rng=np.random.default_rng(0), polish=False)
    u = r["U"][0]
    f = tg.f0 * np.geomspace(0.4, 2.0, 801)
    yv = (f / tg.f0 - tg.f0 / f) / tg.fbw3
    xs = yv
    s11, _, s21, _ = (q[0] for q in s_params(top.abcd(u[None], np.array([tg.f0]), f[None])))
    i21, _ = tg.ideal(xs)
    fm, pb, sb = tg.mask()
    ax.plot(f / 1e9, i21, color="grey", ls=":", label="ideal Chebyshev |S21|")
    ax.plot(f / 1e9, db(s21), lw=2, label="AI |S21|")
    ax.plot(f / 1e9, db(s11), lw=1.5, label="AI |S11|")
    ax.plot([fm[pb].min() / 1e9, fm[pb].max() / 1e9], [-max(tg.rl_db - 3, 7)] * 2, color="r", lw=3, label="mask")
    for seg in (fm[sb][fm[sb] < tg.f0], fm[sb][fm[sb] > tg.f0]):
        if len(seg):
            ax.plot([seg.min() / 1e9, seg.max() / 1e9], [-20, -20], color="r", lw=3)
    ax.set_ylim(-50, 2); ax.set_xlabel("Frequency (GHz)"); ax.set_ylabel("|S| (dB)")
    ok = "PASS" if r["vmax"][0] <= TOL_DB else f"miss {r['vmax'][0]:.1f} dB"
    il = -db(s21[np.argmin(np.abs(f - tg.f0))])
    ax.set_title(f"{title} - {ok} (IL {il:.1f} dB)", fontsize=10); ax.legend(fontsize=7, loc="lower center")


def fig_examples():
    fig, ax = plt.subplots(2, 2, figsize=(13, 8.5))
    tg1 = MatchTarget(Load(complex(12, -18), 3.5e9, "parallel"), 3.5e9, 15.0, 0.08)
    _match_panel(ax[0, 0], "match_lc_lp", tg1, "Match 12-j18 ohm (PA-like, parallel RC) at 3.5 GHz, 8 % BW, RL 15 dB", 3)
    tg2 = MatchTarget(Load(complex(25, 30), 28e9, "series"), 28e9, 15.0, 0.06)
    _match_panel(ax[0, 1], "match_ms_stub", tg2, "Match 25+j30 ohm at 28 GHz, 6 % BW, RL 15 dB (distinct microstrip solutions)", 3)
    _filter_panel(ax[1, 0], "filter_lc_bp3", FilterTarget(2.45e9, 0.2, 15.0), "Lumped band-pass 2.45 GHz, 20 %, RL 15 dB")
    _filter_panel(ax[1, 1], "filter_ms_stub3", FilterTarget(28e9, 0.28, 15.0, 3.5),
                  "Microstrip 3-stub band-pass 28 GHz, 28 %, RL 15 dB, -20 dB at 3.5x")
    fig.tight_layout(); fig.savefig(FIG / "examples.png", dpi=150); plt.close(fig)


def write_summary(rows):
    tab = []
    for r in rows:
        p = lambda k: f"{r[k] * 100:.0f} %"
        ms = lambda k: f"{r[k + ' median sims']:.0f} / {r[k + ' mean sims']:.0f}"
        tab.append({"Topology": r["Topology"], "AI success": p("AI success"), "NM success": p("NM success"),
                    "DE success": p("DE success"), "AI sims (median / mean)": ms("AI"),
                    "NM sims (median / mean)": ms("NM"), "DE sims (median / mean)": ms("DE"),
                    "AI distinct designs": f"{r['AI distinct passing designs (mean)']:.1f}"})
    md = ["| " + " | ".join(tab[0]) + " |", "|" + "---|" * len(tab[0])]
    md += ["| " + " | ".join(t.values()) + " |" for t in tab]
    head = ("**AI = generative model, staged (8 mixture means, then 56 samples, then a short polish only if needed).** "
            "NM / DE stop at their first passing design; budget 4,000 simulations each. Simulation counts are over "
            "successful runs. 120 targets per topology.")
    json.dump(dict(rows=rows, table=tab, headline_md=head), open(ROOT / "results/summary.json", "w"), indent=1)
    open(ROOT / "results/summary.md", "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    rows = summary()
    write_summary(rows)
    fig_benchmark(rows)
    fig_yield(rows)
    fig_examples()
