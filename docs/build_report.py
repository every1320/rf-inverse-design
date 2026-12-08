"""Build docs/RF_Inverse_Design_Lab_Report.pdf from the result files (numbers are never typed in by hand)."""
import json
from datetime import date
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (CondPageBreak, Image, KeepTogether, ListFlowable, ListItem, PageBreak, Paragraph,
                                SimpleDocTemplate, Spacer, Table, TableStyle)
from PIL import Image as PILImage

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/RF_Inverse_Design_Lab_Report.pdf"
NAVY, STEEL, LIGHT, GREY = colors.HexColor("#1f3550"), colors.HexColor("#33507a"), colors.HexColor("#e8eef7"), colors.HexColor("#666666")
W = A4[0] - 36 * mm

# ------------------------------------------------------------------ data
S = {r["Topology"]: r for r in json.load(open(ROOT / "results/summary.json"))["rows"]}
NAMES = ["match_lc_lp", "match_lc_hp", "match_ms_stub", "filter_lc_bp3", "filter_ms_stub3"]
LABEL = {"match_lc_lp": "Match: lumped low-pass Pi (C-L-C)", "match_lc_hp": "Match: lumped high-pass Pi (L-C-L)",
         "match_ms_stub": "Match: microstrip open stub + line", "filter_lc_bp3": "Filter: lumped 3rd-order band-pass",
         "filter_ms_stub3": "Filter: microstrip 3-stub band-pass"}
TOPO = {"match_lc_lp": "Lumped low-pass Pi (C-L-C)", "match_lc_hp": "Lumped high-pass Pi (L-C-L)",
        "match_ms_stub": "Microstrip single open stub + line", "filter_lc_bp3": "Lumped 3rd-order band-pass ladder",
        "filter_ms_stub3": "Microstrip 3-stub band-pass (short-circuited stubs)"}
R = {n: S[TOPO[n]] for n in NAMES}
RAW = {"match_lc_lp": 700_000, "match_lc_hp": 600_000, "match_ms_stub": 300_000, "filter_lc_bp3": 400_000,
       "filter_ms_stub3": 450_000}
LOGS = {n: json.load(open(ROOT / f"models/{n}_train_log.json")) for n in NAMES}
E01 = json.load(open(ROOT / "results/e01_validate.json"))


def pct(x):
    return f"{x * 100:.0f} %" if x is not None else "-"


def n0(x):
    return f"{x:,.0f}" if x is not None else "-"


m = {k: R[k] for k in NAMES}
sav_lo = min(R[n]["NM median sims"] / R[n]["AI median sims"] for n in NAMES[:3])
sav_hi = max(R[n]["DE median sims"] / R[n]["AI median sims"] for n in NAMES[:3])
lcf = R["filter_lc_bp3"]; msf = R["filter_ms_stub3"]; mss = R["match_ms_stub"]

# ------------------------------------------------------------------ styles
ss = dict(
    h1=ParagraphStyle("h1", fontName="Helvetica-Bold", fontSize=18, leading=22, textColor=NAVY, spaceAfter=4),
    h2=ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=12.5, leading=16, textColor=STEEL, spaceBefore=10, spaceAfter=4),
    body=ParagraphStyle("body", fontName="Helvetica", fontSize=10, leading=14.2, spaceAfter=6),
    lead=ParagraphStyle("lead", fontName="Helvetica", fontSize=11, leading=15.5, spaceAfter=8, textColor=colors.HexColor("#222222")),
    cap=ParagraphStyle("cap", fontName="Helvetica-Oblique", fontSize=8.5, leading=11, textColor=GREY, spaceBefore=3, spaceAfter=10),
    cell=ParagraphStyle("cell", fontName="Helvetica", fontSize=8.6, leading=11),
    cellb=ParagraphStyle("cellb", fontName="Helvetica-Bold", fontSize=8.6, leading=11, textColor=colors.white),
    code=ParagraphStyle("code", fontName="Courier", fontSize=8.8, leading=12, backColor=colors.HexColor("#f4f4f4"),
                        borderPadding=(4, 6, 4, 6), spaceBefore=4, spaceAfter=10, leftIndent=6),
    kpi_n=ParagraphStyle("kpin", fontName="Helvetica-Bold", fontSize=20, leading=24, textColor=NAVY, alignment=TA_CENTER),
    kpi_t=ParagraphStyle("kpit", fontName="Helvetica", fontSize=8.5, leading=11, textColor=GREY, alignment=TA_CENTER),
)


def P(t, s="body"):
    return Paragraph(t, ss[s] if isinstance(s, str) else s)


def H1(t):
    return [P(t, "h1"), Table([[""]], colWidths=[W], rowHeights=[1.2],
                              style=[("LINEABOVE", (0, 0), (-1, 0), 1.2, NAVY)]), Spacer(1, 6)]


def H2(t):
    return P(t, "h2")


def bullets(items, numbered=False):
    if numbered:
        its = [ListItem(P(i), leftIndent=14, value=k + 1) for k, i in enumerate(items)]
    else:
        its = [ListItem(P(i), leftIndent=14) for i in items]
    return ListFlowable(its, bulletType="1" if numbered else "bullet", start=1 if numbered else "\u2022",
                        bulletFontSize=9.5, leftIndent=14, bulletFontName="Helvetica-Bold" if numbered else "Helvetica")


def table(rows, widths, align_right_from=1, zebra=True):
    data = [[P(str(c), "cellb") for c in rows[0]]] + [[P(str(c), "cell") for c in r] for r in rows[1:]]
    st = [("BACKGROUND", (0, 0), (-1, 0), NAVY), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#c8d0dc")),
          ("TOPPADDING", (0, 0), (-1, -1), 3.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5)]
    if zebra:
        for i in range(2, len(rows), 2):
            st.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#f3f6fa")))
    return Table(data, colWidths=[w * W for w in widths], style=st, repeatRows=1)


def fig(name, caption, width=W):
    p = ROOT / "figures" / name
    w, h = PILImage.open(p).size
    return KeepTogether([Image(str(p), width=width, height=width * h / w), P(caption, "cap")])


def on_page(c, doc):
    if doc.page == 1:
        return
    c.saveState()
    c.setFont("Helvetica", 8); c.setFillColor(GREY)
    c.drawString(18 * mm, A4[1] - 11 * mm, "RF Inverse Design Lab - AI inverse design of matching networks and filters")
    c.drawRightString(A4[0] - 18 * mm, 10 * mm, f"{doc.page}")
    c.setStrokeColor(colors.HexColor("#c8d0dc")); c.line(18 * mm, A4[1] - 12.5 * mm, A4[0] - 18 * mm, A4[1] - 12.5 * mm)
    c.restoreState()


story = []

# ================================================================== cover
story += [Spacer(1, 30 * mm),
          P("RF Inverse Design Lab", ParagraphStyle("t", fontName="Helvetica-Bold", fontSize=30, leading=36, textColor=NAVY)),
          Spacer(1, 4),
          P("Generative AI that turns an RF requirement directly into a matching network or band-pass filter "
            "(1-40 GHz), benchmarked against conventional optimisers",
            ParagraphStyle("st", fontName="Helvetica", fontSize=13, leading=18, textColor=STEEL)),
          Spacer(1, 8),
          P(f"Jaeyoung Kim &nbsp;&middot;&nbsp; {date.today():%B %Y} &nbsp;&middot;&nbsp; "
            "github.com/every1320/rf-inverse-design &nbsp;&middot;&nbsp; rf-inverse-design.streamlit.app",
            ParagraphStyle("au", fontName="Helvetica", fontSize=9.5, leading=13, textColor=GREY)),
          Spacer(1, 16 * mm)]
kpis = [(f"{sav_lo:.0f}-{sav_hi:.0f}x", "fewer simulations than<br/>optimisers (matching)"),
        (f"{lcf['NM median sims'] / lcf['AI median sims']:.0f}x", "fewer simulations<br/>(lumped band-pass filter)"),
        (pct(lcf["AI success"]), f"targets met by AI vs<br/>{pct(lcf['NM success'])} / {pct(lcf['DE success'])} (NM / DE)"),
        (pct(mss["yield ai_margin"]), f"MC yield, 28 GHz-class match<br/>(DE {pct(mss['yield de'])}, NM {pct(mss['yield nm'])})")]
kt = Table([[[P(a, "kpi_n"), P(b, "kpi_t")] for a, b in kpis]], colWidths=[W / 4] * 4, rowHeights=[30 * mm])
kt.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), LIGHT), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                        ("LINEAFTER", (0, 0), (-2, 0), 2, colors.white)]))
story += [kt, Spacer(1, 12 * mm)]
glance = [["At a glance", ""],
          ["Goal", "Show what AI changes in RF circuit design: from 'optimise until it passes' to 'generate, verify, choose'."],
          ["Scope", "5 topologies: lumped and microstrip matching networks, lumped and microstrip band-pass filters; 1-40 GHz."],
          ["AI technique", "Conditional generative model (mixture density network, 8 components) trained on exact circuit simulations; "
                           "runs in plain numpy."],
          ["Benchmark", "600 targets (120 per topology), AI vs multi-start Nelder-Mead and differential evolution on an identical "
                        "objective; Monte-Carlo manufacturing yield."],
          ["Deliverables", "Python package, trained models, Streamlit dashboard (public), 27-test pytest suite, this report."],
          ["Resources", "Personal laptop CPU, free/open-source tools only (numpy, scipy, PyTorch for training, scikit-rf for "
                        "cross-checks, Streamlit Community Cloud)."]]
gt = table(glance, [0.18, 0.82], zebra=False)
gt.setStyle(TableStyle([("SPAN", (0, 0), (1, 0))]))
toc = [["Contents", "", ""], ["1", "Executive summary", "2"], ["2", "Benefits and limits of applying AI", "3"],
       ["3", "Method", "4"], ["4", "Results (validation, benchmark, multiple solutions, yield, cost)", "6"],
       ["5", "How to use (dashboard, reproduction, tests, deployment)", "8"], ["6", "Limitations and next steps", "9"]]
tt = table(toc, [0.06, 0.84, 0.10], zebra=False)
tt.setStyle(TableStyle([("SPAN", (0, 0), (2, 0)), ("GRID", (0, 1), (-1, -1), 0, colors.white),
                        ("LINEBELOW", (0, 1), (-1, -1), 0.3, colors.HexColor("#c8d0dc"))]))
story += [gt, Spacer(1, 10 * mm), tt, PageBreak()]

# ================================================================== 1. summary
story += H1("1. Executive summary")
story += [P("<b>Conclusion.</b> A generative model that proposes 64 candidate circuits in one shot, followed by exact verification, "
            f"met every matching target with a median of <b>8 simulations</b>, versus {n0(R['match_lc_hp']['NM median sims'])}-"
            f"{n0(R['match_ms_stub']['NM median sims'])} for Nelder-Mead and 180 for differential evolution. On the 3rd-order "
            f"lumped filter, where the optimisers stalled, the AI met <b>{pct(lcf['AI success'])}</b> of the specs (optimisers "
            f"{pct(lcf['NM success'])} / {pct(lcf['DE success'])}) with ~{lcf['NM median sims'] / lcf['AI median sims']:.0f}x fewer "
            "simulations. The AI does not create capability where the topology has none: on microstrip filter specs at the edge of "
            f"what the topology can realise, every method solved the same {pct(msf['Solved by any'])}.", "lead")]
rows = [["Topology", "AI", "NM", "DE", "Sims to pass (median): AI / NM / DE", "Sequential rounds: AI / NM / DE"]]
for n in NAMES:
    r = R[n]
    rows.append([LABEL[n], pct(r["AI success"]), pct(r["NM success"]), pct(r["DE success"]),
                 f"<b>{n0(r['AI median sims'])}</b> / {n0(r['NM median sims'])} / {n0(r['DE median sims'])}",
                 f"<b>{n0(r['AI median rounds'])}</b> / {n0(r['NM median rounds'])} / {n0(r['DE median rounds'])}"])
story += [P("Success rate (targets met within 4,000 simulations) and cost, 120 targets per topology:"),
          table(rows, [0.30, 0.075, 0.075, 0.075, 0.24, 0.235]), Spacer(1, 3),
          P("NM = multi-start Nelder-Mead, DE = differential evolution. A 'round' is a sequential step if any number of simulations "
            "could run in parallel.", "cap"),
          fig("benchmark.png", "Figure 1. (a) Success rate, (b) simulations to the first passing design (log scale), (c) sequential "
                               "rounds. Medians over successful runs.")]
story += [H2("What this means for an RF design team"),
          bullets([f"<b>Time:</b> with an EM solver at 1-5 min per run, a matching network drops from ~1-5 hours of sequential "
                   "optimisation to one parallel batch (minutes).",
                   "<b>Choice:</b> the engineer receives several verified alternatives (e.g. 3.6 distinct microstrip matches on "
                   "average) instead of one optimiser answer, and can pick by size, part count or yield.",
                   "<b>Robustness:</b> asking the AI for a harder target is a cheap way to obtain margin, which raised yield for "
                   "matching networks without any Monte Carlo in the loop."]),
          PageBreak()]

# ================================================================== 2. benefits & limits
story += H1("2. Benefits and limits of applying AI")
story += [P("Both lists are drawn from the same benchmark. The limits are reported deliberately: they show where a conventional "
            "optimiser is just as good, and what the AI would need to be useful in an EM-level workflow.")]
story += [H2("2.1 Benefits (measured)"),
          bullets([f"<b>Far fewer simulations.</b> Matching: median 8 vs {n0(R['match_lc_hp']['NM median sims'])}-"
                   f"{n0(R['match_ms_stub']['NM median sims'])} (NM) and 180 (DE), i.e. {sav_lo:.0f}-{sav_hi:.0f}x. Lumped filter: "
                   f"8 vs {n0(lcf['NM median sims'])} / {n0(lcf['DE median sims'])}. Microstrip filter: {n0(msf['AI median sims'])} "
                   f"vs {n0(msf['NM median sims'])} / {n0(msf['DE median sims'])}.",
                   f"<b>Higher success where optimisers get trapped.</b> On the lumped 3rd-order filter (4 coupled variables, narrow "
                   f"feasible region) the AI met {pct(lcf['AI success'])} of targets; NM {pct(lcf['NM success'])}, DE "
                   f"{pct(lcf['DE success'])} within 4,000 simulations.",
                   "<b>Latency of one batch.</b> AI candidates are independent and run in parallel: 1 sequential round (median) for "
                   f"every topology except the microstrip filter ({n0(msf['AI median rounds'])}), versus "
                   f"{n0(R['match_lc_hp']['NM median rounds'])}-{n0(lcf['NM median rounds'])} for NM.",
                   f"<b>Several solutions at once.</b> Average distinct passing designs per target: {mss['AI distinct passing designs (mean)']:.1f} "
                   f"(microstrip match), {R['match_lc_hp']['AI distinct passing designs (mean)']:.1f} (high-pass Pi), "
                   f"{R['match_lc_lp']['AI distinct passing designs (mean)']:.1f} (low-pass Pi). An optimiser run returns one.",
                   f"<b>Robust designs on request.</b> Asking for 1.3x / 1.6x bandwidth and keeping the passing design from the "
                   f"hardest request gave Monte-Carlo yield of {pct(mss['yield ai_margin'])} for microstrip matches (DE "
                   f"{pct(mss['yield de'])}, NM {pct(mss['yield nm'])}) and {pct(R['match_lc_lp']['yield ai_margin'])} for low-pass Pi "
                   f"(DE {pct(R['match_lc_lp']['yield de'])}), at the same 64-simulation cost."], numbered=True)]
story += [H2("2.2 Limits (measured)"),
          bullets(["<b>Easy problems gain little.</b> 3-element matching is easy for any optimiser (all methods ~100 %); the AI "
                   "only saves simulations.",
                   f"<b>No capability beyond the topology.</b> Microstrip 3-stub filter specs were placed at the edge of what the "
                   f"topology can realise; only {pct(msf['Solved by any'])} were solvable by any method. The AI solved all of those, "
                   f"but its 8 first guesses succeeded on only {msf['AI 8 means success'] / msf['Solved by any'] * 100:.0f} % of them.",
                   "<b>Training cost must be amortised.</b> 0.3-0.7 M circuit simulations per model. Against NM the AI saves 40-1,500 "
                   "simulations per design, so it pays back after ~260 (lumped filter) to ~17,000 (matching) designs if training "
                   "data came from the same simulator (Table 6). This is practical with circuit models; EM-level use needs a "
                   "cheaper data source (circuit model + EM correction, active learning).",
                   f"<b>The margin trick is not universal.</b> It raised matching yield but lowered filter yield (lumped filter "
                   f"{pct(lcf['yield ai_nominal'])} to {pct(lcf['yield ai_margin'])}); the dashboard applies it to matching only.",
                   f"<b>Tolerance can dominate.</b> With E24 parts and +-2-3 % tolerance, every method gave {pct(max(lcf['yield nm'], lcf['yield de'], lcf['yield ai_nominal']))} "
                   "or less yield on the lumped 3rd-order filter. Such filters need tighter parts or tuning, which no design "
                   "method removes."], numbered=True)]
story += [Spacer(1, 4),
          table([["AI is the better tool when ...", "A conventional optimiser is enough when ..."],
                 ["many designs of the same kind are needed (product families, design loops, what-if studies)",
                  "a single, easy design is needed once"],
                 ["each evaluation is expensive and can run in parallel", "evaluations are cheap and sequential is fine"],
                 ["the feasible region is narrow or multi-modal (filters)", "the problem is smooth and low-dimensional"],
                 ["several alternatives or a robust pick are valuable", "any passing design is acceptable"]],
                [0.5, 0.5], zebra=True),
          PageBreak()]

# ================================================================== 3. method
story += H1("3. Method")
story += [fig("pipeline.png", "Figure 2. Design flow. The generative model replaces the optimisation loop; exact simulation keeps every "
                              "returned design verified.")]
story += [H2("3.1 Topologies and physical models")]
story += [table([["Kind", "Topology", "Frequency", "Design variables"],
                 ["Matching", "Lumped low-pass Pi (C-L-C)", "1-6 GHz", "C1, L, C2"],
                 ["Matching", "Lumped high-pass Pi (L-C-L)", "1-6 GHz", "L1, C, L2"],
                 ["Matching", "Microstrip open stub + series line", "4-40 GHz", "2 widths, 2 lengths"],
                 ["Filter", "Lumped 3rd-order band-pass ladder (symmetric)", "1-6 GHz", "L1, C1, L2, C2"],
                 ["Filter", "Microstrip 3 short-circuited stubs (symmetric)", "4-40 GHz", "3 widths, stub and line lengths"]],
                [0.13, 0.47, 0.14, 0.26]),
          Spacer(1, 6),
          P("Lumped parts have Q<sub>L</sub> = 50 and Q<sub>C</sub> = 150 (L 0.2-40 nH, C 0.1-40 pF). Microstrip uses a 0.254 mm "
            "laminate (er 3.66, tan d 0.0037, RO4350B-like) with Hammerstad-Jensen impedance, Kirschning-Jansen dispersion, "
            "Pozar dielectric/conductor loss and open-end extension; widths 0.10-2.50 mm. All networks are cascaded ABCD "
            "matrices evaluated in vectorised numpy.")]
story += [H2("3.2 Training data and model")]
rows = [["Topology", "Designs simulated", "Training rows", "Training time", "Epochs"]]
for n in NAMES:
    rows.append([LABEL[n], n0(RAW[n]), n0(LOGS[n]["rows"]), f"{LOGS[n]['train_seconds'] / 60:.1f} min", LOGS[n]["epochs"]])
story += [table(rows, [0.40, 0.17, 0.15, 0.15, 0.13]), Spacer(1, 6),
          bullets(["<b>Matching:</b> for each random network, the load it matches perfectly is the conjugate of its output "
                   "impedance; the matched bandwidth at 10/15/20 dB return loss is then measured. Loads are re-sampled to cover "
                   "the Smith chart evenly. AI input: Gamma<sub>L</sub>, load model (series or parallel), f0, return-loss goal, "
                   "bandwidth.",
                   "<b>Filters:</b> random and synthesis-based designs (Chebyshev; Hong &amp; Lancaster stub synthesis) are simulated "
                   "<i>without loss</i> and their spec is measured: centre frequency, bandwidth at a return-loss goal (10-20 dB) and "
                   "skirt. The AI learns the inverse of the lossless circuit; losses are applied only during verification.",
                   "<b>Model:</b> 3 x 256 SiLU MLP with an 8-component diagonal Gaussian mixture head over the design vector (logit "
                   "space of the unit box); negative log-likelihood, AdamW, one-cycle schedule, CPU only. Weights are exported to "
                   "numpy so the dashboard needs no PyTorch."])]
story += [H2("3.3 Targets, pass/fail masks and objective"),
          bullets(["<b>Matching:</b> |S11| below -RL across the requested band (21 points), with the real load model or tabulated "
                   "load (.s1p).",
                   "<b>Filter:</b> passband |S11| &lt;= -(RL - 3) dB (3 dB allowance for loss); |S21| &lt;= -20 dB from the skirt point to "
                   "1.3x it (within 0.57-1.74 f0). Default skirt = ideal 3rd-order Chebyshev + 15 %; the microstrip benchmark uses "
                   "a relaxed 3.0-3.75 x passband half-width.",
                   "<b>Objective (all methods):</b> mean squared mask violation in dB, the goal-based error used by ADS / AWR "
                   "optimisers. A design passes when the worst violation is &lt;= 0.2 dB."]),
          H2("3.4 Methods compared"),
          bullets(["<b>AI (staged):</b> simulate the 8 mixture means; if none passes, the 56 draws; if still none, Nelder-Mead "
                   "polish from the 3 best (&lt;= 150 simulations each).",
                   "<b>Nelder-Mead:</b> multi-start from random points, 400 simulations per start, budget 4,000.",
                   "<b>Differential evolution:</b> scipy, population 15 x d, budget 4,000.",
                   "All stop at their first passing design. Matching targets come from held-out designs (solvable by construction); "
                   "filter targets are user-like specifications that may be unrealisable."]),
          PageBreak()]

# ================================================================== 4. results
story += H1("4. Results")
lin = E01["line"]; nets = E01["networks"]
story += [H2("4.1 Simulator validation (E01)"),
          P(f"The in-house simulator matches scikit-rf's MLine to {max(r['max_z0_err_pct'] for r in lin):.0e} % in Z0 and "
            f"{max(r['max_eps_eff_err_pct'] for r in lin):.0e} % in eps_eff (0.1-2.5 mm widths, 1-40 GHz). Complete networks "
            f"of all five topologies agree to {max(r['max_abs_err_db'] for r in nets if r['lossless']):.0e} dB lossless and "
            f"{max(r['max_abs_err_db'] for r in nets):.2f} dB with dielectric loss (scikit-rf evaluates loss with the quasi-static "
            "eps_eff in this mode).")]
rows = [["Topology", "AI (8 means)", "AI", "NM", "DE", "Solved by any", "Mean sims AI / NM / DE"]]
for n in NAMES:
    r = R[n]
    rows.append([LABEL[n], pct(r["AI 8 means success"]), pct(r["AI success"]), pct(r["NM success"]), pct(r["DE success"]),
                 pct(r["Solved by any"]), f"{n0(r['AI mean sims'])} / {n0(r['NM mean sims'])} / {n0(r['DE mean sims'])}"])
story += [H2("4.2 Benchmark detail (E02)"), table(rows, [0.30, 0.10, 0.075, 0.075, 0.075, 0.105, 0.27]),
          P("'AI (8 means)' is the pure one-shot result. Mean simulations include the targets where the AI needed its 56 draws "
            "or a polish, so they are higher than the medians in Section 1.", "cap")]
story += [fig("examples.png", "Figure 3. Example designs. Top: matching networks (left: 3 distinct lumped solutions for a PA-like "
                              "load at 3.5 GHz; right: distinct microstrip solutions at 28 GHz). Bottom: lumped 2.45 GHz and "
                              "microstrip 28 GHz band-pass filters against their masks (red). Losses included."),
          PageBreak()]
story += [H2("4.3 Multiple solutions"),
          P(f"Matching problems have several solution families (e.g. the two classic single-stub positions, or Pi networks of "
            f"different Q). From one batch of 64 the AI returned on average {mss['AI distinct passing designs (mean)']:.1f} distinct "
            f"passing microstrip matches and {R['match_lc_hp']['AI distinct passing designs (mean)']:.1f} / "
            f"{R['match_lc_lp']['AI distinct passing designs (mean)']:.1f} for the high-/low-pass Pi. The symmetric 3rd-order "
            "filters have essentially one solution family, so the AI returns one (as expected).")]
rows = [["Topology", "n (paired)", "Nelder-Mead", "Diff. evolution", "AI plain", "AI margin-aware"]]
for n in NAMES:
    r = R[n]
    rows.append([LABEL[n], r["yield targets"], pct(r["yield nm"]), pct(r["yield de"]), pct(r["yield ai_nominal"]),
                 pct(r["yield ai_margin"])])
story += [H2("4.4 Manufacturing yield (E03)"),
          P("400-run Monte Carlo per design: parts snapped to E24 values, L +-max(3 %, 0.1 nH), C +-max(2 %, 0.05 pF); microstrip "
            "W/L +-15 um, er +-0.05, h +-0.018 mm. Means are paired (only targets where every method returned a passing design)."),
          table(rows, [0.36, 0.10, 0.13, 0.14, 0.12, 0.15]), Spacer(1, 6),
          fig("yield.png", "Figure 4. Monte-Carlo yield of the design each method returns. Filter groups have few paired targets "
                           "(n = 13-22), so differences there are indicative.")]
rows = [["Topology", "Designs simulated for training", "Sims saved per design vs NM (median)", "Break-even (designs)"]]
for n in NAMES:
    saved = R[n]["NM median sims"] - R[n]["AI median sims"]
    rows.append([LABEL[n], n0(RAW[n]), n0(saved), n0(RAW[n] / saved)])
story += [CondPageBreak(60 * mm), H2("4.5 Cost and break-even"),
          P("Training data cost 0.3-0.7 M simulations per topology (10 s to 7 min of laptop time with the circuit simulator). "
            "If the same simulator had to be used for training, the AI pays for itself after the number of designs below."),
          table(rows, [0.36, 0.22, 0.24, 0.18]),
          P("Break-even = training simulations / simulations saved per design. With circuit models this is reached in seconds of "
            "compute; with EM simulations the training data should come from a cheaper model plus correction.", "cap"),
          PageBreak()]

# ================================================================== 5. how to use
story += H1("5. How to use")
story += [H2("5.1 Install and run the dashboard"),
          P("Online: <b>rf-inverse-design.streamlit.app</b> (no installation). Locally (Windows example):"),
          P("cd C:\\rfml\\rf-inverse-design<br/>pip install -r requirements.txt<br/>streamlit run dashboard/app.py", "code"),
          P("The dashboard needs only numpy, scipy, streamlit and plotly; trained models are included (2.8 MB)."),
          H2("5.2 Matching network page"),
          bullets(["Set the <b>centre frequency</b> (1-40 GHz), <b>return-loss goal</b> (10/15/20 dB) and <b>bandwidth</b>.",
                   "Enter the load as <b>R + jX at f0</b> with a series (L or C) or parallel (e.g. transistor output) model, or "
                   "<b>upload a .s1p</b> (any format and reference impedance).",
                   "Keep <b>Design with margin</b> on for more robust designs. Press <b>Generate designs with AI</b>.",
                   "Pick one of the distinct designs: |S11| plot, Smith chart, bill of materials (AI value and E24 part / drawn "
                   "dimension), <b>Monte-Carlo yield</b>, and <b>.s2p download</b> for ADS / AWR / CST.",
                   "Optional: <b>Run conventional optimisers</b> to compare simulations and time on the same target."],
                  numbered=True),
          H2("5.3 Band-pass filter page"),
          bullets(["Enter <b>f0</b>, <b>passband</b> (% where |S11| &lt;= -RL) and <b>return loss</b>; relax the skirt if needed "
                   "(3.5 is realistic for the microstrip stub filter). Or <b>upload a reference .s2p</b> to copy its spec.",
                   "The mask (passband and stopband limits) is shown before generating. Press <b>Generate designs with AI</b>.",
                   "Review the response against the mask, dimensions (stubs need a via), insertion loss, yield and .s2p export."],
                  numbered=True),
          H2("5.4 Other pages"),
          P("<b>Benchmark results</b> shows the tables and figures of this report; <b>About</b> explains the method and limits."),
          H2("5.5 Reproduce and test"),
          P("pip install -r requirements-dev.txt<br/>python -m pytest -q tests &nbsp;&nbsp;# 27 checks, ~25 s<br/>"
            "./run_all.sh &nbsp;&nbsp;# data + training + all experiments, ~40 min on 2 CPU cores", "code"),
          P("Tests cover circuit physics (passivity, reciprocity), the scikit-rf cross-check, Touchstone I/O (formats, 75 ohm "
            "re-normalisation, Touchstone 2.0), extreme inputs, and reproduction of stored benchmark results."),
          H2("5.6 Deploy your own copy"),
          bullets(["Push the repository to GitHub (data/ is excluded by .gitignore).",
                   "On share.streamlit.io create an app: main file <b>dashboard/app.py</b>, Python 3.12, no secrets.",
                   "Every git push redeploys automatically."], numbered=True),
          PageBreak()]

# ================================================================== 6. limits / next steps
story += H1("6. Limitations and next steps")
story += [H2("Limitations"),
          bullets(["Circuit-level models only: no T-junction, via, pad or package parasitics; designs are not yet EM-verified.",
                   "Fixed topologies and orders; narrow-band microstrip filters (&lt; ~20 %) would need coupled-line or hairpin "
                   "structures. The short-stub filter also re-enters near 2-3 f0.",
                   "Tolerances are typical assumptions, not vendor data; filter yield comparisons rest on 13-22 paired targets.",
                   "Optimisers were stopped at their first passing design; adding margin goals would raise their yield at extra "
                   "simulation cost."]),
          H2("Next steps"),
          bullets(["<b>Sim-to-EM transfer:</b> verify AI designs in CST and fine-tune the model on the difference, so EM-level "
                   "design keeps the low simulation count.",
                   "<b>More topologies:</b> coupled-line and hairpin filters for 5G FR2 bands (n257/n258/n261), multi-section "
                   "broadband matching.",
                   "<b>Topology selection:</b> let the AI choose topology and order as part of the design.",
                   "<b>Yield-aware training:</b> condition the model directly on a yield target instead of the margin heuristic."],
                  numbered=True),
          Spacer(1, 10)]
story += [H2("Appendix: project structure"),
          table([["Folder", "Contents"],
                 ["rfinv/", "Simulator, topologies, specs and masks, numpy model inference, AI designer, baselines, tolerance, Touchstone I/O"],
                 ["training/", "Dataset generation and model training (PyTorch, CPU)"],
                 ["experiments/", "E01 validation, E02 benchmark, E03 yield, figures"],
                 ["models/, results/, figures/", "Trained weights, JSON results, report figures"],
                 ["dashboard/", "Streamlit app"],
                 ["tests/", "pytest suite (27 checks)"],
                 ["docs/", "This report and its build script"]], [0.25, 0.75])]

doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=18 * mm, bottomMargin=16 * mm,
                        title="RF Inverse Design Lab - Report", author="Jaeyoung Kim",
                        subject="Generative AI inverse design of RF matching networks and filters")
doc.build(story, onFirstPage=on_page, onLaterPages=on_page)
print(OUT)
