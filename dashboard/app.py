"""RF Inverse Design Lab - Streamlit dashboard.

Run:  streamlit run dashboard/app.py
Needs only numpy, scipy, streamlit, plotly (the trained models run in plain numpy).
"""
import hashlib, json, sys, time
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rfinv import topologies as T, touchstone
from rfinv.mdn import MDN
from rfinv.designer import ai_design, distinct
from rfinv.baselines import nelder_mead, diff_evolution
from rfinv.network import s_params, zin, gamma, db
from rfinv.specs import Load, MatchTarget, FilterTarget, TOL_DB, filter_spec_from_sweep, stretched, Y_MAX
from rfinv.tolerance import yield_mc, as_built

st.set_page_config(page_title="RF Inverse Design Lab", layout="wide")

BLUE, ORANGE, GREY, GREEN, RED = "#1f77b4", "#ff7f0e", "#7f7f7f", "#2ca02c", "#d62728"


@st.cache_resource
def model(name):
    return MDN(name)


def fmt_bom(top, u, f0):
    p = top.to_phys(np.atleast_2d(u), np.array([f0]))[0]
    pb = as_built(top, p[None])[0]
    rows = []
    for n, v, vb, un in zip(top.phys_names, p, pb, top.phys_units):
        rows.append({"Element": n, "AI value": f"{v:.3f} {un}",
                     ("E24 part" if top.tech == "LC" else "Drawn (1 um grid)"): f"{vb:.3g} {un}" if top.tech == "LC" else f"{vb:.3f} {un}"})
    return rows


def s2p_text(top, u, f0, f, header):
    p = top.to_phys(np.atleast_2d(u), np.array([f0]))
    s11, s12, s21, s22 = (x[0] for x in s_params(top.abcd_phys(p, f[None, :])))
    return touchstone.write_s2p(f, s11, s21, s12, s22, header)


def compare_block(top, target, key, sig, cond=None):
    """sig identifies the current target + topology; stored results are shown only while it is unchanged."""
    if st.button("Run conventional optimisers on the same target (Nelder-Mead, differential evolution)", key=key):
        with st.spinner("Optimising ..."):
            af = ai_design(top, target, model(top.name), rng=np.random.default_rng(0), staged=True, cond=cond)
            nm = nelder_mead(top, target, budget=4000, rng=np.random.default_rng(1))
            de = diff_evolution(top, target, budget=4000, rng=np.random.default_rng(1))
        st.session_state[key + "_res"] = (af, nm, de, top.label, sig)
    res = st.session_state.get(key + "_res")
    if res and res[4] == sig:
        af, nm, de, lab, _ = res
        st.markdown(f"Topology: **{lab}**. Every method stops at its first passing design (budget 4,000).")
        rows = [{"Method": "AI, staged (8 means -> 56 samples -> polish)", "Passed": af["success"],
                 "Simulations": af["nfev"], "Time (ms)": f"{af['time'] * 1e3:.1f}"}]
        for nm_, r in (("Nelder-Mead multi-start", nm), ("Differential evolution", de)):
            rows.append({"Method": nm_, "Passed": r["success"], "Simulations": r["nfev"], "Time (ms)": f"{r['time'] * 1e3:.1f}"})
        st.table(rows)
        st.caption("Simulations are cheap circuit sweeps here; with an EM solver each one costs seconds to minutes, "
                   "so the simulation count is the cost that matters. (The design list above simulated all 64 "
                   "candidates per topology to offer several distinct solutions.)")


def yield_block(top, tg, u, f0, key, sig):
    if st.button("Monte-Carlo yield (200 runs)", key=key):
        p = top.to_phys(u[None], np.array([f0]))[0]
        st.session_state[key + "_res"] = (yield_mc(top, tg, p, 200), sig)
    res = st.session_state.get(key + "_res")
    if res and res[1] == sig:
        st.metric("Yield", f"{res[0] * 100:.0f} %")
        st.caption("E24 parts, L +-max(3 %, 0.1 nH), C +-max(2 %, 0.05 pF); microstrip W/L +-15 um, "
                   "er +-0.05, h +-0.018 mm.")


# =========================================================================================== matching
def page_matching():
    st.header("Matching network: load impedance in, matching network out")
    c1, c2, c3 = st.columns(3)
    with c1:
        f0 = st.number_input("Centre frequency f0 (GHz)", 1.0, 40.0, 3.5, 0.1) * 1e9
        rl = st.selectbox("Return-loss goal (dB)", [10.0, 15.0, 20.0], index=1)
        bw = st.number_input("Bandwidth to cover (%)", 0.5, 40.0, 5.0, 0.5) / 100
    with c2:
        src = st.radio("Load", ["R + jX at f0", "Upload .s1p"], horizontal=True)
        load, file_sig = None, None
        if src == "R + jX at f0":
            r = st.number_input("R (ohm)", 1.0, 500.0, 12.0, 1.0)
            x = st.number_input("X (ohm)", -500.0, 500.0, -18.0, 1.0)
            kind = st.radio("Load model", ["series", "parallel"], horizontal=True,
                            help="series: R + jX with X from an L or C. parallel: G || jB (e.g. a transistor output).")
            load = Load(complex(r, x), f0, kind)
        else:
            up = st.file_uploader("Load .s1p (any format, 50 ohm or other reference)", type=["s1p"])
            if up:
                try:
                    fd, S = touchstone.read(up.getvalue().decode(errors="ignore"), 1)
                except (ValueError, np.linalg.LinAlgError) as e:
                    st.error(f"Could not read the file: {e}")
                    return
                s11d = S[:, 0, 0]
                s11d = np.where(np.abs(s11d) > 0.999, 0.999 * s11d / np.maximum(np.abs(s11d), 1e-12), s11d)
                zd = 50 * (1 + s11d) / (1 - s11d)
                if not (fd.min() <= f0 <= fd.max()):
                    st.error("f0 is outside the file's frequency range.")
                else:
                    zl0 = complex(np.interp(f0, fd, zd.real), np.interp(f0, fd, zd.imag))
                    load = Load(zl0, f0, "data", fd, zd)
                    file_sig = hashlib.md5(up.getvalue()).hexdigest()
                    st.caption(f"Z_L(f0) = {zl0.real:.1f} {zl0.imag:+.1f}j ohm (interpolated)")
    with c3:
        tops = [t for t in T.TOPOLOGIES.values() if t.kind == "match" and t.f0_range[0] <= f0 <= t.f0_range[1]]
        st.markdown("**Topologies used at this f0**")
        for t in tops:
            st.markdown(f"- {t.label}")
        st.caption("Lumped: 1-6 GHz (Q_L = 50, Q_C = 150). Microstrip: 4-40 GHz on 0.254 mm, er 3.66 laminate.")
        margin = st.checkbox("Design with margin", value=True,
                             help="Also asks the AI for 1.3x and 1.6x the bandwidth and prefers passing designs from "
                                  "the harder request. Raised Monte-Carlo yield in the benchmark (matching networks).")
    if load is None:
        return
    if load.kind == "data":
        # pick the analytic load model whose frequency behaviour is closest to the file (used only as AI input)
        fb = f0 * (1 + np.linspace(-bw / 2, bw / 2, 11))
        err = {k: np.abs(Load(load.zl0, f0, k).z(fb) - load.z(fb)).sum() for k in ("series", "parallel")}
        cond_kind = min(err, key=err.get)
    else:
        cond_kind = load.kind
    tg = MatchTarget(load, f0, rl, bw)
    tg_in = MatchTarget(Load(load.zl0, f0, cond_kind), f0, rl, bw)      # what the AI is conditioned on
    key = (f0, rl, bw, load.zl0, load.kind, file_sig, margin)
    if abs(gamma(load.zl0)) > 0.9:
        st.warning("|Gamma_L| > 0.9 at f0: outside the training range; results may be poor.")

    if st.button("Generate designs with AI", type="primary"):
        t0 = time.perf_counter()
        sols, n_sim = [], 0
        levels = (0, 1, 2) if margin else (0,)
        for top in tops:
            for L in levels:
                U, _ = model(top.name).candidates(stretched(tg_in, L).cond(), n_samples=56 // len(levels),
                                                  rng=np.random.default_rng(L))
                J, v, a = tg.evaluate(top, U)          # always verified against the real target / true load
                n_sim += len(U)
                for k in range(len(U)):
                    sols.append(dict(top=top, u=U[k], v=v[k], worst=a[k], J=J[k], level=L))
        sols.sort(key=lambda s: (s["v"] > TOL_DB, -s["level"] if s["v"] <= TOL_DB else 0, s["J"], s["worst"]))
        st.session_state["m_sols"] = sols
        st.session_state["m_ai"] = dict(ok=bool(sols[0]["v"] <= TOL_DB), n=n_sim, t=time.perf_counter() - t0)
        st.session_state["m_key"] = key

    if "m_sols" not in st.session_state or st.session_state.get("m_key") != key:
        st.info("Set the target and press **Generate designs with AI**.")
        return
    sols, ai = st.session_state["m_sols"], st.session_state["m_ai"]
    passing = [s for s in sols if s["v"] <= TOL_DB]
    # distinct solutions per topology
    show = []
    for top in tops:
        ps = [s for s in passing if s["top"] is top]
        if ps:
            U = np.array([s["u"] for s in ps])
            show += [ps[i] for i in distinct(U)][:3]
    if not show:
        show = sols[:1]
        st.error(f"No AI candidate meets the goal (closest misses by {sols[0]['v']:.1f} dB). "
                 "Try a smaller bandwidth or lower return-loss goal, or polish with the optimisers below.")
    else:
        st.success(f"{len(passing)} of {ai['n']} AI candidates meet the goal; {len(show)} distinct designs shown "
                   f"({ai['t'] * 1e3:.0f} ms including all {ai['n']} simulations).")
    labels = [f"#{i + 1}  {s['top'].label}  (worst in-band |S11| {s['worst']:.1f} dB)" for i, s in enumerate(show)]
    pick = st.radio("Design", range(len(show)), format_func=lambda i: labels[i])
    s = show[pick]
    top, u = s["top"], s["u"]

    f = f0 * np.linspace(0.5, 1.5, 401)
    m = top.abcd(u[None], np.array([f0]), f[None])
    g = gamma(zin(m, load.z(f)))[0]
    g_bare = gamma(load.z(f))
    c1, c2 = st.columns([3, 2])
    with c1:
        fig = go.Figure()
        fig.add_vrect(x0=f0 * (1 - bw / 2) / 1e9, x1=f0 * (1 + bw / 2) / 1e9, fillcolor=GREEN, opacity=0.12, line_width=0)
        fig.add_hline(y=-rl, line_dash="dash", line_color=GREEN, annotation_text=f"goal -{rl:.0f} dB")
        fig.add_trace(go.Scatter(x=f / 1e9, y=db(g_bare), name="Load alone", line=dict(color=GREY, dash="dot")))
        fig.add_trace(go.Scatter(x=f / 1e9, y=db(g), name="With AI network", line=dict(color=BLUE, width=2.5)))
        fig.update_layout(xaxis_title="Frequency (GHz)", yaxis_title="|S11| (dB)", yaxis_range=[-40, 0], height=380,
                          margin=dict(t=30, b=40), legend=dict(orientation="h", y=1.08))
        st.plotly_chart(fig, width="stretch")
    with c2:
        zin_n = (1 + g) / (1 - g)
        band = np.abs(f / f0 - 1) <= bw / 2
        fig = go.Figure()
        fig.add_trace(go.Scattersmith(real=((1 + g_bare) / (1 - g_bare)).real, imag=((1 + g_bare) / (1 - g_bare)).imag,
                                      mode="lines", name="Load", line=dict(color=GREY, dash="dot")))
        fig.add_trace(go.Scattersmith(real=zin_n.real, imag=zin_n.imag, mode="lines", name="Z_in (0.5-1.5 f0)", line=dict(color=BLUE)))
        fig.add_trace(go.Scattersmith(real=zin_n[band].real, imag=zin_n[band].imag, mode="lines", name="in band",
                                      line=dict(color=GREEN, width=5)))
        fig.update_layout(height=380, margin=dict(t=30, b=10), showlegend=True, legend=dict(orientation="h", y=-0.05))
        st.plotly_chart(fig, width="stretch")
    c1, c2 = st.columns([3, 2])
    with c1:
        st.markdown("**Bill of materials / dimensions** (port 1 = 50 ohm source, port 2 = load)")
        st.table(fmt_bom(top, u, f0))
    sig = (key, top.name, tuple(np.round(u, 6)))
    with c2:
        yield_block(top, tg, u, f0, "m_yield", sig)
        st.download_button("Download network .s2p", s2p_text(top, u, f0, f, f"AI matching network: {top.label}"),
                           file_name=f"match_{top.name}_{f0 / 1e9:.2f}GHz.s2p")
    st.divider()
    compare_block(top, tg, "match_cmp", (key, top.name), cond=tg_in.cond())


# =========================================================================================== filter
def page_filter():
    st.header("Band-pass filter: spec (or reference S-parameters) in, filter out")
    c1, c2, c3 = st.columns(3)
    with c1:
        src = st.radio("Target", ["Specification", "Reference filter .s2p"], horizontal=True)
        skirt = None
        if src == "Specification":
            f0 = st.number_input("Centre frequency f0 (GHz)", 1.0, 40.0, 28.0, 0.1) * 1e9
            fbw = st.number_input("Passband (|S11| <= -RL) bandwidth (%)", 5.0, 80.0, 28.0, 1.0) / 100
            rl = st.number_input("Return loss in passband (dB)", 10.0, 20.0, 15.0, 0.5)
            cheb = 1.15 * FilterTarget(f0, fbw, rl).omega20
            relax = st.checkbox("Relax the skirt", value=True, key="f_relax",
                                help="Default skirt = ideal 3rd-order Chebyshev + 15 %. Distributed stub filters have "
                                     "an asymmetric skirt; 3.5 is a realistic value for the 3-stub microstrip filter.")
            if relax:
                skirt = st.number_input("-20 dB rejection beyond (x passband half-width)", 1.5, 6.0, 3.5, 0.1)
            else:
                st.caption(f"Skirt = ideal 3rd-order Chebyshev + 15 % = {cheb:.2f} x passband half-width")
        else:
            rl = st.number_input("Return-loss level that defines the passband (dB)", 10.0, 20.0, 15.0, 0.5)
            up = st.file_uploader("Reference .s2p", type=["s2p"])
            if not up:
                return
            try:
                fd, S = touchstone.read(up.getvalue().decode(errors="ignore"), 2)
            except (ValueError, np.linalg.LinAlgError) as e:
                st.error(f"Could not read the file: {e}")
                return
            pos = fd > 0
            if pos.sum() < 10:
                st.error("The file needs at least 10 frequency points above 0 Hz.")
                return
            fd, S = fd[pos], S[pos]
            fg = np.geomspace(fd.min(), fd.max(), 2000)
            i11 = np.interp(fg, fd, db(S[:, 0, 0]))
            i21 = np.interp(fg, fd, db(S[:, 1, 0]))
            fc, bwx, sk, ok = filter_spec_from_sweep(fg[None], i11[None], i21[None], rl)
            if not ok[0]:
                st.error("Could not find a passband with this return-loss level and a -20 dB skirt in the file.")
                return
            f0, fbw, skirt = float(fc[0]), float(bwx[0]), float(sk[0]) * 1.05
            st.caption(f"Extracted: f0 = {f0 / 1e9:.3f} GHz, passband {fbw * 100:.1f} %, -20 dB point at "
                       f"{sk[0]:.2f} x half-width (required: {skirt:.2f}, 5 % margin)")
    tg = FilterTarget(f0, fbw, rl, skirt)
    with c2:
        tops = [t for t in T.TOPOLOGIES.values() if t.kind == "filter" and t.f0_range[0] <= f0 <= t.f0_range[1]]
        st.markdown("**Topologies used at this f0**")
        for t in tops:
            st.markdown(f"- {t.label}")
        st.caption("Practical ranges: lumped ladder ~10-40 % bandwidth (1-6 GHz); 3-stub microstrip ~25-60 % (4-40 GHz).")
    with c3:
        st.markdown("**Pass/fail mask**")
        st.markdown(f"- passband {fbw * 100:.1f} %: |S11| <= -{max(rl - 3, 7):.1f} dB\n"
                    f"- from {tg.skirt_req:.2f} to {1.3 * tg.skirt_req:.2f} x passband half-width: |S21| <= -20 dB")
        st.caption("3 dB return-loss allowance for component / conductor loss. Bandwidths use the band-pass "
                   "frequency transform y = f/f0 - f0/f.")
    if not tops:
        st.error("No topology covers this frequency.")
        return
    if tg.skirt_req * fbw > Y_MAX:
        st.warning("The -20 dB point lies beyond 0.57-1.74 f0, so only the passband is checked. "
                   "Use a narrower passband or a tighter skirt.")
    if st.button("Generate designs with AI", type="primary"):
        t0 = time.perf_counter()
        sols, n = [], 0
        for top in tops:
            r = ai_design(top, tg, model(top.name), rng=np.random.default_rng(0), polish=False)
            n += len(r["U"])
            for k in range(len(r["U"])):
                sols.append(dict(top=top, u=r["U"][k], v=r["vmax"][k], J=r["J"][k], worst=r["aux"][k]))
        sols.sort(key=lambda s: (s["v"] > TOL_DB, s["J"], s["worst"]))
        st.session_state["f_sols"] = sols
        st.session_state["f_ai"] = dict(ok=bool(sols[0]["v"] <= TOL_DB), n=n, t=time.perf_counter() - t0)
        st.session_state["f_key"] = (f0, fbw, rl, skirt)
    if "f_sols" not in st.session_state or st.session_state.get("f_key") != (f0, fbw, rl, skirt):
        st.info("Set the target and press **Generate designs with AI**.")
        return
    sols, ai = st.session_state["f_sols"], st.session_state["f_ai"]
    passing = [s for s in sols if s["v"] <= TOL_DB]
    show = []
    for top in tops:
        ps = [s for s in passing if s["top"] is top]
        if ps:
            show += [ps[i] for i in distinct(np.array([s["u"] for s in ps]))][:3]
    if not show:
        show = sols[:1]
        st.error(f"No AI candidate meets the mask (closest misses by {sols[0]['v']:.1f} dB). The spec may be outside "
                 "what these topologies can realise; try the optimisers below.")
    else:
        st.success(f"{len(passing)} of {ai['n']} AI candidates meet the mask; {len(show)} distinct designs shown "
                   f"({ai['t'] * 1e3:.0f} ms including all simulations).")
    labels = [f"#{i + 1}  {s['top'].label}  (worst passband |S11| {s['worst']:.1f} dB)" for i, s in enumerate(show)]
    pick = st.radio("Design", range(len(show)), format_func=lambda i: labels[i])
    s = show[pick]
    top, u = s["top"], s["u"]

    f = f0 * np.geomspace(0.4, 2.0, 801)
    s11, _, s21, _ = (x[0] for x in s_params(top.abcd(u[None], np.array([f0]), f[None])))
    i21, i11 = tg.ideal((f / f0 - f0 / f) / tg.fbw3)
    fm, pb, sb = tg.mask()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=f / 1e9, y=i21, name="Ideal Chebyshev |S21|", line=dict(color=GREY, dash="dot")))
    fig.add_trace(go.Scatter(x=f / 1e9, y=db(s21), name="AI |S21|", line=dict(color=BLUE, width=2.5)))
    fig.add_trace(go.Scatter(x=f / 1e9, y=db(s11), name="AI |S11|", line=dict(color=ORANGE, width=2)))
    lo_sb, hi_sb = fm[sb][fm[sb] < f0], fm[sb][fm[sb] > f0]
    for seg in (lo_sb, hi_sb):
        if len(seg):
            fig.add_trace(go.Scatter(x=[seg.min() / 1e9, seg.max() / 1e9], y=[-20, -20], mode="lines", showlegend=False,
                                     line=dict(color=RED, width=4)))
    fig.add_trace(go.Scatter(x=[fm[pb].min() / 1e9, fm[pb].max() / 1e9], y=[-max(rl - 3, 7)] * 2, mode="lines",
                             name="Mask", line=dict(color=RED, width=4)))
    fig.update_layout(xaxis_title="Frequency (GHz)", yaxis_title="|S| (dB)", yaxis_range=[-50, 2], height=420,
                      margin=dict(t=30, b=40), legend=dict(orientation="h", y=1.08))
    st.plotly_chart(fig, width="stretch")
    c1, c2 = st.columns([3, 2])
    with c1:
        st.markdown("**Bill of materials / dimensions**" + (" (short-circuited stubs need a via at the far end)" if top.tech == "MS" else ""))
        st.table(fmt_bom(top, u, f0))
        il = -db(s21[np.argmin(np.abs(f - f0))])
        st.caption(f"Insertion loss at f0: {il:.2f} dB (finite Q / dielectric and conductor loss).")
    fkey = st.session_state["f_key"]
    sig = (fkey, top.name, tuple(np.round(u, 6)))
    with c2:
        yield_block(top, tg, u, f0, "f_yield", sig)
        st.download_button("Download filter .s2p", s2p_text(top, u, f0, f, f"AI band-pass filter: {top.label}"),
                           file_name=f"filter_{top.name}_{f0 / 1e9:.2f}GHz.s2p")
    st.divider()
    compare_block(top, tg, "filter_cmp", (fkey, top.name))


# =========================================================================================== results
def page_results():
    st.header("Benchmark: AI vs conventional optimisers")
    p = ROOT / "results/summary.json"
    if not p.exists():
        st.warning("Run experiments/make_figures.py first.")
        return
    S = json.load(open(p))
    st.markdown(S["headline_md"])
    st.table(S["table"])
    for fig in ["benchmark.png", "examples.png", "yield.png"]:
        fp = ROOT / "figures" / fig
        if fp.exists():
            st.image(str(fp), width="stretch")


def page_about():
    st.markdown((ROOT / "dashboard/ABOUT.md").read_text())


PAGES = {"Matching network": page_matching, "Band-pass filter": page_filter,
         "Benchmark results": page_results, "About": page_about}
with st.sidebar:
    st.title("RF Inverse Design Lab")
    st.caption("Target in, circuit out: a generative model proposes 64 designs in one shot; each is verified by "
               "exact circuit simulation.")
    page = st.radio("Page", list(PAGES))
PAGES[page]()
