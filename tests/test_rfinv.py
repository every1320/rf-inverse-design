"""Regression / robustness tests.  Run:  python -m pytest -q tests
(scikit-rf tests are skipped if scikit-rf is not installed)."""
import sys
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rfinv import topologies as T, microstrip as ms, touchstone
from rfinv.mdn import MDN
from rfinv.designer import ai_design, ai_design_margin, distinct
from rfinv.baselines import nelder_mead, diff_evolution
from rfinv.network import s_params, db
from rfinv.specs import (Load, MatchTarget, FilterTarget, TOL_DB, symmetric_bw, BW_DELTA, filter_spec_from_sweep,
                         stretched)
from rfinv.tolerance import yield_mc, snap_e24, as_built

MODELS = {n: MDN(n) for n in T.TOPOLOGIES}


# ------------------------------------------------------------------ simulator physics
def test_lossless_networks_are_passive_and_reciprocal():
    rng = np.random.default_rng(0)
    for top in T.TOPOLOGIES.values():
        u = rng.uniform(size=(200, top.d))
        f0 = np.exp(rng.uniform(*np.log(top.f0_range), 200))
        f = f0[:, None] * np.linspace(0.5, 1.5, 31)[None]
        s11, s12, s21, s22 = s_params(top.abcd(u, f0, f, T.LOSSLESS))
        assert np.allclose(s12, s21, atol=1e-9), top.name
        assert np.allclose(np.abs(s11) ** 2 + np.abs(s21) ** 2, 1, atol=1e-6), top.name


def test_lossy_networks_dissipate():
    rng = np.random.default_rng(1)
    for top in T.TOPOLOGIES.values():
        u = rng.uniform(size=(200, top.d))
        f0 = np.exp(rng.uniform(*np.log(top.f0_range), 200))
        f = f0[:, None] * np.linspace(0.5, 1.5, 31)[None]
        s11, _, s21, _ = s_params(top.abcd(u, f0, f))
        p = np.abs(s11) ** 2 + np.abs(s21) ** 2
        assert np.all(np.isfinite(p)) and np.all(p <= 1 + 1e-9), top.name


def test_quarter_wave_line_length():
    w = ms.width_for_z0(50.0)
    assert abs(ms.static(w)[1] - 50) < 0.01
    l = ms.length_mm(w, 90, 28e9)
    _, g = ms.line(w, 28e9)
    assert abs(np.imag(g) * l * 1e-3 - np.pi / 2) < 1e-9


def test_phys_roundtrip():
    rng = np.random.default_rng(2)
    for top in T.TOPOLOGIES.values():
        u = rng.uniform(0.01, 0.99, size=(100, top.d))
        f0 = np.exp(rng.uniform(*np.log(top.f0_range), 100))
        assert np.allclose(top.from_phys(top.to_phys(u, f0), f0), u, atol=1e-9), top.name


def test_microstrip_vs_scikit_rf():
    rf = pytest.importorskip("skrf")
    from skrf.media import MLine
    f = np.linspace(1e9, 40e9, 40)
    fr = rf.Frequency.from_f(f, unit="Hz")
    for w in (0.1, 0.55, 2.5):
        m = MLine(frequency=fr, z0_port=50, w=w * 1e-3, h=0.254e-3, t=None, ep_r=3.66, tand=0, rough=0,
                  model="hammerstadjensen", disp="kirschningjansen", diel="frequencyinvariant", compatibility_mode="qucs")
        assert np.allclose(ms.eps_eff(w, f), np.real(m.ep_reff_f), rtol=1e-9)
        assert np.allclose(ms.z0_dispersive(w, f), np.real(m.z0_characteristic), rtol=1e-6)


# ------------------------------------------------------------------ specs
def test_symmetric_bw():
    g = np.where(np.abs(BW_DELTA) <= 0.05, -20.0, -5.0)[None]
    bw = symmetric_bw(g, BW_DELTA, 10.0)[0]
    assert 0.09 < bw <= 0.1


def test_filter_spec_extraction_matches_ideal_chebyshev():
    from rfinv import data as D
    top = T.TOPOLOGIES["filter_lc_bp3"]
    for rl, fbw in [(12, 0.1), (15, 0.2), (20, 0.35)]:
        g = D.cheb_g(3, rl); w0 = 2 * np.pi * 3e9
        p = np.array([[g[0] * 50 / (w0 * fbw) * 1e9, fbw / (g[0] * 50 * w0) * 1e12,
                       fbw * 50 / (w0 * g[1]) * 1e9, g[1] / (50 * w0 * fbw) * 1e12]])
        f = 3e9 * np.geomspace(0.25, 2.5, 4000)[None]
        s11, _, s21, _ = s_params(top.abcd_phys(p, f, T.LOSSLESS))
        fc, bw, sk, ok = filter_spec_from_sweep(f, db(s11, -80), db(s21, -80), rl - 0.05)
        t = FilterTarget(3e9, fbw, rl)
        assert ok[0] and abs(fc[0] / 3e9 - 1) < 1e-3 and abs(bw[0] / fbw - 1) < 0.01 and abs(sk[0] / t.omega20 - 1) < 0.01
        J, v, _ = t.evaluate(top, P=p, sub=T.LOSSLESS)
        assert v[0] <= TOL_DB                      # the ideal synthesis passes its own mask


def test_filter_mask_always_has_stopband_in_benchmark_ranges():
    sys.path.insert(0, str(ROOT / "experiments"))
    from targets import make_targets
    for name in ("filter_lc_bp3", "filter_ms_stub3"):
        for t in make_targets(name, 120):
            _, pb, sb = t.mask()
            assert sb.sum() >= 2 and pb.sum() == 41


def test_stretched_is_harder():
    m = MatchTarget(Load(20 - 10j, 3e9), 3e9, 15, 0.1)
    assert stretched(m, 2).bw > m.bw
    f = FilterTarget(28e9, 0.3, 15, 3.5)
    s = stretched(f, 1)
    assert s.fbw_ripple > f.fbw_ripple and s.rl_db > f.rl_db and s.skirt_req < f.skirt_req


# ------------------------------------------------------------------ touchstone
def _write_skrf(S, f, fmt, z0, nports):
    import os, tempfile
    import skrf as rf
    n = rf.Network(frequency=rf.Frequency.from_f(f, unit="Hz"), s=S, z0=z0)
    d = tempfile.mkdtemp()
    n.write_touchstone(os.path.join(d, "x"), form=fmt.lower(), skrf_comment=False)
    p = os.path.join(d, f"x.s{nports}p")
    return open(p).read()


@pytest.mark.parametrize("fmt", ["RI", "MA", "DB"])
@pytest.mark.parametrize("nports", [1, 2])
def test_touchstone_read_vs_scikit_rf(fmt, nports):
    pytest.importorskip("skrf")
    rng = np.random.default_rng(3)
    f = np.linspace(1e9, 10e9, 23)
    S = 0.6 * (rng.standard_normal((23, nports, nports)) + 1j * rng.standard_normal((23, nports, nports))) / 2
    if nports == 2:
        S[:, 1, 0] = S[:, 0, 1] * 1.3            # non-reciprocal: catches S21/S12 swaps
    txt = _write_skrf(S, f, fmt, 50, nports)
    f2, S2 = touchstone.read(txt, nports)
    assert np.allclose(f2, f) and np.allclose(S2, S, atol=1e-6)


def test_touchstone_renormalisation_75_ohm():
    pytest.importorskip("skrf")
    f = np.linspace(1e9, 3e9, 11)
    z = 30 + 1j * np.linspace(-20, 20, 11)
    S75 = ((z - 75) / (z + 75))[:, None, None]
    txt = _write_skrf(S75, f, "RI", 75, 1)
    _, S50 = touchstone.read(txt, 1)
    assert np.allclose(S50[:, 0, 0], (z - 50) / (z + 50), atol=1e-9)


def test_touchstone_v2_keywords_unsorted_and_comments():
    txt = """! comment
[Version] 2.0
# MHz S MA R 50
[Number of Ports] 1
[Network Data]
2000 0.5 10 ! inline
1000 0.4 -20
1500 0.45 0
[End]
"""
    f, S = touchstone.read(txt, 1)
    assert np.allclose(f, [1e9, 1.5e9, 2e9]) and np.isclose(abs(S[0, 0, 0]), 0.4)


def test_touchstone_rejects_y_parameters():
    with pytest.raises(ValueError):
        touchstone.read("# GHz Y RI R 50\n1 0.1 0.1\n", 1)


def test_s2p_writer_roundtrip():
    top = T.TOPOLOGIES["filter_ms_stub3"]
    u = np.full((1, top.d), 0.5); f = np.linspace(20e9, 36e9, 51)
    s11, s12, s21, s22 = (x[0] for x in s_params(top.abcd(u, np.array([28e9]), f[None])))
    f2, S = touchstone.read(touchstone.write_s2p(f, s11, s21, s12, s22, "test"), 2)
    assert np.allclose(S[:, 0, 0], s11) and np.allclose(S[:, 1, 0], s21) and np.allclose(S[:, 0, 1], s12)


# ------------------------------------------------------------------ AI pipeline robustness
def test_mixture_weights_valid():
    rng = np.random.default_rng(4)
    for name, m in MODELS.items():
        c = rng.normal(0, 3, size=(50, len(m.mean))) * m.std + m.mean    # far outside the training range too
        w, mu, sig = m.mixture(c)
        assert np.all(np.isfinite(w)) and np.allclose(w.sum(1), 1) and np.all(np.isfinite(mu)) and np.all(sig > 0)
        U, _ = m.candidates(c[0], 56, rng)
        assert U.shape == (64, m.d) and np.all((U >= 0) & (U <= 1))


def test_matching_random_and_extreme_targets():
    rng = np.random.default_rng(5)
    loads = [complex(r, x) for r in (1, 5, 50, 200, 500) for x in (-500, -50, 0, 50, 500)]
    n_ok = 0
    for i, zl in enumerate(loads):
        f0 = float(np.exp(rng.uniform(np.log(1e9), np.log(40e9))))
        for kind in ("series", "parallel"):
            tg = MatchTarget(Load(zl, f0, kind), f0, float(rng.choice([10, 15, 20])), float(rng.uniform(0.005, 0.4)))
            for top in T.TOPOLOGIES.values():
                if top.kind != "match" or not (top.f0_range[0] <= f0 <= top.f0_range[1]):
                    continue
                r = ai_design(top, tg, MODELS[top.name], rng=rng, polish=False)
                assert np.all(np.isfinite(r["J"])) and np.all(np.isfinite(r["aux"])), (zl, f0, top.name)
                m = ai_design_margin(top, tg, MODELS[top.name], rng=rng)
                assert np.all(np.isfinite(m["u"]))
                n_ok += r["success_ai"]
    assert n_ok > 0


def test_matching_with_tabulated_load():
    f = np.linspace(2e9, 5e9, 31)
    z = 10 + 1j * 2 * np.pi * f * 1e-9 - 1j / (2 * np.pi * f * 2e-12)
    load = Load(complex(np.interp(3.5e9, f, z.real), np.interp(3.5e9, f, z.imag)), 3.5e9, "data", f, z)
    tg = MatchTarget(load, 3.5e9, 15, 0.05)
    cond = MatchTarget(Load(load.zl0, 3.5e9, "series"), 3.5e9, 15, 0.05).cond()
    r = ai_design(T.TOPOLOGIES["match_lc_lp"], tg, MODELS["match_lc_lp"], cond=cond)
    assert r["success"]


def test_filter_random_and_extreme_specs():
    rng = np.random.default_rng(6)
    for _ in range(60):
        f0 = float(np.exp(rng.uniform(np.log(1e9), np.log(40e9))))
        tg = FilterTarget(f0, float(rng.uniform(0.05, 0.8)), float(rng.uniform(10, 20)),
                          float(rng.uniform(1.5, 6.0)) if rng.uniform() < 0.5 else None)
        for top in T.TOPOLOGIES.values():
            if top.kind != "filter" or not (top.f0_range[0] <= f0 <= top.f0_range[1]):
                continue
            r = ai_design(top, tg, MODELS[top.name], rng=rng, polish=False)
            assert np.all(np.isfinite(r["J"])), (f0, tg, top.name)


def test_benchmark_numbers_reproduce():
    """Spot-check: rerun 10 E02 targets per topology and compare AI/NM success with the stored results."""
    import json
    sys.path.insert(0, str(ROOT / "experiments"))
    from targets import make_targets
    for name, top in T.TOPOLOGIES.items():
        rec = json.load(open(ROOT / f"results/e02_{name}.json"))["records"]
        for i, tg in enumerate(make_targets(name, 10)):
            af = ai_design(top, tg, MODELS[name], rng=np.random.default_rng(100 + i), staged=True)
            nm = nelder_mead(top, tg, budget=4000, rng=np.random.default_rng(200 + i))
            assert af["success"] == rec[i]["ai_fast"]["success"] and af["nfev"] == rec[i]["ai_fast"]["nfev"], (name, i)
            assert nm["success"] == rec[i]["nm"]["success"] and nm["nfev"] == rec[i]["nm"]["nfev"], (name, i)


def test_yield_and_e24():
    assert np.allclose(snap_e24([1.04, 2.25, 2.33, 47.0, 0.098]), [1.0, 2.2, 2.4, 47.0, 0.1])   # nearest in log scale
    for name, top in T.TOPOLOGIES.items():
        f0 = float(np.sqrt(top.f0_range[0] * top.f0_range[1]))
        tg = MatchTarget(Load(20 - 15j, f0), f0, 10, 0.05) if top.kind == "match" else FilterTarget(f0, 0.3, 15, 3.5)
        p = top.to_phys(np.full((1, top.d), 0.5), np.array([f0]))[0]
        y = yield_mc(top, tg, p, 50)
        assert 0 <= y <= 1
        assert as_built(top, p[None]).shape == (1, len(top.phys_names))


def test_distinct():
    U = np.array([[0, 0], [0.01, 0], [0.5, 0.5], [0.51, 0.5], [1, 1]])
    assert distinct(U) == [0, 2, 4]


def test_baselines_on_easy_target():
    top = T.TOPOLOGIES["match_lc_lp"]
    tg = MatchTarget(Load(25 - 10j, 2.4e9), 2.4e9, 10, 0.05)
    assert nelder_mead(top, tg, rng=np.random.default_rng(0))["success"]
    assert diff_evolution(top, tg, rng=np.random.default_rng(0))["success"]
