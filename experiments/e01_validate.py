"""E01 - cross-check the in-house vectorised simulator against scikit-rf.

1. Microstrip eps_eff(f) and Z0 against skrf MLine (Hammerstad-Jensen + Kirschning-Jansen, zero thickness).
2. Complete networks (all five topologies, lossless and lossy) against networks cascaded with skrf.
Writes results/e01_validate.json.
"""
import json, sys, warnings
from pathlib import Path
import numpy as np
import skrf as rf
from skrf.media import MLine

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rfinv import microstrip as ms, topologies as T
from rfinv.network import s_params, db

warnings.filterwarnings("ignore")
SUB = ms.SUBSTRATE
out = {}

# ---------------------------------------------------------------- 1. line parameters
f = np.linspace(1e9, 40e9, 79)
freq = rf.Frequency.from_f(f, unit="Hz")
rows = []
for w in [0.1, 0.25, 0.55, 1.0, 2.5]:
    m = MLine(frequency=freq, w=w * 1e-3, h=SUB["h_mm"] * 1e-3, t=None, ep_r=SUB["er"], tand=0.0,
              rho=1 / SUB["sigma"], rough=0.0, model="hammerstadjensen", disp="kirschningjansen",
              diel="frequencyinvariant", compatibility_mode="qucs")
    ee_ref = np.real(m.ep_reff_f)
    z_ref = np.real(m.z0_characteristic)
    ee = ms.eps_eff(w, f)
    z0 = ms.z0_dispersive(w, f)
    rows.append(dict(w_mm=w, z0_1GHz=float(z0[0]), z0_40GHz=float(z0[-1]),
                     max_eps_eff_err_pct=float(np.max(np.abs(ee / ee_ref - 1)) * 100),
                     max_z0_err_pct=float(np.max(np.abs(z0 / z_ref - 1)) * 100)))
out["line"] = rows

# ---------------------------------------------------------------- 2. full networks
def skrf_lc(name, p, fr, lossless):
    w = 2 * np.pi * fr.f
    QL = 1e15 if lossless else T.Q_L
    QC = 1e15 if lossless else T.Q_C
    def ind(l):  # series inductor with ESR
        z = 1j * w * l * 1e-9 + w * l * 1e-9 / QL
        return z
    def cap(c):
        b = w * c * 1e-12
        return 1 / (b * QC) - 1j / b
    def series_z(z):
        n = rf.Network(frequency=fr, z0=50)
        s = np.zeros((len(w), 2, 2), complex)
        s[:, 0, 0] = s[:, 1, 1] = z / (z + 100); s[:, 0, 1] = s[:, 1, 0] = 100 / (z + 100)
        n.s = s; return n
    def shunt_z(z):
        n = rf.Network(frequency=fr, z0=50)
        y = 1 / z
        s = np.zeros((len(w), 2, 2), complex)
        s[:, 0, 0] = s[:, 1, 1] = -y * 50 / (2 + y * 50); s[:, 0, 1] = s[:, 1, 0] = 2 / (2 + y * 50)
        n.s = s; return n
    if name == "match_lc_lp":
        return shunt_z(cap(p[0])) ** series_z(ind(p[1])) ** shunt_z(cap(p[2]))
    if name == "match_lc_hp":
        return shunt_z(ind(p[0])) ** series_z(cap(p[1])) ** shunt_z(ind(p[2]))
    if name == "filter_lc_bp3":
        zs = ind(p[0]) + cap(p[1])
        zp = 1 / (1 / ind(p[2]) + 1 / cap(p[3]))
        return series_z(zs) ** shunt_z(zp) ** series_z(zs)


def mline(fr, w_mm, lossless):
    # skrf computes no conductor loss for zero-thickness strips, so the "lossy" check covers dielectric loss
    return MLine(frequency=fr, z0_port=50, w=w_mm * 1e-3, h=SUB["h_mm"] * 1e-3, t=None, ep_r=SUB["er"],
                 tand=0.0 if lossless else SUB["tand"], rho=1 / SUB["sigma"], rough=0.0,
                 model="hammerstadjensen", disp="kirschningjansen", diel="frequencyinvariant", compatibility_mode="qucs")


def skrf_ms(name, p, fr, lossless):
    if name == "match_ms_stub":
        ws, ls, wl, ll = p
        ms_s, ms_l = mline(fr, ws, lossless), mline(fr, wl, lossless)
        dl = ms.open_end_mm(ws, fr.f)  # skrf has no open-end model, so the same extension is applied  # same open-end model (skrf has no open-end extension)
        # open stub with frequency-dependent extension: build per-frequency via input admittance
        y = np.tanh(ms_s.gamma * (ls + dl) * 1e-3) / ms_s.z0_characteristic
        n = rf.Network(frequency=fr, z0=50)
        s = np.zeros((len(fr.f), 2, 2), complex)
        s[:, 0, 0] = s[:, 1, 1] = -y * 50 / (2 + y * 50); s[:, 0, 1] = s[:, 1, 0] = 2 / (2 + y * 50)
        n.s = s
        return n ** ms_l.line(ll * 1e-3, unit="m")
    if name == "filter_ms_stub3":
        ws1, ws2, wc, ls1, ls2, lc = p
        m1, m2, mc = mline(fr, ws1, lossless), mline(fr, ws2, lossless), mline(fr, wc, lossless)
        def sh(m, l):
            return m.shunt(m.line(l * 1e-3, unit="m") ** m.short())
        tl = mc.line(lc * 1e-3, unit="m")
        return sh(m1, ls1) ** tl ** sh(m2, ls2) ** tl ** sh(m1, ls1)


rng = np.random.default_rng(0)
net_rows = []
for name, top in T.TOPOLOGIES.items():
    for lossless in (True, False):
        errs = []
        for k in range(5):
            f0 = np.exp(rng.uniform(*np.log(top.f0_range)))
            u = rng.uniform(0.15, 0.85, size=(1, top.d))
            p = top.to_phys(u, np.array([f0]))
            fr = rf.Frequency.from_f(np.linspace(0.5 * f0, 1.5 * f0, 101), unit="Hz")
            if top.tech == "LC":
                if lossless:
                    T.Q_L, T.Q_C = 1e15, 1e15
                m = top.abcd_phys(p, fr.f[None, :])
                T.Q_L, T.Q_C = 50.0, 150.0
                ref = skrf_lc(name, p[0], fr, lossless)
            else:
                sub = dict(SUB, tand=0.0 if lossless else SUB["tand"], sigma=1e30)  # conductor loss: see mline()
                m = top.abcd_phys(p, fr.f[None, :], sub)
                ref = skrf_ms(name, p[0], fr, lossless)
            s11, _, s21, _ = (x[0] for x in s_params(m))
            e = max(np.max(np.abs(db(s21, -60) - db(ref.s[:, 1, 0], -60))), np.max(np.abs(db(s11, -60) - db(ref.s[:, 0, 0], -60))))
            errs.append(float(e))
        net_rows.append(dict(topology=name, lossless=lossless, max_abs_err_db=max(errs)))
out["networks"] = net_rows
(ROOT / "results").mkdir(exist_ok=True)
json.dump(out, open(ROOT / "results/e01_validate.json", "w"), indent=1)
for r in rows: print(r)
for r in net_rows: print(r)
