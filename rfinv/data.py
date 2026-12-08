"""Training-data generation. Every sample is an exact circuit simulation (no EM solver, no surrogate)."""
import numpy as np

from . import microstrip as ms
from . import topologies as T
from .network import s_params, zin, zout, gamma, db, Z0_REF
from .specs import (BW_DELTA, symmetric_bw, load_z_batch, match_cond, filter_cond, filter_spec_from_sweep)

RL_GOALS = (10.0, 15.0, 20.0)


def _logu(rng, lo, hi, n):
    return np.exp(rng.uniform(np.log(lo), np.log(hi), n))


# ------------------------------------------------------------------------------------- matching
def gen_match(top, n_raw, rng, chunk=20000, keep_frac=0.5):
    """Random designs -> the load each one matches perfectly at f0 (conjugate of its output impedance)
    -> matched bandwidth at 10/15/20 dB return loss. Re-sampled so loads cover the Smith chart evenly."""
    U, F0, G, KP, BW = [], [], [], [], []
    for s in range(0, n_raw, chunk):
        n = min(chunk, n_raw - s)
        u = rng.uniform(size=(n, top.d))
        f0 = _logu(rng, *top.f0_range, n)
        zl0 = np.conj(zout(top.abcd(u, f0, f0[:, None]))[:, 0])
        g = gamma(zl0)
        ok = np.isfinite(g) & (np.abs(g) <= 0.9) & (zl0.real > 0)
        u, f0, zl0, g = u[ok], f0[ok], zl0[ok], g[ok]
        kp = rng.uniform(size=len(u)) < 0.5
        f = f0[:, None] * (1 + BW_DELTA[None, :])
        gin = db(gamma(zin(top.abcd(u, f0, f), load_z_batch(zl0, f0, kp, f))))
        bw = np.stack([symmetric_bw(gin, BW_DELTA, rl) for rl in RL_GOALS], 1)
        U.append(u); F0.append(f0); G.append(g); KP.append(kp); BW.append(bw)
    U, F0, G, KP, BW = map(np.concatenate, (U, F0, G, KP, BW))
    # even coverage of the Smith chart: weight ~ 1 / local density of Gamma_L
    h, xe, ye = np.histogram2d(G.real, G.imag, bins=24, range=[[-1, 1], [-1, 1]])
    ix = np.clip(np.digitize(G.real, xe) - 1, 0, 23)
    iy = np.clip(np.digitize(G.imag, ye) - 1, 0, 23)
    w = 1 / h[ix, iy]
    n_keep = int(len(U) * keep_frac)
    sel = rng.choice(len(U), n_keep, replace=False, p=w / w.sum())
    return dict(u=U[sel], f0=F0[sel], g=G[sel], kp=KP[sel], bw=BW[sel])


def match_rows(d):
    """One training row per (design, return-loss goal); goals with < 0.2 % bandwidth are dropped."""
    conds, us = [], []
    for k, rl in enumerate(RL_GOALS):
        ok = d["bw"][:, k] >= 0.002
        conds.append(match_cond(d["g"][ok], d["kp"][ok], d["f0"][ok], np.full(ok.sum(), rl), d["bw"][ok, k]))
        us.append(d["u"][ok])
    return np.concatenate(conds), np.concatenate(us).astype(np.float32)


# ------------------------------------------------------------------------------------- filters
def cheb_g(n, rl_db):
    """Chebyshev low-pass prototype g1..gn (g0 = 1)."""
    lr = -10 * np.log10(1 - 10 ** (-rl_db / 10))          # ripple in dB
    beta = np.log(1 / np.tanh(lr / 17.37))
    gam = np.sinh(beta / (2 * n))
    a = [np.sin((2 * k - 1) * np.pi / (2 * n)) for k in range(1, n + 1)]
    b = [gam**2 + np.sin(k * np.pi / n) ** 2 for k in range(1, n + 1)]
    g = [2 * a[0] / gam]
    for k in range(1, n):
        g.append(4 * a[k - 1] * a[k] / (b[k - 1] * g[k - 1]))
    return np.array(g)


def _filter_extract(top, u, f0_nom, rng):
    """Simulate the LOSSLESS circuit on a wide sweep and measure its spec for each return-loss goal.
    One row per (design, goal): condition = (fc, goal, bandwidth at goal, skirt ratio); target = design vector
    expressed relative to fc. The AI therefore learns the inverse of the lossless circuit; losses
    (Q, tan d, conductor) are applied only when candidates are verified."""
    f = f0_nom[:, None] * np.geomspace(0.25, 2.5, 900)[None, :]
    s11, _, s21, _ = s_params(top.abcd(u, f0_nom, f, T.LOSSLESS))
    s11, s21 = db(s11, -80), db(s21, -80)
    P = top.to_phys(u, f0_nom)
    rows = dict(cond=[], u=[])
    rng = rng or np.random.default_rng(0)
    for lo_g, hi_g in ((10.0, 13.34), (13.33, 16.67), (16.66, 20.0)):   # one continuous goal per stratum
        rl = rng.uniform(lo_g, hi_g, len(u))
        fc, bw, sk, ok = filter_spec_from_sweep(f, s11, s21, rl[:, None])
        ok &= (bw >= 0.02) & (bw <= 1.2) & (fc >= top.f0_range[0]) & (fc <= top.f0_range[1]) & (sk < 6)
        ua = top.from_phys(P[ok], fc[ok])
        inb = np.all((ua >= 0) & (ua <= 1), 1)
        rows["cond"].append(filter_cond(fc[ok][inb], rl[ok][inb], bw[ok][inb], sk[ok][inb]))
        rows["u"].append(ua[inb])
    return {k: np.concatenate(v) for k, v in rows.items()}


def gen_filter_lc(top, n_raw, rng, chunk=20000):
    out = []
    for s in range(0, n_raw, chunk):
        n = min(chunk, n_raw - s)
        rl = rng.uniform(10, 25, n)
        fbw = _logu(rng, 0.06, 0.6, n)
        f0 = _logu(rng, *top.f0_range, n)
        w0 = 2 * np.pi * f0
        g = np.stack([cheb_g(3, r) for r in rl])
        p = np.stack([g[:, 0] * Z0_REF / (w0 * fbw) * 1e9, fbw / (g[:, 0] * Z0_REF * w0) * 1e12,
                      fbw * Z0_REF / (w0 * g[:, 1]) * 1e9, g[:, 1] / (Z0_REF * w0 * fbw) * 1e12], 1)
        sig = rng.uniform(0.0, 0.15, (n, 1))                 # from almost-ideal to badly detuned
        p *= np.exp(rng.normal(0, 1, p.shape) * sig)
        u = top.from_phys(p, f0)
        ok = np.all((u >= 0) & (u <= 1), 1)
        out.append(_filter_extract(top, u[ok], f0[ok], rng))
    return {k: np.concatenate([o[k] for o in out]) for k in out[0]}


def stub_filter_synthesis(fbw, rl_db, h=2.0):
    """Short-circuited-stub band-pass synthesis, n = 3 (Hong & Lancaster, 2nd ed., sec. 5.2.2).
    Returns stub impedances Z1(=Z3), Z2 and connecting-line impedance Z12 (ohm)."""
    g = cheb_g(3, rl_db)
    g0, g1, g2, g4 = 1.0, g[0], g[1], 1.0   # symmetric n = 3: g3 = g1
    th = np.pi / 2 * (1 - fbw / 2)
    y0 = 1 / Z0_REF
    j12 = g0 * np.sqrt(h * g1 / g2)
    j23 = g0 * np.sqrt(h * g1 * g4 / g2)
    t = (h * g0 * g1 * np.tan(th) / 2) ** 2
    n12, n23 = np.sqrt(j12**2 + t), np.sqrt(j23**2 + t)
    y1 = g0 * y0 * (1 - h / 2) * g1 * np.tan(th) + y0 * (n12 - j12)
    y2 = y0 * (n12 + n23 - j12 - j23)
    return 1 / y1, 1 / y2, 1 / (y0 * j12)


def gen_filter_ms(top, n_raw, rng, chunk=4000):
    """Half the designs come from synthesis + perturbation, half are uniformly random."""
    out = []
    span = np.log(2.5) - np.log(0.1)
    for s in range(0, n_raw, chunk):
        n = min(chunk, n_raw - s)
        f0 = _logu(rng, *top.f0_range, n)
        u = rng.uniform(size=(n, top.d))
        half = n // 2
        fbw = _logu(rng, 0.2, 1.0, half)
        rl = rng.uniform(10, 25, half)
        h = rng.uniform(0.6, 2.5, half)
        z1, z2, z12 = stub_filter_synthesis(fbw, rl, h)
        good = np.isfinite(z1) & np.isfinite(z2) & np.isfinite(z12) & (z1 > 0) & (z2 > 0) & (z12 > 0)
        w = [ms.width_for_z0(np.where(good, z, 50.0)) for z in (z1, z2, z12)]
        us = np.stack([(np.log(wi) - np.log(0.1)) / span for wi in w]
                      + [np.full(half, 0.5), np.full(half, 0.5)], 1)   # 90 deg -> u = 0.5
        us += rng.normal(0, 1, us.shape) * rng.uniform(0.0, 0.06, (half, 1))
        keep = good & np.all((us >= 0) & (us <= 1), 1)
        u[:half][keep] = us[keep]
        out.append(_filter_extract(top, u, f0, rng))
    return {k: np.concatenate([o[k] for o in out]) for k in out[0]}


def filter_rows(d):
    return d["cond"], d["u"].astype(np.float32)
