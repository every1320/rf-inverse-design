"""Design targets, pass/fail masks, objective, and the feature vectors the AI is conditioned on.

Matching target : load impedance at f0 (+ frequency behaviour), centre f0, return-loss goal, bandwidth.
Filter target   : passband (centre f0, fractional bandwidth over which |S11| <= -RL) and skirt (distance of the
                  -20 dB |S21| point from f0, worst side, relative to the passband half-width, in band-pass-
                  transformed frequency). Default skirt = ideal 3rd-order Chebyshev + 15 % margin; it can be
                  relaxed by the user. Rejection is checked from the skirt point out to 1.3x it (within
                  0.57-1.74 f0). A reference filter's .s2p can be turned into the same spec with
                  filter_spec_from_sweep().

Objective J (same for AI ranking and every optimiser): mean squared mask violation in dB.
Success: largest mask violation <= TOL_DB.
"""
from dataclasses import dataclass
import numpy as np

from . import microstrip as ms
from .network import s_params, zin, gamma, db

TOL_DB = 0.2
Y_MAX = 1.2                              # stopband checked up to y = f/f0 - f0/f = 1.2 (f = 0.57 f0 ... 1.74 f0)
N_BAND = 21                              # matching in-band points


# ============================================================================ loads
@dataclass
class Load:
    """Load impedance. kind = 'series' (R + jX, X from an L or C) or 'parallel' (G + jB, B from a C or L),
    or 'data' (tabulated f, z from a Touchstone file)."""
    zl0: complex
    f0: float
    kind: str = "series"
    f_data: np.ndarray = None
    z_data: np.ndarray = None

    def z(self, f):
        f = np.asarray(f, float)
        if self.kind == "data":
            return np.interp(f, self.f_data, self.z_data.real) + 1j * np.interp(f, self.f_data, self.z_data.imag)
        r = f / self.f0
        if self.kind == "series":
            x0 = self.zl0.imag
            x = np.where(x0 >= 0, x0 * r, x0 / r)
            return self.zl0.real + 1j * x
        y0 = 1 / self.zl0
        b = np.where(y0.imag >= 0, y0.imag * r, y0.imag / r)
        return 1 / (y0.real + 1j * b)


def load_z_batch(zl0, f0, kind_parallel, f):
    """Vectorised Load.z for arrays: zl0 (B,), f0 (B,), kind_parallel (B,) bool, f (B, F)."""
    r = f / f0[:, None]
    x0 = zl0.imag[:, None]
    zs = zl0.real[:, None] + 1j * np.where(x0 >= 0, x0 * r, x0 / r)
    y0 = 1 / zl0[:, None]
    b = np.where(y0.imag >= 0, y0.imag * r, y0.imag / r)
    zp = 1 / (y0.real + 1j * b)
    return np.where(kind_parallel[:, None], zp, zs)


# ============================================================================ matching
@dataclass
class MatchTarget:
    load: Load
    f0: float
    rl_db: float = 10.0
    bw: float = 0.05            # fractional, centred on f0

    def band(self, n=N_BAND):
        return self.f0 * (1 + np.linspace(-self.bw / 2, self.bw / 2, n))

    def evaluate(self, top, U=None, P=None, sub=None):
        """Score designs given as unit-box vectors U or physical values P (optionally on a perturbed substrate)."""
        sub = sub or ms.SUBSTRATE
        if P is None:
            P = top.to_phys(np.atleast_2d(U), np.full(len(np.atleast_2d(U)), self.f0))
        f = np.broadcast_to(self.band(), (len(P), N_BAND))
        m = top.abcd_phys(P, f, sub)
        g = gamma(zin(m, self.load.z(f)))
        v = np.maximum(db(g) + self.rl_db, 0)
        return np.mean(v**2, 1), v.max(1), db(g).max(1)

    def cond(self):
        g = gamma(self.load.zl0)
        return match_cond(np.array([g]), np.array([self.load.kind == "parallel"]), np.array([self.f0]),
                          np.array([self.rl_db]), np.array([self.bw]))


def match_cond(g, kind_par, f0, rl, bw):
    return np.stack([g.real, g.imag, kind_par.astype(float) * 2 - 1, np.log10(f0 / 1e9) - 1.0,
                     (rl - 15) / 5, np.log10(np.clip(bw, 1e-3, 1.0)) + 1.5], 1).astype(np.float32)


# sweep used to measure matched bandwidth: dense near f0, +-50 % wide
BW_DELTA = np.concatenate([-np.geomspace(0.5, 1e-3, 100), [0.0], np.geomspace(1e-3, 0.5, 100)])


def symmetric_bw(g_db, delta, rl):
    """Largest centred fractional bandwidth with |Gamma| <= -rl (conservative: last passing sweep point).
    g_db: (B, F) on f0*(1+delta); delta increasing and containing 0."""
    bad = g_db > -rl
    i0 = int(np.argmin(np.abs(delta)))
    up = bad[:, i0:]
    dn = bad[:, : i0 + 1][:, ::-1]
    fu = np.where(up.any(1), up.argmax(1), up.shape[1])
    fd = np.where(dn.any(1), dn.argmax(1), dn.shape[1])
    du = delta[i0 + np.maximum(fu - 1, 0)]
    dd = -delta[i0 - np.maximum(fd - 1, 0)]
    return 2 * np.minimum(du, dd)


# ============================================================================ filters
def cheb3(w):
    """Chebyshev polynomial T3 (valid for all real w)."""
    return 4 * w**3 - 3 * w


def ripple_eps(rl_db):
    r = 10 ** (-rl_db / 10)
    return np.sqrt(r / (1 - r))


def x_to_f(x, f0, fbw3):
    """Band-pass transform inverse: f/f0 - f0/f = x * fbw3 (broadcasting)."""
    a = np.asarray(x) * np.asarray(fbw3)
    return np.asarray(f0) * (a + np.sqrt(a**2 + 4)) / 2


SKIRT_AIM = 1.08   # the AI is asked for a skirt 8 % tighter than required


@dataclass
class FilterTarget:
    """Band-pass spec.
    fbw_ripple : passband = f0 * (y in [-fbw, +fbw]) with y = f/f0 - f0/f, where |S11| <= -rl_db (lossless ideal)
    skirt      : |S21| <= -20 dB required for |y| >= skirt * fbw (default: Chebyshev N=3 value * 1.15)."""
    f0: float
    fbw_ripple: float = 0.2
    rl_db: float = 15.0
    skirt: float = None

    @property
    def eps(self):
        return ripple_eps(self.rl_db)

    @property
    def omega3(self):
        return np.cosh(np.arccosh(1 / self.eps) / 3)

    @property
    def omega20(self):
        """-20 dB point of the ideal Chebyshev N=3 response (ripple-normalised)."""
        return float(np.cosh(np.arccosh(np.sqrt(99) / self.eps) / 3))

    @property
    def skirt_req(self):
        return self.skirt if self.skirt else 1.15 * self.omega20

    @property
    def fbw3(self):
        return self.fbw_ripple * self.omega3

    def ideal(self, x):
        om = np.asarray(x) * self.omega3
        t2 = (self.eps * cheb3(om)) ** 2
        s21 = 10 * np.log10(1 / (1 + t2))
        s11 = 10 * np.log10(np.maximum(t2 / (1 + t2), 1e-12))
        return s21, s11

    def mask(self):
        """Mask points: (f [Hz], passband flags, stopband flags).
        Passband: 41 points over |y| <= fbw. Stopband: 15 points per side over skirt*fbw <= |y| <= 1.3*skirt*fbw,
        limited to |y| <= 1.2 (0.57 f0 ... 1.74 f0, below the 2 f0 region where distributed filters re-enter)."""
        yp = np.linspace(-1, 1, 41) * self.fbw_ripple
        e = self.skirt_req * self.fbw_ripple
        ys = np.linspace(e, 1.3 * e, 15)
        ys = ys[ys <= Y_MAX]
        y = np.concatenate([yp, -ys[::-1], ys])
        f = self.f0 * (y + np.sqrt(y**2 + 4)) / 2
        pb = np.zeros(len(y), bool); pb[: len(yp)] = True
        return f, pb, ~pb

    def evaluate(self, top, U=None, P=None, sub=None):
        sub = sub or ms.SUBSTRATE
        if P is None:
            P = top.to_phys(np.atleast_2d(U), np.full(len(np.atleast_2d(U)), self.f0))
        fm, pb, sb = self.mask()
        f = np.broadcast_to(fm, (len(P), len(fm)))
        m = top.abcd_phys(P, f, sub)
        s11, _, s21, _ = s_params(m)
        rl_req = max(self.rl_db - 3.0, 7.0)
        v_pb = np.maximum(db(s11[:, pb]) + rl_req, 0)
        v_sb = np.maximum(db(s21[:, sb]) + 20.0, 0)
        v = np.concatenate([v_pb, v_sb], 1)
        # tie-breaker: worst passband |S11| (lower is better)
        return np.mean(v**2, 1), v.max(1), db(s11[:, pb]).max(1)

    def cond(self):
        return filter_cond(np.array([self.f0]), np.array([self.rl_db]), np.array([self.fbw_ripple]),
                           np.array([self.skirt_req / SKIRT_AIM]))


def filter_cond(fc, rl, bw, skirt):
    return np.stack([np.log10(fc / 1e9) - 1.0, (rl - 15) / 5, np.log10(bw) + 0.7,
                     np.log10(skirt) - 0.3], 1).astype(np.float32)


def _crossing(y, start, thr, f, step):
    """From index `start`, walk in direction `step` (+1/-1) while y <= thr (step into y > thr ends the walk).
    Returns the interpolated crossing frequency and an ok flag (crossing found inside the sweep)."""
    B, F = y.shape
    thr = np.broadcast_to(np.asarray(thr, float).reshape(-1), (B,))
    idx = np.arange(F)[None, :]
    rows = np.arange(B)
    side = (idx > start[:, None]) if step > 0 else (idx < start[:, None])
    hit = side & (y > thr[:, None])
    if step > 0:
        j = np.where(hit, idx, F).min(1); ok = j < F; j = np.clip(j, 1, F - 1); i = j - 1
    else:
        j = np.where(hit, idx, -1).max(1); ok = j >= 0; j = np.clip(j, 0, F - 2); i = j + 1
    a, b = y[rows, i], y[rows, j]
    t = np.clip((thr - a) / np.where(b == a, 1e-9, b - a), 0, 1)
    fx = np.exp(np.log(f[rows, i]) + t * (np.log(f[rows, j]) - np.log(f[rows, i])))
    return fx, ok


def filter_spec_from_sweep(f, s11_db, s21_db, rl):
    """Spec of a band-pass response: (fc, bw at |S11| <= -rl, skirt ratio, ok). Arrays (B, F) on a dense sweep.
    The walk starts at the best-matched point inside the -3 dB passband."""
    rl = np.broadcast_to(np.asarray(rl, float).reshape(-1), (len(f),))
    fl3, fh3, _, ok3 = passband_edges(s21_db, f)
    inside = (f >= fl3[:, None]) & (f <= fh3[:, None])
    start = np.where(inside, s11_db, np.inf).argmin(1)
    good = ok3 & (s11_db[np.arange(len(f)), start] <= -rl)
    lo, ok1 = _crossing(s11_db, start, -rl, f, -1)
    hi, ok2 = _crossing(s11_db, start, -rl, f, +1)
    neg21 = -s21_db
    lo20, ok4 = _crossing(neg21, start, 20.0, f, -1)
    hi20, ok5 = _crossing(neg21, start, 20.0, f, +1)
    fc = np.sqrt(lo * hi)
    bw = (hi - lo) / fc                              # = half-width of the passband in y = f/fc - fc/f
    y_hi20 = hi20 / fc - fc / hi20
    y_lo20 = fc / lo20 - lo20 / fc
    ok = good & ok1 & ok2 & ok4 & ok5 & (bw > 0)
    return fc, bw, np.maximum(y_hi20, y_lo20) / np.where(bw > 0, bw, 1), ok


def passband_edges(s21_db, f):
    """-3 dB (relative to peak) edges of the passband containing the peak. Returns (fl, fh, peak_db, ok)."""
    pk = s21_db.argmax(1)
    peak = s21_db.max(1)
    above = s21_db >= (peak - 3.0)[:, None]
    B, F = s21_db.shape
    idx = np.arange(F)[None, :]
    # first index below threshold to the right / left of the peak
    right = np.where((idx > pk[:, None]) & ~above, idx, F).min(1)
    left = np.where((idx < pk[:, None]) & ~above, idx, -1).max(1)
    ok = (right < F) & (left >= 0)
    r1, l1 = np.clip(right, 1, F - 1), np.clip(left, 0, F - 2)
    th = peak - 3.0
    rows = np.arange(B)

    def interp(i_lo, i_hi):
        a, b = s21_db[rows, i_lo], s21_db[rows, i_hi]
        t = np.clip((th - a) / np.where(b - a == 0, 1e-9, b - a), 0, 1)
        return np.exp(np.log(f[rows, i_lo]) + t * (np.log(f[rows, i_hi]) - np.log(f[rows, i_lo])))

    fh = interp(r1 - 1, r1)
    fl = interp(l1 + 1, l1)
    return fl, fh, peak, ok


# ============================================================================ margin ("ask for more") targets
def stretched(target, level):
    """A harder version of the target (level 0 = unchanged). The AI is asked for it so that its designs land
    with margin inside the real mask; every candidate is still verified against the real target."""
    if level == 0:
        return target
    if isinstance(target, MatchTarget):
        return MatchTarget(target.load, target.f0, target.rl_db, min(target.bw * (1 + 0.3 * level), 0.8))
    return FilterTarget(target.f0, target.fbw_ripple * (1 + 0.1 * level), min(target.rl_db + 1.5 * level, 20.0),
                        target.skirt_req * 0.95**level)
