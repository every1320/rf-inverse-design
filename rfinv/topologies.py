"""Circuit topologies that the AI designs.

Every topology maps a design vector u in the unit box [0, 1]^d (what the AI predicts and what the
optimisers search) to physical values (nH, pF, mm) at a given centre frequency f0, and returns the
two-port ABCD matrix at any set of frequencies.

Port 1 is always the 50-ohm source side. For matching networks, port 2 connects to the load.
"""
from dataclasses import dataclass, field
import numpy as np

from . import microstrip as ms
from .network import series, shunt, tline, cascade

Q_L = 50.0    # inductor Q (0402 multilayer / wire-wound class, assumed constant over frequency)
Q_C = 150.0   # capacitor Q (C0G class)
L_RANGE = (0.2, 40.0)    # nH
C_RANGE = (0.1, 40.0)    # pF
W_RANGE = (0.10, 2.50)   # mm (0.10 mm = ~4 mil minimum trace on a 0.254 mm laminate)


def _log_map(u, lo, hi):
    return np.exp(np.log(lo) + np.asarray(u) * (np.log(hi) - np.log(lo)))


def _log_unmap(x, lo, hi):
    return (np.log(x) - np.log(lo)) / (np.log(hi) - np.log(lo))


def z_ind(l_nh, w, q=None):
    x = w * l_nh * 1e-9
    return x / (q or Q_L) + 1j * x


def z_cap(c_pf, w, q=None):
    b = w * c_pf * 1e-12
    return 1 / (b * (q or Q_C)) - 1j / b


# Lossless variant of every topology (used for the filter-AI conditioning curves only):
LOSSLESS = dict(ms.SUBSTRATE, tand=0.0, sigma=1e30, QL=1e12, QC=1e12)


@dataclass
class Topology:
    name: str
    kind: str              # "match" | "filter"
    tech: str              # "LC" | "MS"
    label: str
    f0_range: tuple        # Hz
    u_names: list
    phys_names: list
    phys_units: list
    d: int = field(init=False)

    def __post_init__(self):
        self.d = len(self.u_names)

    # --- overridden per topology ---
    def to_phys(self, u, f0, sub=ms.SUBSTRATE):
        raise NotImplementedError

    def from_phys(self, p, f0, sub=ms.SUBSTRATE):
        raise NotImplementedError

    def abcd_phys(self, p, f, sub=ms.SUBSTRATE):
        raise NotImplementedError

    # --- shared helpers ---
    def abcd(self, u, f0, f, sub=ms.SUBSTRATE):
        """u: (B, d); f0: (B,); f: (B, F) absolute Hz."""
        p = self.to_phys(np.atleast_2d(u), np.atleast_1d(f0), sub)
        return self.abcd_phys(p, f, sub)

    def bom(self, u, f0, sub=ms.SUBSTRATE):
        p = self.to_phys(np.atleast_2d(u), np.atleast_1d(f0), sub)[0]
        return [(n, float(v), un) for n, v, un in zip(self.phys_names, p, self.phys_units)]


# ----------------------------------------------------------------------------- matching, lumped
class MatchLCLowpassPi(Topology):
    """source - shunt C1 - series L - shunt C2 - load"""

    def to_phys(self, u, f0, sub=ms.SUBSTRATE):
        u = np.clip(u, 0, 1)
        return np.stack([_log_map(u[:, 0], *C_RANGE), _log_map(u[:, 1], *L_RANGE), _log_map(u[:, 2], *C_RANGE)], 1)

    def from_phys(self, p, f0, sub=ms.SUBSTRATE):
        return np.stack([_log_unmap(p[:, 0], *C_RANGE), _log_unmap(p[:, 1], *L_RANGE), _log_unmap(p[:, 2], *C_RANGE)], 1)

    def abcd_phys(self, p, f, sub=ms.SUBSTRATE):
        w = 2 * np.pi * f
        ql, qc = sub.get("QL"), sub.get("QC")
        c1, l, c2 = (p[:, i : i + 1] for i in range(3))
        return cascade(shunt(1 / z_cap(c1, w, qc)), series(z_ind(l, w, ql)), shunt(1 / z_cap(c2, w, qc)))


class MatchLCHighpassPi(Topology):
    """source - shunt L1 - series C - shunt L2 - load"""

    def to_phys(self, u, f0, sub=ms.SUBSTRATE):
        u = np.clip(u, 0, 1)
        return np.stack([_log_map(u[:, 0], *L_RANGE), _log_map(u[:, 1], *C_RANGE), _log_map(u[:, 2], *L_RANGE)], 1)

    def from_phys(self, p, f0, sub=ms.SUBSTRATE):
        return np.stack([_log_unmap(p[:, 0], *L_RANGE), _log_unmap(p[:, 1], *C_RANGE), _log_unmap(p[:, 2], *L_RANGE)], 1)

    def abcd_phys(self, p, f, sub=ms.SUBSTRATE):
        w = 2 * np.pi * f
        ql, qc = sub.get("QL"), sub.get("QC")
        l1, c, l2 = (p[:, i : i + 1] for i in range(3))
        return cascade(shunt(1 / z_ind(l1, w, ql)), series(z_cap(c, w, qc)), shunt(1 / z_ind(l2, w, ql)))


# ----------------------------------------------------------------------------- matching, microstrip
THETA_STUB = (5.0, 180.0)


class MatchMSStub(Topology):
    """source - shunt open stub (Ws, Ls) - series line (Wl, Ll) - load.
    u = [Ws, theta_s, Wl, theta_l]; widths log-scaled, electrical lengths at f0 linear."""

    def to_phys(self, u, f0, sub=ms.SUBSTRATE):
        u = np.clip(u, 0, 1)
        ws = _log_map(u[:, 0], *W_RANGE)
        wl = _log_map(u[:, 2], *W_RANGE)
        ts = THETA_STUB[0] + u[:, 1] * (THETA_STUB[1] - THETA_STUB[0])
        tl = THETA_STUB[0] + u[:, 3] * (THETA_STUB[1] - THETA_STUB[0])
        return np.stack([ws, ms.length_mm(ws, ts, f0, sub), wl, ms.length_mm(wl, tl, f0, sub)], 1)

    def from_phys(self, p, f0, sub=ms.SUBSTRATE):
        def th(w, l):
            return l / ms.length_mm(w, 1.0, f0, sub)
        ts, tl = th(p[:, 0], p[:, 1]), th(p[:, 2], p[:, 3])
        span = THETA_STUB[1] - THETA_STUB[0]
        return np.stack([_log_unmap(p[:, 0], *W_RANGE), (ts - THETA_STUB[0]) / span,
                         _log_unmap(p[:, 2], *W_RANGE), (tl - THETA_STUB[0]) / span], 1)

    def abcd_phys(self, p, f, sub=ms.SUBSTRATE):
        ws, ls, wl, ll = (p[:, i : i + 1] for i in range(4))
        z_s, g_s = ms.line(ws, f, sub)
        z_l, g_l = ms.line(wl, f, sub)
        l_eff = (ls + ms.open_end_mm(ws, f, sub)) * 1e-3
        y_stub = np.tanh(g_s * l_eff) / z_s
        return cascade(shunt(y_stub), tline(z_l, g_l * ll * 1e-3))


# ----------------------------------------------------------------------------- filters
class FilterLCBandpass3(Topology):
    """3rd-order lumped band-pass ladder: series L1C1 - shunt (L2 || C2) - series L1C1 (symmetric)."""

    def to_phys(self, u, f0, sub=ms.SUBSTRATE):
        u = np.clip(u, 0, 1)
        return np.stack([_log_map(u[:, 0], *L_RANGE), _log_map(u[:, 1], *C_RANGE),
                         _log_map(u[:, 2], *L_RANGE), _log_map(u[:, 3], *C_RANGE)], 1)

    def from_phys(self, p, f0, sub=ms.SUBSTRATE):
        return np.stack([_log_unmap(p[:, 0], *L_RANGE), _log_unmap(p[:, 1], *C_RANGE),
                         _log_unmap(p[:, 2], *L_RANGE), _log_unmap(p[:, 3], *C_RANGE)], 1)

    def abcd_phys(self, p, f, sub=ms.SUBSTRATE):
        w = 2 * np.pi * f
        ql, qc = sub.get("QL"), sub.get("QC")
        l1, c1, l2, c2 = (p[:, i : i + 1] for i in range(4))
        zs = z_ind(l1, w, ql) + z_cap(c1, w, qc)
        yp = 1 / z_ind(l2, w, ql) + 1 / z_cap(c2, w, qc)
        return cascade(series(zs), shunt(yp), series(zs))


THETA_FILT = (60.0, 120.0)


class FilterMSStub3(Topology):
    """3rd-order short-circuited-stub band-pass filter (symmetric):
    shunt short stub (Ws1) - line (Wc) - shunt short stub (Ws2) - line (Wc) - shunt short stub (Ws1).
    u = [Ws1, Ws2, Wc, theta_stub, theta_line]; every stub is theta_stub long at f0, both lines theta_line."""

    def to_phys(self, u, f0, sub=ms.SUBSTRATE):
        u = np.clip(u, 0, 1)
        ws1, ws2, wc = (_log_map(u[:, i], *W_RANGE) for i in range(3))
        ts = THETA_FILT[0] + u[:, 3] * (THETA_FILT[1] - THETA_FILT[0])
        tc = THETA_FILT[0] + u[:, 4] * (THETA_FILT[1] - THETA_FILT[0])
        return np.stack([ws1, ws2, wc, ms.length_mm(ws1, ts, f0, sub), ms.length_mm(ws2, ts, f0, sub),
                         ms.length_mm(wc, tc, f0, sub)], 1)

    def from_phys(self, p, f0, sub=ms.SUBSTRATE):
        span = THETA_FILT[1] - THETA_FILT[0]
        ts = p[:, 4] / ms.length_mm(p[:, 1], 1.0, f0, sub)
        tc = p[:, 5] / ms.length_mm(p[:, 2], 1.0, f0, sub)
        return np.stack([_log_unmap(p[:, 0], *W_RANGE), _log_unmap(p[:, 1], *W_RANGE), _log_unmap(p[:, 2], *W_RANGE),
                         (ts - THETA_FILT[0]) / span, (tc - THETA_FILT[0]) / span], 1)

    def abcd_phys(self, p, f, sub=ms.SUBSTRATE):
        ws1, ws2, wc, ls1, ls2, lc = (p[:, i : i + 1] for i in range(6))
        z1, g1 = ms.line(ws1, f, sub)
        z2, g2 = ms.line(ws2, f, sub)
        zc, gc = ms.line(wc, f, sub)
        y1 = 1 / (z1 * np.tanh(g1 * ls1 * 1e-3))
        y2 = 1 / (z2 * np.tanh(g2 * ls2 * 1e-3))
        tl = tline(zc, gc * lc * 1e-3)
        return cascade(shunt(y1), tl, shunt(y2), tl, shunt(y1))


TOPOLOGIES = {
    t.name: t
    for t in [
        MatchLCLowpassPi("match_lc_lp", "match", "LC", "Lumped low-pass Pi (C-L-C)", (1e9, 6e9),
                         ["C1", "L", "C2"], ["C1 (shunt, source side)", "L (series)", "C2 (shunt, load side)"], ["pF", "nH", "pF"]),
        MatchLCHighpassPi("match_lc_hp", "match", "LC", "Lumped high-pass Pi (L-C-L)", (1e9, 6e9),
                          ["L1", "C", "L2"], ["L1 (shunt, source side)", "C (series)", "L2 (shunt, load side)"], ["nH", "pF", "nH"]),
        MatchMSStub("match_ms_stub", "match", "MS", "Microstrip single open stub + line", (4e9, 40e9),
                    ["Ws", "theta_s", "Wl", "theta_l"], ["Stub width", "Stub length", "Line width", "Line length"], ["mm", "mm", "mm", "mm"]),
        FilterLCBandpass3("filter_lc_bp3", "filter", "LC", "Lumped 3rd-order band-pass ladder", (1e9, 6e9),
                          ["L1", "C1", "L2", "C2"], ["L1 (series res.)", "C1 (series res.)", "L2 (shunt res.)", "C2 (shunt res.)"], ["nH", "pF", "nH", "pF"]),
        FilterMSStub3("filter_ms_stub3", "filter", "MS", "Microstrip 3-stub band-pass (short-circuited stubs)", (4e9, 40e9),
                      ["Ws1", "Ws2", "Wc", "theta_s", "theta_c"],
                      ["Outer stub width", "Centre stub width", "Line width", "Outer stub length", "Centre stub length", "Line length"],
                      ["mm", "mm", "mm", "mm", "mm", "mm"]),
    ]
}
