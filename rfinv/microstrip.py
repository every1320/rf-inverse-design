"""Microstrip line model (vectorised, numpy).

Quasi-static Z0 / eps_eff: Hammerstad & Jensen (1980), zero strip thickness.
Dispersion of eps_eff, Z0: Kirschning & Jansen (1982) (same equations as QUCS / scikit-rf).
Losses:                    dielectric loss (Pozar eq. 3.198) and conductor loss Rs/(Z0 W) (Pozar eq. 3.199)
                           with the Hammerstad current-distribution factor Ki; no surface roughness.
Open-end extension:        Hammerstad & Bekkadal.

Cross-checked against scikit-rf MLine in experiments/e01_validate.py.
"""
import numpy as np

C0 = 299_792_458.0
ETA0 = 376.730313668
MU0 = 4e-7 * np.pi

# Default substrate: RO4350B-like laminate, 10 mil (0.254 mm)
SUBSTRATE = dict(er=3.66, h_mm=0.254, tand=0.0037, sigma=5.8e7)


def _hj(u, er):
    a = 1 + np.log((u**4 + (u / 52) ** 2) / (u**4 + 0.432)) / 49 + np.log(1 + (u / 18.1) ** 3) / 18.7
    b = 0.564 * ((er - 0.9) / (er + 3)) ** 0.053
    ee0 = (er + 1) / 2 + (er - 1) / 2 * (1 + 10 / u) ** (-a * b)
    fu = 6 + (2 * np.pi - 6) * np.exp(-((30.666 / u) ** 0.7528))
    z01 = ETA0 / (2 * np.pi) * np.log(fu / u + np.sqrt(1 + (2 / u) ** 2))
    return ee0, z01 / np.sqrt(ee0)


def static(w_mm, sub=SUBSTRATE):
    """Quasi-static (eps_eff0, Z0) for width w_mm."""
    return _hj(np.asarray(w_mm, float) / sub["h_mm"], sub["er"])


def eps_eff(w_mm, f_hz, sub=SUBSTRATE):
    """Frequency-dependent eps_eff (Kirschning-Jansen)."""
    er, h = sub["er"], sub["h_mm"]
    u = np.asarray(w_mm, float) / h
    ee0, _ = _hj(u, er)
    fn = np.asarray(f_hz, float) * 1e-9 * h  # GHz*mm
    p1 = 0.27488 + (0.6315 + 0.525 / (1 + 0.0157 * fn) ** 20) * u - 0.065683 * np.exp(-8.7513 * u)
    p2 = 0.33622 * (1 - np.exp(-0.03442 * er))
    p3 = 0.0363 * np.exp(-4.6 * u) * (1 - np.exp(-((fn / 38.7) ** 4.97)))
    p4 = 1 + 2.751 * (1 - np.exp(-((er / 15.916) ** 8)))
    p = p1 * p2 * ((0.1844 + p3 * p4) * fn) ** 1.5763
    return er - (er - ee0) / (1 + p)


def z0_dispersive(w_mm, f_hz, sub=SUBSTRATE):
    """Kirschning-Jansen impedance dispersion."""
    er, h = sub["er"], sub["h_mm"]
    u = np.asarray(w_mm, float) / h
    fn = np.asarray(f_hz, float) * 1e-9 * h
    ee0, z0 = _hj(u, er)
    eef = eps_eff(w_mm, f_hz, sub)
    r1 = np.minimum(0.03891 * er**1.4, 20.0)
    r2 = np.minimum(0.2671 * u**7, 20.0)
    r3 = 4.766 * np.exp(-3.228 * u**0.641)
    r4 = 0.016 + (0.0514 * er) ** 4.524
    r5 = (fn / 28.843) ** 12
    r6 = np.minimum(22.20 * u**1.92, 20.0)
    r7 = 1.206 - 0.3144 * np.exp(-r1) * (1 - np.exp(-r2))
    r8 = 1 + 1.275 * (1 - np.exp(-0.004625 * r3 * er**1.674 * (fn / 18.365) ** 2.745))
    r9 = (5.086 * r4 * r5 / (0.3838 + 0.386 * r4) * np.exp(-r6) / (1 + 1.2992 * r5)
          * (er - 1) ** 6 / (1 + 10 * (er - 1) ** 6))
    r10 = 0.00044 * er**2.136 + 0.0184
    r11 = (fn / 19.47) ** 6 / (1 + 0.0962 * (fn / 19.47) ** 6)
    r12 = 1 / (1 + 0.00245 * u**2)
    r13 = 0.9408 * eef**r8 - 0.9603
    r14 = (0.9408 - r9) * ee0**r8 - 0.9603
    r15 = 0.707 * r10 * (fn / 12.3) ** 1.097
    r16 = 1 + 0.0503 * er**2 * r11 * (1 - np.exp(-((u / 15) ** 6)))
    r17 = r7 * (1 - 1.1241 * r12 / r16 * np.exp(-0.026 * fn**1.15656 - r15))
    return z0 * (r13 / r14) ** r17


def line(w_mm, f_hz, sub=SUBSTRATE):
    """Return (Z0 [ohm], gamma [1/m] complex) for a microstrip of width w_mm at f_hz."""
    er, tand, sigma = sub["er"], sub["tand"], sub["sigma"]
    w = np.asarray(w_mm, float)
    f = np.asarray(f_hz, float)
    z0 = z0_dispersive(w, f, sub)
    ee = eps_eff(w, f, sub)
    k0 = 2 * np.pi * f / C0
    beta = k0 * np.sqrt(ee)
    a_d = k0 * er * (ee - 1) * tand / (2 * np.sqrt(ee) * (er - 1))
    rs = np.sqrt(2 * np.pi * f * MU0 / (2 * sigma))
    ki = np.exp(-1.2 * (z0 / ETA0) ** 0.7)
    a_c = rs / (z0 * w * 1e-3) * ki
    return z0, a_d + a_c + 1j * beta


def open_end_mm(w_mm, f_hz, sub=SUBSTRATE):
    """Equivalent length extension of an open end (mm)."""
    u = np.asarray(w_mm, float) / sub["h_mm"]
    ee = eps_eff(w_mm, f_hz, sub)
    return 0.412 * sub["h_mm"] * (ee + 0.3) * (u + 0.264) / ((ee - 0.258) * (u + 0.8))


def length_mm(w_mm, theta_deg, f_hz, sub=SUBSTRATE):
    """Physical length (mm) that gives electrical length theta at f_hz."""
    ee = eps_eff(w_mm, f_hz, sub)
    lam_g = C0 / (np.asarray(f_hz, float) * np.sqrt(ee)) * 1e3
    return np.asarray(theta_deg, float) / 360.0 * lam_g


def width_for_z0(z0, sub=SUBSTRATE):
    """Invert Hammerstad-Jensen numerically (bisection on log width)."""
    lo, hi = np.full(np.shape(z0), np.log(0.005)), np.full(np.shape(z0), np.log(20.0))
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        _, z = static(np.exp(mid), sub)
        hi = np.where(z < z0, mid, hi)
        lo = np.where(z >= z0, mid, lo)
    return np.exp(0.5 * (lo + hi))
