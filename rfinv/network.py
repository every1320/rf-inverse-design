"""Two-port ABCD algebra, vectorised over arbitrary broadcast shapes."""
import numpy as np

Z0_REF = 50.0


def series(z):
    one = np.ones_like(z)
    return (one, z, 0 * z, one)


def shunt(y):
    one = np.ones_like(y)
    return (one, 0 * y, y, one)


def tline(z0, gamma_l):
    ch, sh = np.cosh(gamma_l), np.sinh(gamma_l)
    return (ch, z0 * sh, sh / z0, ch)


def cascade(*ms):
    a, b, c, d = ms[0]
    for (a2, b2, c2, d2) in ms[1:]:
        a, b, c, d = a * a2 + b * c2, a * b2 + b * d2, c * a2 + d * c2, c * b2 + d * d2
    return a, b, c, d


def s_params(m, z0=Z0_REF):
    a, b, c, d = m
    den = a + b / z0 + c * z0 + d
    s11 = (a + b / z0 - c * z0 - d) / den
    s21 = 2 / den
    s12 = 2 * (a * d - b * c) / den
    s22 = (-a + b / z0 - c * z0 + d) / den
    return s11, s12, s21, s22


def zin(m, zl):
    a, b, c, d = m
    return (a * zl + b) / (c * zl + d)


def zout(m, zs=Z0_REF):
    """Impedance seen looking back into port 2 when port 1 is terminated by zs."""
    a, b, c, d = m
    return (d * zs + b) / (c * zs + a)


def gamma(z, z0=Z0_REF):
    return (z - z0) / (z + z0)


def db(x, floor=-200.0):
    return np.maximum(20 * np.log10(np.abs(x) + 1e-15), floor)
