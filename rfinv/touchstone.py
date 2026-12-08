"""Minimal Touchstone (.s1p / .s2p) reader and writer, so the dashboard does not need scikit-rf.

Reader: Touchstone 1.x and the data section of 2.0 files; MA / DB / RI; Hz-GHz; any reference impedance
(re-normalised to 50 ohm); frequencies are sorted and duplicates removed. Noise data after the S-parameter
block (2-port files) is ignored.
"""
import io
import numpy as np

_UNIT = {"HZ": 1.0, "KHZ": 1e3, "MHZ": 1e6, "GHZ": 1e9}


class TouchstoneError(ValueError):
    pass


def _renorm(S, z0, z_new=50.0):
    """Re-normalise S-parameters (F, n, n) from real reference z0 to z_new."""
    if z0 == z_new:
        return S
    n = S.shape[1]
    eye = np.eye(n)[None]
    Z = z0 * np.linalg.inv(eye - S) @ (eye + S)          # Z = z0 (I - S)^-1 (I + S)
    return (Z - z_new * eye) @ np.linalg.inv(Z + z_new * eye)


def read(text, nports):
    """Return (f_hz, S) with S shaped (F, nports, nports), referenced to 50 ohm."""
    unit, fmt, z0, ptype = 1e9, "MA", 50.0, "S"
    vals, n = [], 1 + 2 * nports * nports
    for line in io.StringIO(text):
        line = line.split("!")[0].strip()
        if not line or line.startswith("["):          # Touchstone 2.0 keywords
            continue
        if line.startswith("#"):
            tok = line[1:].upper().split()
            for i, t in enumerate(tok):
                if t in _UNIT:
                    unit = _UNIT[t]
                elif t in ("MA", "DB", "RI"):
                    fmt = t
                elif t in ("S", "Y", "Z", "G", "H"):
                    ptype = t
                elif t == "R" and i + 1 < len(tok):
                    z0 = float(tok[i + 1])
            continue
        try:
            vals.extend(float(x) for x in line.split())
        except ValueError:
            raise TouchstoneError(f"could not parse line: {line[:60]}")
    if ptype != "S":
        raise TouchstoneError(f"only S-parameter files are supported (file has {ptype}-parameters)")
    if len(vals) < n:
        raise TouchstoneError("no data found")
    a = np.array(vals[: len(vals) // n * n]).reshape(-1, n)
    if nports == 2:   # a 2-port file may continue with 5-column noise data: stop where frequency decreases
        dec = np.where(np.diff(a[:, 0]) <= 0)[0]
        if len(dec):
            a = a[: dec[0] + 1]
    f = a[:, 0] * unit
    p1, p2 = a[:, 1::2], a[:, 2::2]
    if fmt == "RI":
        s = p1 + 1j * p2
    elif fmt == "MA":
        s = p1 * np.exp(1j * np.deg2rad(p2))
    else:
        s = 10 ** (p1 / 20) * np.exp(1j * np.deg2rad(p2))
    S = s.reshape(-1, nports, nports)
    if nports == 2:   # Touchstone 2-port order is S11 S21 S12 S22
        S = S.transpose(0, 2, 1)
    order = np.argsort(f)
    f, S = f[order], S[order]
    keep = np.concatenate([[True], np.diff(f) > 0])
    return f[keep], _renorm(S[keep], z0)


def write_s2p(f_hz, s11, s21, s12, s22, comment=""):
    out = io.StringIO()
    for c in comment.splitlines():
        out.write(f"! {c}\n")
    out.write("# GHZ S RI R 50\n")
    for i, f in enumerate(f_hz):
        row = [f / 1e9]
        for s in (s11[i], s21[i], s12[i], s22[i]):
            row += [s.real, s.imag]
        out.write(" ".join(f"{v:.9g}" for v in row) + "\n")
    return out.getvalue()
