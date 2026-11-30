"""Fair only out-of-family turns at physical arc length; keep the scalp root and distal landmarks."""

from pathlib import Path
import numpy as np

from ..strand_binding import unit
from ..likeness_audit.audit import save


def angle(path):
    d = unit(np.diff(path, axis=1))
    return np.degrees(np.arccos(np.clip((d[:, 1:] * d[:, :-1]).sum(2), -1, 1))).max(1)


def arc_sample(p):
    lengths = np.linalg.norm(np.diff(p, axis=1), axis=2)
    s = np.pad(np.cumsum(lengths, axis=1), ((0, 0), (1, 0)))
    target = np.linspace(0, 1, p.shape[1])[None, :] * s[:, -1:]
    idx = (s[:, None, :] < target[:, :, None]).sum(2).clip(1, p.shape[1] - 1)
    row = np.arange(len(p))[:, None]
    a = (target - s[row, idx - 1]) / np.maximum(1e-9, s[row, idx] - s[row, idx - 1])
    result = p[row, idx - 1] * (1 - a[:, :, None]) + p[row, idx] * a[:, :, None]
    result[:, 0] = p[:, 0]
    result[:, -1] = p[:, -1]
    return result


def fair(points, limit=48.0):
    """Minimum bending energy with fixed endpoints, using the weakest successful spring."""
    n = points.shape[1]
    identity = np.eye(n)
    D = np.diff(identity, 2, axis=0)
    L = D.T @ D
    source = arc_sample(points)
    result = source.copy()
    before = angle(source)
    for spring in (0.22, 0.85, 3.0, 12.0, 52.0, 192.0, 900.0):
        rows = np.flatnonzero(angle(result) > limit)
        if not len(rows):
            break
        q = source[rows]
        fit = q.copy()
        mat = identity + spring * L
        rhs = q[:, 1:-1] - (
            mat[1:-1, 0][None, :, None] * q[:, :1]
            + mat[1:-1, -1][None, :, None] * q[:, -1:]
        )
        fit[:, 1:-1] = np.einsum(
            "ij,njk->nik", np.linalg.inv(mat[1:-1, 1:-1]), rhs, optimize=True
        )
        candidate = arc_sample(fit)
        result[rows] = candidate
    return result.astype("f4"), before


def prepare(folder):
    from ..strand_binding import frame

    folder = Path(folder)
    with np.load(folder / "follicles.npz") as archive:
        f = dict(archive)
    with np.load(folder / "fiber-metadata.npz") as archive:
        meta = dict(archive)
    with np.load(folder / "geometry.npz") as g:
        normals = frame(g["xyz"][g["triangles"][meta["Guides_host"]]])[:, 2]
    p, before = fair(f["guides"])
    lengths = np.linalg.norm(np.diff(p, axis=1), axis=2)
    # Re-emerge obliquely as a coarse shaft. A cubic falloff distributes the
    # root tangent constraint over millimetres, instead of kinking station one.
    dz = np.einsum("ij,ij->i", p[:, 1] - p[:, 0], normals)
    ramp = np.linspace(0, 1, p.shape[1])[None, :]
    shift = np.maximum(0, 0.17 * lengths[:, 0] - dz)
    profile = ramp * np.exp(-ramp / 0.13)
    profile /= profile[:, 1:2]
    p += shift[:, None, None] * normals[:, None, :] * profile[:, :, None]
    f["guides"] = p
    meta["Guides"] = p
    np.savez(folder / "follicles.npz", **f)
    np.savez(folder / "fiber-metadata.npz", **meta)
    save(
        folder / "guide-fairing.json",
        dict(
            original_p95_deg=float(np.quantile(before, 0.95)),
            faired_p95_deg=float(np.quantile(angle(p), 0.95)),
            max_deg=float(angle(p).max()),
        ),
    )
