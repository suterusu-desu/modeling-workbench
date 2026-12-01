"""Fit an existing artist groom to the scalp and a cylindrical Tripo envelope lattice."""

import json
import tempfile
from pathlib import Path

import numpy as np
from scipy import ndimage

from ..strand_binding import rooted, transport, triangle_feet
from ..strand_clearance import Probe, adjust, check
from .geometry import digest


def envelope(points, center, sectors=32, levels=13):
    """One axial range per azimuth, plus the outer radius at each axial station."""
    q = points - center
    theta = np.arctan2(q[:, 1], q[:, 0]) % (2 * np.pi)
    radius = np.linalg.norm(q[:, :2], axis=1)
    result = []
    for a in 2 * np.pi * np.arange(sectors) / sectors:
        near = np.abs(np.angle(np.exp(1j * (theta - a)))) < 2 * np.pi / sectors
        z = q[near, 2]
        r = radius[near]
        if len(z) < levels:
            raise ValueError("Groom does not span the cage azimuth")
        lo, hi = np.quantile(z, [0.008, 0.998])
        heights = np.linspace(lo, hi, levels)
        shell = []
        for h in heights:
            samples = r[np.abs(z - h) < (hi - lo) / (levels - 1)]
            shell.append(
                np.quantile(samples, 0.95) if len(samples) else r[np.argmin(abs(z - h))]
            )
        result.append([lo, hi, *shell])
    return ndimage.gaussian_filter1d(np.array(result), 1.05, axis=0, mode="wrap")


def deform(points, center, before, after):
    """Trilinear azimuth/height interpolation; the root row stays fixed."""
    p = points - center
    r = np.linalg.norm(p[:, :, :2], axis=2)
    a = np.arctan2(p[:, :, 1], p[:, :, 0]) % (2 * np.pi) * (len(before) / (2 * np.pi))
    i = np.floor(a).astype(int) % len(before)
    frac = a - np.floor(a)

    def blend(field):
        return (1 - frac) * field[i] + frac * field[(i + 1) % len(field)]

    lo, hi = blend(before[:, 0]), blend(before[:, 1])
    h = ((p[:, :, 2] - lo) / np.maximum(0.001, hi - lo)).clip(0, 1)
    dz = (
        blend(after[:, 0] - before[:, 0]) * (1 - h)
        + blend(after[:, 1] - before[:, 1]) * h
    )
    dr = ndimage.map_coordinates(
        after[:, 2:] - before[:, 2:],
        [a, h * (before.shape[1] - 3)],
        order=1,
        mode="grid-wrap",
    )
    delta = np.concatenate(
        [
            p[:, :, :2] / np.maximum(r[:, :, None], 0.001) * dr[:, :, None],
            dz[:, :, None],
        ],
        axis=2,
    )
    arc = np.c_[
        np.zeros(len(p)),
        np.cumsum(np.linalg.norm(np.diff(points, axis=1), axis=-1), axis=1),
    ]
    w = np.clip(arc / 0.022, 0, 1)
    return (points + delta * (w * w * (3 - 2 * w))[:, :, None]).astype("f4")


def build(root):
    root = Path(root)
    cfg = json.loads((root / "case.json").read_text())
    artist = Path(cfg["artist_style"])
    floor = Path(cfg["artist_floor"])
    with np.load(floor / "rest.npz") as g:
        rest, tri = g["xyz"], g["triangles"]
    with np.load(root / "cage/carved/geometry.npz") as g:
        target, shell = g["xyz"], g["hair_xyz"]
        if target.shape != rest.shape:
            raise ValueError("Artist binding needs homologous DNA scalp vertices")
    probe = Probe(Path(tempfile.gettempdir()) / "workbench-strand-probe")
    with np.load(artist / "groups.npz") as f:
        groups = {}
        result = {}
        for name in ("HairMain", "BabyHairFront", "BabyHairBack"):
            line = f[name]
            host = probe.query(rest, tri, line[:, :1])[:, 0]
            foot, bc = triangle_feet(line[:, 0], rest[tri[host]])
            bind = np.c_[bc[:, 1:], np.zeros(len(bc))]
            groups[name] = (
                transport(line, host, bind, rest, target, tri),
                host,
                bind,
                f[name + "_radius"],
            )
            result[name] = {
                "curves": len(line),
                "source_root_fit_p95_mm": float(
                    np.quantile(np.linalg.norm(foot - line[:, 0], axis=1), 0.95) * 1000
                ),
            }
    centroid = np.median(groups["HairMain"][0][:, 0], axis=0)
    source = groups["HairMain"][0][::3].reshape(-1, 3)
    before, after = envelope(source, centroid), envelope(shell[::4], centroid)
    output = {}
    for name, (line, host, bind, radius) in groups.items():
        fitted = np.concatenate(
            [
                deform(chunk, centroid, before, after)
                for chunk in np.array_split(line, max(1, len(line) // 5000))
            ]
        )
        foot = rooted(target, tri, host, bind)
        result[name]["maximum_root_error_mm"] = float(
            np.linalg.norm(fitted[:, 0] - foot, axis=1).max() * 1000
        )
        result[name]["tip_travel_p50_mm"] = float(
            np.median(np.linalg.norm(fitted[:, -1] - line[:, -1], axis=1)) * 1000
        )
        output.update(
            {
                name: fitted,
                name + "_radius": radius,
                name + "_host": host,
                name + "_bind": bind,
            }
        )
    dst = root / "artist"
    dst.mkdir(exist_ok=True)
    np.savez_compressed(dst / "artist.npz", **output)
    np.savez(dst / "lattice.npz", center=centroid, source=before, target=after)
    (dst / "fit.json").write_text(
        json.dumps(
            {
                "source": str(artist),
                "source_sha256": digest(artist / "groups.npz"),
                "source_style": json.loads((artist / "style.json").read_text())[
                    "native_baked"
                ],
                "groups": result,
                "method": "32 sector, 13 level shell lattice; rooted native artist curves",
            },
            indent=2,
        )
    )
    audit(root, seat=True)


def audit(root, *, seat=False):
    root = Path(root)
    cfg = json.loads((root / "case.json").read_text())
    probe = Probe(Path(tempfile.gettempdir()) / "workbench-strand-probe")
    with (
        np.load(Path(cfg["artist_floor"]) / "rest.npz") as old,
        np.load(root / "cage/carved/geometry.npz") as new,
    ):
        host_tri = old["triangles"]
        target_tri = new["triangles"]
        head = new["xyz"]
    report = {}
    qualified = {}
    with np.load(root / "artist/artist.npz") as f:
        for key in ("HairMain", "BabyHairFront", "BabyHairBack"):
            line, radius, host = (
                f[key + suffix] for suffix in ("", "_radius", "_host")
            )
            # Host indices follow the old tessellation for binding. Test shaft
            # intersections against the actual target face triangulation.
            actual = probe.query(head, target_tri, line[:, :1])[:, 0]
            bad, initial = check(probe, line, radius, actual, head, target_tri)
            initial["changed_host_diagonal"] = int(
                np.any(host_tri[host] != target_tri[host], axis=1).sum()
            )
            report[key] = {"before": initial}
            if seat:
                rest = line.copy()
                for _ in range(4):
                    if not bad.any():
                        break
                    count = int(bad.sum())
                    candidate = adjust(
                        probe, line, radius, actual, head, target_tri, bad, 0.00013
                    )
                    next_bad, _ = check(
                        probe, candidate, radius, actual, head, target_tri
                    )
                    if next_bad.sum() >= count:
                        break
                    line, bad = candidate, next_bad
                keep = ~bad.any(1)
                if keep.mean() < 0.95:
                    raise ValueError(
                        f"Seating would discard over five percent of {key}: {keep.mean():.3f}"
                    )
                _, final = check(
                    probe, line[keep], radius[keep], actual[keep], head, target_tri
                )
                report[key].update(
                    after=final,
                    culled=int((~keep).sum()),
                    retained=int(keep.sum()),
                    shaft_adjustment_p95_mm=float(
                        np.quantile(np.linalg.norm(rest - line, axis=2).max(1), 0.95)
                        * 1000
                    ),
                )
                qualified.update(
                    {
                        key: line[keep],
                        key + "_radius": radius[keep],
                        key + "_host": host[keep],
                        key + "_bind": f[key + "_bind"][keep],
                    }
                )
    if seat:
        np.savez_compressed(root / "artist/seated.npz", **qualified)
    (root / "artist/clearance.json").write_text(json.dumps(report, indent=2))
