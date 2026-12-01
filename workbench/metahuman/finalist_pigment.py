"""Trace and repair a local albedo discontinuity in the registered frontal view."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from ..hair_author.projection import Mesh
from ..likeness_audit.surface import bindings
from ..tripo_workflow import packs


def surface_correction(seen, donor, mask, pitch):
    """Heal pigment across both sides of a visible UV seam before returning to the atlas."""
    low = cv2.GaussianBlur(seen[..., :3].astype("f4"), (0, 0), 2.4 / pitch)
    donor = cv2.GaussianBlur(donor, (0, 0), 7 / pitch)
    support = (mask == 0).astype("f4")

    def interpolate(arr):
        return cv2.GaussianBlur(arr, (0, 0), 17 / pitch)

    offset = (
        interpolate((low - donor) * support[..., None])
        / np.maximum(0.001, interpolate(support))[..., None]
    )
    feather = np.clip(cv2.distanceTransform(mask, cv2.DIST_L2, 5) * pitch / 6.0, 0, 1)
    detail = seen[..., :3].astype("f4") - low
    # Sample adjacent pore frequencies. Retaining the discontinuity's own high-pass
    # residual would leave a pencil-thin line exactly at the original seam.
    detail = cv2.warpAffine(
        detail,
        np.float32([[1, 0, 34 / pitch], [0, 1, -19 / pitch]]),
        (detail.shape[1], detail.shape[0]),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    correction = (donor + offset + detail - seen[..., :3]) * (
        feather**2 * (3 - 2 * feather)
    )[..., None]
    return correction


def repair(root, polygon):
    root = Path(root)
    cfg = packs.read(root / "case.json")
    floor = Path(cfg["floor"])
    src = Path(cfg["bakeoff"])
    dst = root / "facial-hair"
    cam = packs.read(src / "cage/carved/cameras.json")["front"]
    with np.load(floor / "lookdev/surface.npz") as s:
        mesh = Mesh(s["xyz"], s["triangles"])
        uv = s["uv"]
    poly = np.asarray(polygon)
    lo = poly.min(0) - 28
    hi = poly.max(0) + 29
    pitch = 0.24
    rows, cols = np.mgrid[lo[1] : hi[1] : pitch, lo[0] : hi[0] : pitch]
    xy = np.c_[cols.ravel(), rows.ravel()]
    host, b = bindings(mesh, cam, xy)
    if (host < 0).any():
        raise ValueError("Repair region leaves visible skin")
    st = np.einsum("ij,ijk->ik", b, uv[host])
    st[:, 1] = 1 - st[:, 1]
    base = np.asarray(Image.open(floor / "lookdev/skin-albedo.png"))
    tex = (st * np.array(base.shape[1::-1]) - 0.5).astype("f4").reshape(*rows.shape, 2)
    seen = cv2.remap(base, tex, None, cv2.INTER_LINEAR)
    Image.fromarray(seen).resize(tuple((hi - lo).tolist())).save(
        dst / "forehead-source.png"
    )
    mask = np.zeros(rows.shape, np.uint8)
    cv2.fillPoly(mask, [np.rint((poly - lo) / pitch).astype("i4")], 255)
    # Both sides of an atlas island edge are adjacent in the photographed surface.
    # Reconstruct its low-frequency pigment here, before scattering back to the islands.
    fallback = np.asarray(
        Image.open(floor / "lookdev/fallback-albedo.png").convert("RGB")
    )
    native_tex = (
        (st * np.array(fallback.shape[1::-1]) - 0.5).astype("f4").reshape(tex.shape)
    )
    donor = cv2.remap(fallback, native_tex, None, cv2.INTER_LINEAR).astype("f4")
    correction = surface_correction(seen, donor, mask, pitch)
    sel = mask.ravel() > 127
    yy, xx = tex.reshape(-1, 2)[sel].round().astype(int).T[::-1]
    xmin, xmax = xx.min() - 35, xx.max() + 36
    ymin, ymax = yy.min() - 35, yy.max() + 36
    old = base[ymin:ymax, xmin:xmax, :3].copy()
    flat_id = (yy - ymin) * old.shape[1] + xx - xmin
    uvshape = old.shape[:2]

    def splat(values=None):
        buf = np.bincount(
            flat_id, weights=values, minlength=old.shape[0] * old.shape[1]
        ).reshape(uvshape)
        return cv2.GaussianBlur(buf.astype("f4"), (0, 0), 0.9)

    weights = splat()
    delta = np.stack(
        [splat(ch.ravel()[sel]) for ch in correction.transpose(2, 0, 1)], axis=2
    )
    delta /= np.maximum(weights[..., None], 0.12)
    changed = np.rint(old + delta).clip(0, 255).astype("u1")
    final = base.copy()
    final[ymin:ymax, xmin:xmax, :3] = changed
    name = "forehead-albedo.png"
    Image.fromarray(final).save(dst / name)
    projected = cv2.remap(final, tex, None, cv2.INTER_LINEAR)
    Image.fromarray(projected).resize(tuple((hi - lo).tolist())).save(
        dst / "forehead-corrected.png"
    )
    packs.write(
        dst / "forehead-repair.json",
        {
            "images": {"skin-albedo.png": name},
            "source": packs.sha(floor / "lookdev/skin-albedo.png"),
            "screen_polygon": poly.tolist(),
            "changed_texels": int(np.any(changed != old, axis=2).sum()),
            "method": "Visible-surface reconstruction before UV scatter, with locally matched fallback tone and adjacent original pore frequencies.",
        },
    )


def shadow(root):
    from scipy.spatial import cKDTree

    root = Path(root)
    floor = Path(packs.read(root / "case.json")["floor"])
    with np.load(root / "facial-hair/attachment.npz") as f:
        roots = np.concatenate(
            [f[k][:, 0] for k in ("Moustache", "Goatee", "JawStubble")]
        )
    with np.load(floor / "lookdev/surface.npz") as s:
        v = s["xyz"]
    d = cKDTree(roots).query(v, k=24)[0]
    weight = np.exp(-((d / 0.0025) ** 2)).mean(1).astype("f4")
    np.save(root / "facial-hair/root-shadow.npy", weight)
