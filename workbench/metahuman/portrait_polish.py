"""Local material and follicle masks for a photographed portrait on a locked head."""

from pathlib import Path

import numpy as np


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def maps(root):
    import cv2
    from PIL import Image
    from scipy.spatial import cKDTree
    from ..hair_author.projection import Mesh
    from ..skin_transfer import cast
    from ..strand_binding import unit
    from ..tripo_workflow import packs
    from .finalist_bristles import contour_height

    root = Path(root)
    cfg = packs.read(root / "case.json")
    floor = Path(cfg["floor"])
    base = Path(cfg["previous"]) / "lookdev"
    dst = root / "lookdev"
    source = np.asarray(
        Image.open(Path(cfg["pack"]) / "normalized/back.png").convert("RGB"), "f4"
    )
    luma = source @ np.array([0.2126, 0.7152, 0.0722], dtype="f4")
    hair = (
        np.asarray(
            Image.open(Path(cfg["bakeoff"]) / "cage/carved/refs/back_mask.png").convert(
                "L"
            )
        )
        > 127
    )
    nape_y = packs.read(Path(cfg["pack"]) / "normalization.json")["views"]["back"][
        "after"
    ]["nape"][1]
    yy = np.arange(luma.shape[0])[:, None]
    exposed = (
        (~hair)
        & (source[:, :, 0] > source[:, :, 2] + 14)
        & (luma > 95)
        & (yy > nape_y + 8)
    )
    exposed[-8:] = False
    depth = cv2.distanceTransform(exposed.astype("u1"), cv2.DIST_L2, 5)
    high = np.log(np.maximum(luma, 1)) - np.log(
        np.maximum(cv2.GaussianBlur(luma, (0, 0), 5.5), 1)
    )
    grain = np.exp(1.65 * high.clip(-0.085, 0.085) * smooth((depth - 4) / 12))
    Image.fromarray(np.rint(127.5 * grain).astype("u1")).save(
        dst / "rear-neck-grain.png"
    )
    s = np.load(floor / "lookdev/surface.npz")
    xyz, tri, uv = (s[k] for k in ("xyz", "triangles", "uv"))
    lm = np.load(floor / "scan-landmarks.npz")
    normal = np.array(Image.open(base / "native-pores.png").convert("RGB"))
    h, w = normal.shape[:2]
    xy = uv.reshape(-1, 2)
    plane = Mesh(np.c_[xy, np.zeros(len(xy))], np.arange(len(xy)).reshape(-1, 3))
    brow = np.concatenate([lm["crv_brow_upper_" + side] for side in "lr"])
    lips = [
        np.concatenate([lm["crv_lip_" + k + "_outer_" + side] for side in "lr"])
        for k in ("upper", "lower")
    ]
    # Separate the 1-4 mm tangent-slope band. Do not amplify fine pores or the full normal.
    slopes = (normal[..., :2].astype("f4") - 127.5) / np.maximum(
        1, normal[..., 2:].astype("f4") - 127.5
    )
    band = cv2.GaussianBlur(slopes, (0, 0), 1.8) - cv2.GaussianBlur(slopes, (0, 0), 9.0)
    with np.load(root / "facial-hair/attachment.npz") as fibers:
        lashes = fibers["Eyelashes"][:, 0]
    up = np.vstack([lm["crv_eyelid_upper_" + side] for side in "lr"])
    low = np.vstack([lm["crv_eyelid_lower_" + side] for side in "lr"])
    upper = cKDTree(up).query(lashes)[0] < cKDTree(low).query(lashes)[0]
    roots = cKDTree(lashes[upper])
    bed = np.zeros((h, w), "u1")
    out = normal.copy()
    changed = 0
    for y0 in range(0, h, 32):
        yy, xx = np.mgrid[y0 : min(y0 + 32, h), :w]
        rays = np.c_[
            (xx.ravel() + 0.5) / w, 1 - (yy.ravel() + 0.5) / h, np.ones(xx.size)
        ]
        ids, bc, _ = cast(plane.scene, rays, np.broadcast_to([0, 0, -1], rays.shape))
        hit = ids >= 0
        x, y, z = np.einsum("ij,ijk->ik", bc[hit], xyz[tri[ids[hit]]]).T
        orbit = (
            (abs(y) < 0.069)
            & (x > 0.060)
            & (z > up[:, 2].min() - 0.004)
            & (z < up[:, 2].max() + 0.006)
        )
        pos = np.column_stack([x[orbit], y[orbit], z[orbit]])
        dist = roots.query(pos)[0]
        bed[yy.ravel()[hit][orbit], xx.ravel()[hit][orbit]] = np.rint(
            255 * smooth((0.00165 - dist) / 0.00135)
        )
        above = z - contour_height(brow, y)
        forehead = (
            smooth((0.069 - abs(y)) / 0.014)
            * smooth((above - 0.001) / 0.010)
            * smooth((0.073 - above) / 0.015)
        )
        glabella = (
            smooth((0.016 - abs(y)) / 0.009)
            * smooth((above + 0.014) / 0.010)
            * smooth((0.024 - above) / 0.010)
        )
        vermilion = (
            smooth((min(lips[0][:, 1].max(), -lips[0][:, 1].min()) - abs(y)) / 0.004)
            * smooth((z - contour_height(lips[1], y)) / 0.002)
            * smooth((contour_height(lips[0], y) - z) / 0.002)
        )
        mask = np.maximum.reduce([forehead, glabella, vermilion]) * smooth(
            (x - 0.044) / 0.020
        )
        use = mask > 0
        iy, ix = yy.ravel()[hit][use], xx.ravel()[hit][use]
        value = slopes[iy, ix] + 0.42 * mask[use, None] * band[iy, ix]
        out[iy, ix] = np.rint(
            (1 + unit(np.c_[value, np.ones(len(value))])) * 127.5
        ).clip(0, 255)
        changed += len(iy)
    Image.fromarray(out).save(dst / "native-pores.png")
    Image.fromarray(bed).save(dst / "lash-root-bed.png")
    for role in ("eyeLeft", "eyeRight"):
        rgb = np.asarray(Image.open(base / (role + ".png")).convert("RGB"), "f4") / 255
        h, w = rgb.shape[:2]
        y, x = np.ogrid[:h, :w]
        radial = np.hypot((x + 0.5) / w - 0.5, (y + 0.5) / h - 0.5)
        annulus = smooth((radial - 0.040) / 0.015) * smooth((0.158 - radial) / 0.017)
        linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
        linear *= 1 - annulus[..., None] * np.array([0.49, 0.53, 0.56])
        rgb = np.where(
            linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055
        )
        Image.fromarray(np.rint(255 * rgb).clip(0, 255).astype("u1")).save(
            dst / (role + ".png")
        )
    coverage = follicle_maps(root)
    packs.write(
        dst / "polish.json",
        dict(
            meso_gain=1.42,
            localized_texels=changed,
            changed_normal_texels=int(np.any(out != normal, axis=2).sum()),
            unchanged_facial_albedo=packs.sha(base / "skin-albedo.png")
            == packs.sha(dst / "skin-albedo.png"),
            **coverage,
        ),
    )


def follicle_maps(root):
    """Measure scalp root coverage and continue native neck colours across the scan edge."""
    from PIL import Image
    from scipy.spatial import cKDTree
    from ..tripo_workflow import packs

    root = Path(root)
    cfg = packs.read(root / "case.json")
    floor = Path(cfg["floor"])
    dst = root / "lookdev"
    base = Path(cfg["previous"]) / "lookdev"
    s = np.load(floor / "lookdev/surface.npz")
    lm = np.load(floor / "scan-landmarks.npz")
    xyz, tri, uv = (s[k] for k in ("xyz", "triangles", "uv"))
    with np.load(root / "ridge/qualified.npz") as strands:
        follicles = np.concatenate(
            [strands[k][:, 0] for k in ("HairMain", "BabyHairFront", "BabyHairBack")]
        )
    rad = xyz - [-0.027, 0, 0.146]
    yaw = np.arctan2(rad[:, 1], rad[:, 0])
    edge = 0.048 + 0.126 * np.clip((np.cos(yaw) + 0.4) / 1.32, 0, 1)
    dist = cKDTree(follicles).query(xyz)[0]
    shadow = smooth((0.022 - dist) / 0.017) * smooth((xyz[:, 2] - edge + 0.001) / 0.009)
    from ..hair_author.scalp_coverage import photo_interior

    interior = photo_interior(
        xyz, s["normals"], packs.read(root / "studio-cameras.json"), cfg["bakeoff"]
    )
    shadow *= smooth((interior - 0.30) / 0.60)
    for k in ("crv_ear_outer_helix_l", "ear_outer_helix_r"):
        helix = lm[k]
        lo, hi = helix.min(0), helix.max(0)
        pinna = (
            (xyz[:, 1] * helix[:, 1].mean() > 0)
            & (xyz[:, 0] > lo[0] - 0.004)
            & (xyz[:, 0] < hi[0] + 0.004)
        )
        shadow[pinna] *= smooth((xyz[pinna, 2] - hi[2] - 0.004) / 0.008)
    np.save(dst / "scalp-shadow.npy", shadow.astype("f4"))
    # Continue the observed skin across the scan's low-neck donor boundary.
    neck = packs.read(floor / "lookdev/scan-pbr.json")["neck_z_m"]
    atlas = np.asarray(Image.open(base / "skin-albedo.png").convert("RGBA"))
    uv_mid = uv.mean(1)
    face = xyz[tri].mean(1)
    rgba = atlas[
        ((1 - uv_mid[:, 1]) * atlas.shape[0]).astype(int).clip(0, atlas.shape[0] - 1),
        (uv_mid[:, 0] * atlas.shape[1]).astype(int).clip(0, atlas.shape[1] - 1),
    ]
    use = (face[:, 2] > neck + 0.025) & (face[:, 2] < neck + 0.042) & (rgba[:, 3] > 240)
    tree = cKDTree(face[use, :2])
    _, ix = tree.query(xyz[:, :2], k=18)
    swatch = np.median(rgba[use, :3][ix], axis=1) / 255
    np.save(
        dst / "collar-continuation.npy",
        np.where(
            swatch <= 0.04045, swatch / 12.92, ((swatch + 0.055) / 1.055) ** 2.4
        ).astype("f4"),
    )
    return dict(scalp_vertices=int((shadow > 0).sum()), collar_samples=int(use.sum()))


def posed_lid_shadow(eye, rest, posed, curves):
    """Evaluate the overhead margin on the posed globe in head-local coordinates."""
    fixed = (rest[:, 2] > 0.15) & (rest[:, 0] < 0.03)
    a, b = posed[fixed].mean(0), rest[fixed].mean(0)
    u, _, vt = np.linalg.svd((posed[fixed] - a).T @ (rest[fixed] - b))
    rot = u @ vt
    world = (eye - a) @ rot + b
    ids = np.array([np.argmin(np.linalg.norm(rest - k, axis=1)) for k in curves])
    rim = ((posed[ids] + (curves - rest[ids]) @ rot.T) - a) @ rot + b
    order = np.argsort(rim[:, 1])
    z = np.interp(world[:, 1], rim[order, 1], rim[order, 2])
    center = world.mean(0)
    return (
        smooth((world[:, 2] - z + 0.0034) / 0.0028)
        * smooth((world[:, 0] - center[0]) / 0.006)
        * smooth((0.009 - abs(world[:, 1] - center[1])) / 0.003)
    )
