"""Use visible donor skin under ambiguous fringe observations on the native head UVs."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

from ..likeness_audit.audit import VIEWS, read, save
from ..strand_binding import GROUPS
from ..skin_transfer import cast
from .projection import Mesh, project


def smooth(x):
    t = np.clip(x, 0, 1)
    return t * t * (3 - 2 * t)


def localized_donor(current, prior):
    """Estimate local skin-to-donor tint and isolate pigment missing from the clean donor."""
    size = current.shape[1::-1]
    coarse = tuple(max(1, k // 4) for k in size)
    a, b = [
        cv2.resize(im[:, :, :3], coarse, interpolation=cv2.INTER_AREA).astype("f4")
        for im in (current, prior)
    ]
    ratio = np.clip((a + 4) / (b + 4), 0.25, 1.75)
    # Median tissue in the adjacent patch retains the cheek gradient while
    # rejecting narrow dark lines inherited from the photographic fringe.
    quantized = np.rint(ratio * 140).astype("u1")
    field = cv2.GaussianBlur(
        cv2.medianBlur(quantized, 23).astype("f4") / 140, (0, 0), 2
    )
    dark = (b * field - a).max(2)
    mask = smooth((dark - 6) / 12)
    mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    mask = cv2.GaussianBlur(mask, (0, 0), 0.9)
    return cv2.resize(mask, size)[..., None], cv2.resize(field, size)


def bake(case, folder, destination=None):
    import OpenEXR

    case = read(case)
    folder = Path(folder)
    root = Path(case["neutral"]).parent.parent
    old = Path(case["floor"]) / "lookdev"
    current = root / "lookdev"
    dest = Path(destination) if destination else folder / "scalp-lookdev"
    dest.mkdir(exist_ok=True)
    base = Path(case["baseline_hair"])
    cams = read(case["cameras"])
    with np.load(current / "surface.npz") as g:
        xyz, tri, uv, normals = (g[k] for k in ("xyz", "triangles", "uv", "normals"))
    surface = Mesh(xyz, tri)
    with np.load(folder / "bound.npz") as hair:
        hairroots = np.concatenate([hair[k][:, 0] for k in GROUPS[:-1]])
    with np.load(root / "facial-hair/attachment.npz") as face:
        facial = np.concatenate(
            [
                face[k][:, 0]
                for k in (
                    "Brows",
                    "Moustache",
                    "Goatee",
                    "JawStubble",
                    "UpperLashes",
                    "LowerLashes",
                )
            ]
        )
    root_distance = cKDTree(hairroots).query(xyz)[0]
    facial_distance = cKDTree(facial).query(xyz)[0]
    weight = np.zeros(len(xyz))
    coverage = np.zeros(len(xyz))
    bare_witness = np.zeros(len(xyz))
    visible_face = np.zeros(len(xyz))
    with np.load(root / "likeness-audit/landmarks.npz") as features:
        portrait_marks = {
            v: features[v + "_render"][:468]
            for v in ("front", "front-left", "front-right")
        }
    for view, file in VIEWS.items():
        key = "face" if view == "front" else view
        c = cams[key]
        source = (
            np.asarray(
                Image.open(base / "refs" / (key + "_mask.png")).convert("L"), dtype="f4"
            )
            / 255
        )
        previous = (
            np.asarray(
                Image.open(
                    root / "registered-floor/overcast" / (file + "-alpha.png")
                ).getchannel("A"),
                dtype="f4",
            )
            / 255
        )
        # Fill sub-pixel spaces and crossing hair shadows in the donor evidence.
        # Skin seen through a random opening in one view is not a clean sample.
        scale = c["pixel_scale_per_m"]
        rad = round(scale * 0.005)
        mask = cv2.dilate(
            np.maximum(source, previous),
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad + 1, 2 * rad + 1)),
        )
        mask = cv2.GaussianBlur(mask, (0, 0), scale * 0.003)
        z = surface.raster(c, (0, 0, source.shape[1], source.shape[0]))[1]
        pix = project(c, xyz).round().astype(int)
        x, y = pix.T
        x = x.clip(0, mask.shape[1] - 1)
        y = y.clip(0, mask.shape[0] - 1)
        hit = abs(xyz @ c["toward_camera"] - z[y, x]) < 0.003
        angle = np.maximum(0, normals @ c["toward_camera"])
        w = hit * angle**2
        if view in portrait_marks:
            # The neutral cheek, eyelid and brow are already fitted to the
            # photographs. A wisp crossing that region in another camera must
            # not cause the clean-head donor to replace its exposed complexion.
            oval = np.zeros(source.shape, "u1")
            hull = cv2.convexHull(np.rint(portrait_marks[view]).astype("i4"))
            cv2.fillConvexPoly(oval, hull, 1)
            distance = cv2.distanceTransform(oval, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
            inside = smooth((distance[y, x] / scale - 0.001) / 0.005)
            visible_face = np.maximum(
                visible_face, inside * hit * smooth((angle - 0.05) / 0.36)
            )
        interior = (
            cv2.distanceTransform(
                (source > 0.50).astype("u1"), cv2.DIST_L2, cv2.DIST_MASK_PRECISE
            )
            / scale
        )
        # A clearly exposed patch in any direct view vetoes follicle darkening.
        # The dilated mask above is only evidence for replacing polluted albedo.
        bare = 1 - smooth((interior[y, x] - 0.004) / 0.010)
        bare_witness = np.maximum(
            bare_witness, hit * smooth((angle - 0.22) / 0.38) * bare
        )
        weight += w
        coverage += w * mask[y, x]
    occluded = coverage / np.maximum(weight, 0.015)
    mix = np.maximum(
        smooth((0.031 - root_distance) / 0.014), smooth((occluded - 0.10) / 0.42)
    )
    mix *= smooth((facial_distance - 0.003) / 0.012)
    protected = mix * visible_face
    mix = mix - protected
    shade = smooth((0.011 - root_distance) / 0.009) * (1 - bare_witness)
    # Never "cover" an unobserved hanging curtain by painting hair on the neck.
    # Only anatomically rooted skin receives the dark, soft follicle transition.
    flat = uv.reshape(-1, 2)
    atlas = Mesh(
        np.column_stack((flat, np.zeros(len(flat)))),
        np.arange(len(flat)).reshape(-1, 3),
    )
    res = 1536
    y, x = np.mgrid[:res, :res]
    point = np.column_stack(
        ((x.ravel() + 0.5) / res, 1 - (y.ravel() + 0.5) / res, np.ones(x.size))
    )
    ids, bary, _ = cast(atlas.scene, point, np.broadcast_to([0, 0, -1], point.shape))
    valid = (ids >= 0).reshape(res, res)
    idx = distance_transform_edt(~valid, return_distances=False, return_indices=True)

    def texture(s):
        z = (
            np.sum(bary * s[tri[np.maximum(0, ids)]], axis=1)
            .reshape(res, res)
            .astype("f4")
        )
        return z[tuple(idx)]

    strength = texture(mix)
    cap = texture(shade)
    Image.fromarray((cap * 255).round().astype("u1")).save(dest / "root-tone.png")
    Image.fromarray((strength * 255).round().astype("u1")).save(
        dest / "donor-occlusion.png"
    )
    prior = np.asarray(Image.open(old / "skin-albedo.png").convert("RGBA"))
    face = np.asarray(Image.open(current / "skin-albedo.png").convert("RGBA"))
    size = face.shape[1::-1]
    residual, gain_field = localized_donor(face, prior)
    residual *= cv2.resize(texture(protected), size)[..., None]
    Image.fromarray((residual[:, :, 0] * 255).round().astype("u1")).save(
        dest / "visible-face-repair.png"
    )
    strength = cv2.resize(strength, size, interpolation=cv2.INTER_LINEAR)[..., None]
    cap = cv2.resize(cap, size, interpolation=cv2.INTER_LINEAR)[..., None]
    # Calibrate clean donor skin in the exposed boundary band, sampling only
    # chromatic tissue. This avoids borrowing dark photographed scalp shadows.
    sample = (
        (strength[..., 0] > 0.12)
        & (strength[..., 0] < 0.70)
        & (cap[..., 0] < 0.05)
        & (prior[:, :, 0] > 80)
        & (face[:, :, 0] > 85)
        & (face[:, :, 0].astype(float) - face[:, :, 2] > 20)
    )
    gain = np.median(
        (face[:, :, :3][sample].astype(float) + 1) / (prior[:, :, :3][sample] + 1.0),
        axis=0,
    )
    clean = prior[:, :, :3].astype("f4") * np.clip(gain, 0.72, 1.12) * (1 - 0.68 * cap)
    local = prior[:, :, :3] * gain_field
    for name in ("skin-albedo.png", "lid-unfolded.png"):
        raw = np.array(Image.open(current / name).convert("RGBA"))
        raw[:, :, :3] = (
            np.rint(
                raw[:, :, :3] * (1 - strength - residual)
                + clean * strength
                + local * residual
            )
            .clip(0, 255)
            .astype("u1")
        )
        Image.fromarray(raw).save(dest / name)
    f = OpenEXR.File(str(current / "photo-height-m.exr"))
    z = f.channels()["Y"].pixels
    OpenEXR.File(
        {}, {"Y": (z * (1 - strength[..., 0] - residual[..., 0])).astype("f4")}
    ).write(str(dest / "photo-height-m.exr"))
    save(
        dest / "underlay.json",
        dict(
            source="Clean-head UV donor on photo-occluded skin",
            source_skin_gain=gain.tolist(),
            support_vertices=int((mix > 0.5).sum()),
            unchanged_texels=int(((strength == 0) & (residual == 0)).sum()),
            native_samples=int(np.prod(size)),
            root_falloff_m=0.009,
            photo_inward_feather_m=[0.004, 0.014],
            protected_visible_face_vertices=int((visible_face > 0.999).sum()),
        ),
    )
