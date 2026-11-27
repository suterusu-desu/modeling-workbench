"""Four registered views of the fitted neutral against the immutable master triangles."""

import json
from pathlib import Path

import numpy as np
from PIL import Image

from . import blender
from .tripo import digest
from .skin_transfer import scanned_surface, cast, unit, EmbreeScene, TriangleMesh


def wire_pixels(
    vertices, faces, scene, fitted, fitted_faces, receiver, center, width, angle, size
):
    theta = np.deg2rad(angle)
    right = np.array([np.cos(theta), np.sin(theta), 0])
    forward = np.array([-np.sin(theta), np.cos(theta), 0])
    up = np.array([0.0, 0.0, 1.0])
    px = width / size
    canvas = np.full((size, size, 3), [33, 36, 40], dtype=np.uint8)
    normals = unit(
        np.cross(
            fitted[fitted_faces[:, 1]] - fitted[fitted_faces[:, 0]],
            fitted[fitted_faces[:, 2]] - fitted[fitted_faces[:, 0]],
        )
    )
    light = unit(right * 0.3 - forward * 0.8 + up * 0.5)
    for start in range(0, size, 32):
        rows = min(size - start, 32)
        y, x = np.mgrid[start : start + rows, :size]
        origins = (
            center
            - forward
            + (x.ravel()[:, None] + 0.5 - size / 2) * px * right
            + (size / 2 - y.ravel()[:, None] - 0.5) * px * up
        )
        rays = np.broadcast_to(forward, origins.shape)
        fi, _, depth = cast(receiver, origins, rays)
        mi, bary, md = cast(scene, origins, rays)
        tile = canvas[start : start + rows].reshape(-1, 3)
        on = fi >= 0
        lambert = 0.5 + 0.5 * np.clip(normals[fi[on]] @ light, 0, 1)
        tile[on] = lambert[:, None] * [244, 151, 62]
        visible = mi >= 0
        ids = np.flatnonzero(visible)
        tri = vertices[faces[mi[visible]]]
        world = tri - tri[:, 0:1, :]
        uv = np.stack((world @ right, world @ up), axis=-1) / px
        edge = np.roll(uv, -1, axis=1) - uv
        area = np.abs(uv[:, 1, 0] * uv[:, 2, 1] - uv[:, 2, 0] * uv[:, 1, 1])
        altitude = area[:, None] / np.maximum(
            np.roll(np.linalg.norm(edge, axis=2), -1, axis=1), 1e-9
        )
        dist = np.min(bary[visible] * altitude, axis=1)
        alpha = np.clip(1.0 - dist / 0.55, 0, 1) * np.where(
            on[ids] & (md[ids] > depth[ids] + px), 0.36, 0.82
        )
        tile[ids] = (
            tile[ids] * (1 - alpha[:, None]) + np.array([57, 141, 250]) * alpha[:, None]
        )
    return Image.fromarray(canvas)


def review(root, guide_path, folder):
    folder = Path(folder).resolve()
    root = Path(root).resolve()
    if not folder.is_relative_to(root):
        raise ValueError("Choose a fitted head within this character project")
    cage = folder / "master-cage"
    config = json.loads((cage / "master.json").read_text())
    guide = config["guide"]
    if (
        Path(guide["path"]).resolve() != Path(guide_path).resolve()
        or digest(guide_path) != config["sha256"]
    ):
        raise ValueError("Requested guide differs from the fitted master cage")
    src, _, faces, source_uv, images = scanned_surface(guide)
    target = cage / "skin-target.npy"
    filtered = target.is_file()
    if filtered:
        stamp = json.loads((cage / "constraints.json").read_text())
        if stamp.get("master_sha256") != config["sha256"] or digest(
            target
        ) != stamp.get("filtered_target_sha256"):
            raise ValueError(
                "Filtered target differs from the one used by the cage fit"
            )
        recorded = np.load(target)
        if config.get("surface_target") == "raw" and not np.array_equal(recorded, src):
            raise ValueError("Raw fit target differs from original GLB vertices")
        src = recorded
    elif "beard_fringe" in config:
        raise ValueError("Filtered skin target is missing")

    geo = np.load(folder / "skin-maps/receiver.npz")
    fitted, tri = geo["pos"], geo["tri"]
    with np.load(cage / "seed.npz") as seed:
        corners = seed["quads"].ravel()
        canonical = seed["rest"][corners]
    native = np.load(cage / "fitted.npy")[corners]
    if not np.array_equal(geo["canonical"], canonical) or not np.allclose(
        fitted, native, rtol=0, atol=1e-6
    ):
        raise ValueError(
            "Overlay input differs from the registered neutral or material order"
        )
    scene, receiver = EmbreeScene(), EmbreeScene()
    _meshes = TriangleMesh(scene, src, faces), TriangleMesh(receiver, fitted, tri)
    # The same registration and orthographic camera are shared by every
    # surface. Match the original full-resolution portrait setup at the front.
    center = (
        np.array(guide["translation"]) + np.array([0.0, 0.0, 0.62]) * guide["scale"]
    )
    width = 0.71 * guide["scale"]
    out = folder / "overlay"
    out.mkdir(exist_ok=True)
    from .skin_gate import prepare

    with np.load(cage / "seed.npz") as seed:
        exclusions = prepare(
            out, src, faces, source_uv, images[0], config, seed, tri, filtered=filtered
        )
    del images
    for label, angle in (
        ("front", 0),
        ("three-quarter", 45),
        ("left", 90),
        ("right", -90),
    ):
        wire_pixels(
            src, faces, scene, fitted, tri, receiver, center, width, angle, 1024
        ).save(out / (label + ".png"))
    result = blender.run(
        dict(
            source=str(folder / "seamless.blend"),
            output=str(out),
            cage_review={
                "guide": guide,
                "cage": str(cage),
                "target": center.tolist(),
                "filtered": filtered,
                "raw_visible": config.get("surface_target") == "raw",
                **({"limit_mm": 0.30} if config.get("surface_target") == "raw" else {}),
                "width": width,
            },
        ),
        timeout=450,
    )
    if config.get("surface_target") == "raw":
        _record_folds(result, folder, out)
    result.update(
        excluded_samples=exclusions,
        master_sha256=config["sha256"],
        filtered_target_sha256=digest(target) if filtered else None,
        native_fitted_scene=digest(folder / "seamless.blend"),
        fitted_sha256=digest(cage / "fitted.npy"),
        seed_sha256=digest(cage / "seed.npz"),
        color_key={
            "blue": "spike-filtered master triangle edges"
            if filtered and config.get("surface_target") != "raw"
            else "original master triangle edges",
            "orange": "fitted ICT skin",
        },
    )
    for src_name in ("master", "corrected"):
        path = (
            out / "master/view.png"
            if src_name == "master"
            else folder.parent / "corrected-check/view.png"
        )
        if path.is_file():
            with Image.open(path) as a, Image.open(out / "fitted/view.png") as b:
                if a.size != b.size:
                    raise ValueError("Native portrait sizes differ")
                pair = Image.new("RGB", (a.width + b.width, a.height))
                pair.paste(a, (0, 0))
                pair.paste(b, (a.width, 0))
                pair.save(out / (src_name + "-vs-fit.png"))
    result["evidence_sha256"] = {p.name: digest(p) for p in out.glob("*.png")}
    (out / "measurement.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    return result

def expression_overlay(root, guide_path, registration, pose):
    """Draw original registered expression triangles over a rig-evaluated actor pose."""
    from .fitting.registration import apply_registration

    root = Path(root).resolve()
    guide_path, registration, pose = (Path(p).resolve() for p in (guide_path, registration, pose))
    if not all(p.is_relative_to(root) for p in (guide_path, registration, pose)):
        raise ValueError("Expression geometry and pose must belong to this character project")
    cfg = json.loads(registration.read_text(encoding="utf-8"))
    neutral = (Path(cfg["fit_directory"]) / "seamless.blend").resolve()
    if not neutral.is_relative_to(root) or digest(neutral) != cfg["clean_scene_sha256"]:
        raise ValueError("The approved neutral scene has changed since registration")
    guide = cfg["guide"]
    if Path(guide["path"]).resolve() != guide_path or cfg["export_sha256"] != digest(guide_path):
        raise ValueError("Registration belongs to a different expression export")
    with np.load(pose, allow_pickle=False) as data:
        actor = data["vertices"]
        faces = data["triangles"]
        center = data["camera_center"]
        width = float(data["camera_width"])
        if str(data["neutral_sha256"]) != cfg["clean_scene_sha256"] or str(data["guide_sha256"]) != cfg["export_sha256"]:
            raise ValueError("The evaluated pose and registration use different input geometry")
    if (
        actor.ndim != 2 or actor.shape[1] != 3 or not len(actor)
        or faces.ndim != 2 or faces.shape[1] != 3 or not len(faces)
        or faces.dtype.kind not in "iu" or faces.min() < 0 or faces.max() >= len(actor)
        or center.shape != (3,) or not np.isfinite(center).all()
        or not np.isfinite(actor).all() or not np.isfinite(width) or width <= 0
    ):
        raise ValueError("Invalid evaluated pose topology or review camera")

    source, _, source_faces, _, textures = scanned_surface(guide)
    del textures
    cage = apply_registration(source, cfg)
    from .overlap_views import render
    output = pose.parent / "overlay"
    render(actor, faces, cage, source_faces, center, width, output)
    return {"directory": str(output), "pose_sha256": digest(pose), "registered_guide_sha256": cfg["export_sha256"]}

def measure_raw(folder, limit_mm, scene=None):
    """Measure outward-visible facial skin against the original registered GLB."""
    from .skin_gate import prepare
    folder = Path(folder).resolve()
    scene = Path(scene).resolve(strict=True) if scene is not None else folder / "seamless.blend"
    cage = folder / "master-cage"
    config = json.loads((cage / "master.json").read_text())
    guide = config["guide"]
    if digest(guide["path"]) != config["sha256"]:
        raise ValueError("Immutable master fingerprint differs")
    out = folder / "raw-measurement"
    out.mkdir(exist_ok=True)
    src, _, faces, uv, images = scanned_surface(guide)
    with np.load(cage / "seed.npz") as seed, np.load(folder / "skin-maps/receiver.npz") as receiver:
        exclusions = prepare(out, src, faces, uv, images[0], config, seed, receiver["tri"], filtered=True)
    del src, faces, uv, images
    result = blender.run(dict(source=str(scene), output=str(out),
        cage_review=dict(guide=guide, cage=str(cage), filtered=False, raw_visible=True,
                         limit_mm=limit_mm, portraits=False)), timeout=480)
    _record_folds(result, folder, out)
    result.update(excluded_samples=exclusions, master_sha256=config["sha256"],
                  native_fitted_scene=digest(scene))
    (out / "measurement.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    return result


def _record_folds(result, folder, out):
    folds = _fold_measurement(folder, out)
    result["frontal_exterior_folds"] = folds
    if any(row["double_hits"] for row in folds.values()) or any(result["exterior_optical_triangle_pairs"].values()):
        result["status"] = "hold: exterior folds or optical intersections"


def _fold_measurement(folder, out):
    cage = folder / "master-cage"
    from .construction_diagnostics import front_fold_rays
    from .skin_gate import regions
    with (np.load(cage / "seed.npz") as seed, np.load(out / "outer-support.npz") as support,
          np.load(folder / "skin-maps/receiver.npz") as receiver):
        exterior = seed["quads"].ravel()[receiver["tri"]][support["outer"]]
        masks = regions(seed["rest"][exterior].mean(axis=1), seed["landmark_rest"])
        fitted = np.load(cage / "fitted.npy")
        face_width = np.linalg.norm(seed["landmarks"][16] - seed["landmarks"][0])
        return {name: front_fold_rays(fitted, exterior[masks[name]], face_width / 1024)
                 for name in ("outer eyelids", "outer lip vermilion")}
