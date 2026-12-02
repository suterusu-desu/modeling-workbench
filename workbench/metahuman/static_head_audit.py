"""Freeze upper-face cameras on a native scan and measure subsequent portraits in those pixels."""

import argparse
import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from ..concept_lock import axes
from ..hair_author.projection import Mesh
from ..hair_author.scan_registration import scan
from ..likeness_audit.features import Landmarks, rgb
from ..shape_rig import read_glb
from ..strand_validate import accessor
from ..tripo_workflow import packs
from ..tripo_workflow.landmarks import matte
from .clean_plates import CHAINS, compare_curves, trace
from .crown_audit import ray_portrait
from .portrait_overlays import jaw_measure, publish
from .scan_input import metric_frame
from .upper_face_camera import RIGID, fit_camera, surface_anchors

ANGLES = {
    "front": 0,
    "left": 90,
    "right": -90,
    "back": 180,
    "front-left": 45,
    "front-right": -45,
}


def camera(angle, center, span, size):
    basis = axes(angle).astype(float)
    plane = basis[:2] * (size / span)
    return {
        "projection": np.column_stack(
            (plane, (size - 1) / 2 - plane @ center)
        ).tolist(),
        "toward_camera": basis[2].tolist(),
        "size": [size, size],
        "pixel_scale_per_m": size / span,
    }


def embedded(path):
    doc, blob = read_glb(path)
    (primitive,) = doc["meshes"][0]["primitives"]
    material = doc["materials"][primitive["material"]]
    slots = {
        "albedo": material["pbrMetallicRoughness"]["baseColorTexture"],
        "roughness_metallic": material["pbrMetallicRoughness"][
            "metallicRoughnessTexture"
        ],
        "normal": material["normalTexture"],
    }
    textures = {}
    for name, slot in slots.items():
        texture = doc["images"][doc["textures"][slot["index"]]["source"]]
        view = doc["bufferViews"][texture["bufferView"]]
        start = view.get("byteOffset", 0)
        with Image.open(io.BytesIO(blob[start : start + view["byteLength"]])) as im:
            textures[name] = {"size": list(im.size), "format": im.format}
            if name == "albedo":
                albedo = np.asarray(im.convert("RGB"))
    triangles = doc["accessors"][primitive["indices"]]["count"] // 3
    return (
        accessor(doc, blob, primitive["attributes"]["TEXCOORD_0"]),
        albedo,
        {"triangles": triangles, "textures": textures},
    )


def context(root):
    record = packs.read(root / "submission.json")
    photos = Path(record["photos"])
    audit = packs.read(photos / "epipolar-audit.json")
    if packs.sha(Path(audit["source_sheet"])) != record["source_sheet_sha256"]:
        raise ValueError("The approved source sheet changed")
    for name, digest in (record["cardinal_inputs"] | record["audit_only"]).items():
        if (
            packs.sha(photos / (name + ".png")) != digest
            or audit["views"][name]["sha256"] != digest
        ):
            raise ValueError(f"Approved photograph changed: {name}")
    return photos, audit


def portrait(mesh, normals, uv, albedo, cam, folder, view):
    im, mask = ray_portrait(mesh, normals, uv, albedo, cam)
    folder.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.dstack((im, mask.astype("u1") * 255))).save(
        folder / (view + ".png")
    )
    return im


def prepare(root):
    photos, audit = context(root)
    path = root / "native.glb"
    size = audit["output_side_px"]
    native = np.eye(4)
    native[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    xyz, normal, tri = scan(path, native)
    uv, albedo, info = embedded(path)
    low, high = xyz.min(0), xyz.max(0)
    center = (low + high) / 2
    span = (high[2] - low[2]) * 1.05
    seed = camera(0, center, span, size)
    mesh = Mesh(xyz, tri)
    im = portrait(mesh, normal, uv, albedo, seed, root / "seed", "front")
    net = Landmarks()
    try:
        front = net(im)
        if front is None:
            raise ValueError("Cannot identify frontal anatomy on the native scan")
        # This 24 cm physical scale is internal to UE import. Photographic camera
        # fitting below only observes the eyes and nose; it never consumes the chin.
        chin_z = center[2] + ((size - 1) / 2 - front[152, 1]) * span / size
        center_blender = native[:3, :3].T @ center
        definition = {
            "front": [0, -1, 0],
            "up": [0, 0, 1],
            "crown": [*center_blender[:2].tolist(), float(high[2])],
            "chin": [*center_blender[:2].tolist(), float(chin_z)],
        }
        frame = metric_frame(definition, 0.24)
        scale = np.linalg.norm(frame[0, :3])
        offset = frame[:3, 3]
        metric = Mesh(xyz * scale + offset, tri)
        anchors = surface_anchors(mesh, seed, front[sorted(RIGID)]) * scale + offset
        world = dict(zip(sorted(RIGID), anchors, strict=True))
        cameras, receipts = {}, {}
        for view, angle in ANGLES.items():
            if view == "back":
                continue
            start = camera(angle, center * scale + offset, span * scale, size)
            photo = rgb(photos / (view + ".png"))
            if view in ("left", "right"):
                # A true profile hides one iris. Measure the visible iris and nasal
                # stations independently on both images; freeze the nominal 90° rotation.
                rough = portrait(metric, normal, uv, albedo, start, root / "seed", view)
                profile = packs.read(root / "profile-anchors.json")[view]
                ids = [468 if view == "right" else 473, 6, 2]
                points = surface_anchors(metric, start, profile["render"])
                camsrc = dict(zip(ids, points, strict=True))
                target = dict(zip(ids, profile["photo"], strict=True))
            else:
                measured = net(photo)
                if measured is None:
                    raise ValueError(f"No upper-face observation for {view}")
                keys = sorted(RIGID)
                camsrc = world
                if view != "front":
                    rough = portrait(
                        metric, normal, uv, albedo, start, root / "seed", view
                    )
                    local = net(rough)
                    if local is None:
                        raise ValueError(f"No upper-face observation on native {view}")
                    keys = [468, 473, 168, 6, 197, 195, 2]
                    camsrc = dict(
                        zip(
                            keys,
                            surface_anchors(metric, start, local[keys]),
                            strict=True,
                        )
                    )
                target = {k: measured[k] for k in keys}
            cameras[view], receipts[view] = fit_camera(start, camsrc, target)
        half_turn = np.diag([-1.0, -1.0, 1.0])
        front_cam = cameras["front"]
        p = np.array(front_cam["projection"])
        p[:, :3] = p[:, :3] @ half_turn
        cameras["back"] = dict(
            front_cam,
            projection=p.tolist(),
            toward_camera=(half_turn @ front_cam["toward_camera"]).tolist(),
        )
        receipts["back"] = {
            "method": "Fixed 180-degree orbit about the metric head axis; no visible eye/nasal landmarks"
        }
        for view, cam in cameras.items():
            portrait(metric, normal, uv, albedo, cam, root / "renders", view)
        packs.write(root / "studio-cameras.json", cameras)
        packs.write(root / "upper-face-registration.json", receipts)
        packs.write(
            root / "native.json",
            dict(
                **info,
                sha256=packs.sha(path),
                camera=definition,
                frame=frame.tolist(),
                landmarks={str(k): v.tolist() for k, v in world.items()},
            ),
        )
    finally:
        net.close()


def seed_profiles(root):
    _, audit = context(root)
    frame = np.eye(4)
    frame[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    xyz, normals, tri = scan(root / "native.glb", frame)
    uv, albedo, _ = embedded(root / "native.glb")
    mesh = Mesh(xyz, tri)
    low, high = xyz.min(0), xyz.max(0)
    for view in ("left", "right"):
        cam = camera(
            ANGLES[view],
            (low + high) / 2,
            (high[2] - low[2]) * 1.05,
            audit["output_side_px"],
        )
        portrait(mesh, normals, uv, albedo, cam, root / "seed", view)


def scan_overscan(root, padding=48):
    """Extend the sensor beyond the photo edges at the frozen native pixel scale."""
    info = packs.read(root / "native.json")
    xyz, normals, tri = scan(root / "native.glb", metric_frame(info["camera"], 0.24))
    mesh = Mesh(xyz, tri)
    uv, albedo, _ = embedded(root / "native.glb")
    for view, cam in packs.read(root / "studio-cameras.json").items():
        matrix = np.array(cam["projection"])
        matrix[:, 3] += padding
        cam = {
            **cam,
            "projection": matrix.tolist(),
            "size": [n + 2 * padding for n in cam["size"]],
        }
        portrait(mesh, normals, uv, albedo, cam, root / "overscan", view)


def measure(root, destination):
    """Use independently observed traces from each image. Never move a camera or an image."""
    from ..tripo_workflow.landmarks import detect

    photos, audit = context(root)
    views = audit["views"]
    native = destination / "renders"
    dst = destination / "plates"
    manual = packs.read(destination / "profile-traces.json")
    net = Landmarks()
    rows = {}
    try:
        for view in ANGLES:
            photograph = rgb(photos / (view + ".png"))
            model = rgb(native / (view + ".png"))
            ref_mask = matte(photograph)[1]
            with Image.open(native / (view + ".png")) as im:
                if "A" not in im.getbands():
                    raise ValueError(
                        "Render needs independently rasterized surface coverage"
                    )
                model_mask = np.asarray(im.getchannel("A")) > 127
            curves = {}
            observations = {}
            hidden_chain = {}
            boxes = {}
            for role, pixels, mask in [
                ("photo", photograph, ref_mask),
                ("render", model, model_mask),
            ]:
                pts = detect(pixels, mask, view)
                frame = destination / "overscan" / (view + ".png")
                if role == "render" and mask[0].any() and frame.is_file():
                    with Image.open(frame) as image:
                        full = np.asarray(image.getchannel("A")) > 127
                    pad_y, pad_x = (np.array(full.shape) - mask.shape) // 2
                    top = np.flatnonzero(full.any(axis=1))[0]
                    pts["crown"] = [
                        float(np.flatnonzero(full[top]).mean() - pad_x),
                        float(top - pad_y),
                    ]
                if view.startswith("front"):
                    face = net(pixels)
                    if face is None:
                        raise ValueError(
                            f"Missing independent {role} landmarks in {view}"
                        )
                    paths = {k: face[ix] for k, ix in CHAINS.items()}
                    # Start below the zygoma to keep the jaw check off the temporal ridge.
                    for k in ("outer-jaw-left", "outer-jaw-right"):
                        paths[k] = paths[k][2:]
                    pts.update(
                        {
                            "pupils": face[[468, 473]].mean(0),
                            "nose_tip": face[1],
                            "nose_base": face[2],
                            "lip_seam": face[[13, 14]].mean(0),
                            "chin": face[152],
                            "brow": face[[105, 334]].mean(0),
                        }
                    )
                else:
                    paths = {}
                if view in manual:
                    paths.update(manual[view][role]["curves"])
                    pts.update(manual[view][role].get("stations", {}))
                curves[role] = {k: trace(pixels, p, 2) for k, p in paths.items()}
                if view in ("front-left", "front-right"):
                    # A landmark model estimates the occluded mandible through the
                    # lips in a turned head. Preserve that estimate separately and
                    # trace the actually exposed far edge below the lower lip.
                    far_left = view == "front-left"
                    name = "outer-jaw-left" if far_left else "outer-jaw-right"
                    hidden_chain[role] = jaw_measure(
                        curves[role][name], (-1, 0) if far_left else (1, 0)
                    )
                    curves[role][name] = visible_jaw_edge(
                        mask, face[17, 1], face[152, 1], far_left
                    )
                observations[role] = pts
            if view != "back":
                for box, keys in (
                    ("eye", [k for k in curves["photo"] if "lid" in k or "brow" in k]),
                    (
                        "mouth-chin",
                        [
                            k
                            for k in curves["photo"]
                            if "jaw" in k or "lip" in k or "mouth" in k
                        ],
                    ),
                ):
                    points = np.concatenate([curves["photo"][k] for k in keys])
                    lo = np.maximum(0, np.floor(points.min(0) - 9)).astype(int)
                    hi = np.minimum(
                        photograph.shape[1::-1], np.ceil(points.max(0) + 10)
                    ).astype(int)
                    boxes[box] = [*lo.tolist(), *hi.tolist()]
            smooth = publish(
                dst, view, photograph, model, ref_mask, model_mask, curves, boxes
            )
            stations = {}
            for k, ref in views[view]["normalized_xy"].items():
                if k not in observations["render"]:
                    continue
                q = np.array(observations["render"][k])
                delta = q - ref
                # The epipolar sheet uses the central x coordinate for averaged
                # frontal/rear ear stations; only their vertical datum is meaningful.
                stations[k] = {
                    "reference_xy": ref,
                    "render_xy": q.tolist(),
                    "dy_px": float(delta[1]),
                    "dx_px": float(delta[0])
                    if k not in ("neck_cut", "ear_top", "ear_bottom")
                    or view in ("left", "right")
                    and k != "neck_cut"
                    else None,
                }
            distance = {
                k: compare_curves(p, curves["render"][k])
                for k, p in curves["photo"].items()
                if k in curves["render"]
            }
            diff = np.abs(photograph.astype("i2") - model.astype("i2"))
            Image.fromarray(np.minimum(255, diff * 4).astype("u1")).save(
                dst / (view + "-diff-4x.png")
            )
            rows[view] = {
                "stations": stations,
                "curves": distance,
                "jaw_smoothness": smooth,
                "reference_jaw_smoothness": {
                    k: jaw_measure(c, (-1, 0) if k.endswith("left") else (1, 0))
                    for k, c in curves["photo"].items()
                    if k.startswith("outer-jaw-")
                },
                "occluded_far_jaw_landmark_estimate": hidden_chain,
                "silhouette_iou": float(
                    (ref_mask & model_mask).sum() / (ref_mask | model_mask).sum()
                ),
                "boxes": boxes,
            }
    finally:
        net.close()
    packs.write(destination / "landmark-residuals.json", rows)
    size = audit["output_side_px"]
    titles = ["Roll 03", "Render", "Dual contour", "50/50 ghost"]
    grid = Image.new("RGB", (4 * size, 4 * (size + 24) + 24), "#212529")
    draw = ImageDraw.Draw(grid)
    for i, t in enumerate(titles):
        draw.text((8 + i * size, 5), t)
    for i, v in enumerate(("front", "left", "right", "back")):
        y = 24 + i * (size + 24)
        draw.text((8, y + 3), v)
        for j, img in enumerate(
            [
                photos / (v + ".png"),
                native / (v + ".png"),
                dst / (v + "-contour-overlay.png"),
                dst / (v + "-ghost-overlay.png"),
            ]
        ):
            grid.paste(Image.fromarray(rgb(img)), (j * size, y + 24))
    grid.save(destination / "four-view.png")


def visible_jaw_edge(mask, lower_lip_y, chin_y, far_left):
    """Observe the exterior between the lower vermilion and chin in a three-quarter view."""
    pts = []
    for y in range(int(np.ceil(lower_lip_y)) + 1, min(len(mask), int(chin_y) - 1)):
        xs = np.flatnonzero(mask[y])
        if len(xs):
            pts.append((xs[0] if far_left else xs[-1], y))
    return np.asarray(pts, dtype=float)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("stage", choices=("seed", "register", "measure"))
    parser.add_argument("--destination", type=Path)
    args = parser.parse_args()
    if args.stage == "measure":
        measure(args.root, args.destination or args.root)
    else:
        (seed_profiles if args.stage == "seed" else prepare)(args.root)
