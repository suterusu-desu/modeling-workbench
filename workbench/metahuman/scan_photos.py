"""Transfer only observed fine pigment from QA-qualified cardinal scan photography."""

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .. import concept_lock
from ..tripo_workflow import bakeoff


def released_photos(folder):
    from ..tripo_workflow import packs

    folder = Path(folder)
    sheet = folder / "epipolar-audit.json"
    if sheet.is_file():
        audit = packs.read(sheet)
        if packs.sha(Path(audit["source_sheet"])) != audit["source_sha256"]:
            raise ValueError("Approved turnaround sheet differs from its slice receipt")
        return folder, {k: v["sha256"] for k, v in audit["views"].items()}
    return folder / "candidate", packs.read(folder / "owner-release.json")["upload_sha256"]


def capture_frame(root):
    report = json.loads((Path(root) / "input/export.json").read_text())
    height = report["height_m"]
    width = height / 0.74
    return np.array([0.0, 0.0, height * 0.5 - 0.06 * width]), width


def measure_clean_landmarks(project, root):
    from ..workspace import local
    from ..tripo_workflow import packs
    from ..likeness_audit.features import Landmarks, rgb

    project, root = Path(project), Path(root)
    pack = local(project, packs.read(root / "pass.json")["reference_pack"])
    photos, release = released_photos(pack)
    front = photos / "front.png"
    if packs.sha(front) != release["front"]:
        raise ValueError("Approved front photograph changed")
    net = Landmarks()
    try:
        m = net(rgb(front))
    finally:
        net.close()
    if m is None:
        raise ValueError("No facial landmarks in approved front")
    ids = dict(
        pupil_left=468,
        pupil_right=473,
        brow_left=105,
        brow_right=334,
        nose_base=2,
        chin=152,
        medial_left=133,
        medial_right=362,
    )
    points = {k: m[i].tolist() for k, i in ids.items()}
    points["lip_seam"] = m[[13, 14]].mean(0).tolist()
    points["pupils"] = m[[468, 473]].mean(0).tolist()
    records = {"front": {"sha256": release["front"], "points": points}}
    if (pack / "epipolar-audit.json").exists():
        views = packs.read(pack / "epipolar-audit.json")["views"]
        profiles = {s: views[s]["normalized_xy"] for s in ("left", "right")}
    else:
        profiles = packs.read(pack / "overlay-case.json")["profiles"]["landmarks"]
    for side, traced in profiles.items():
        keys = (
            "nose_tip",
            "nose_base",
            "brow",
            "pupils",
            "lip_seam",
            "ear_top",
            "ear_bottom",
        )
        records[side] = {
            "sha256": release[side],
            "points": {k: traced[k] for k in keys},
        }
    packs.write(root / "clean-landmarks.json", records)


def clean_pack_plates(project, folder, resolution=1384, *, annotations=None):
    """Resolve private clean edits by their approved hash and measure their own matte."""
    from ..tripo_workflow import packs
    from ..tripo_workflow.landmarks import detect, matte

    photos, release = released_photos(folder)
    plates, records, marks = {}, {}, {}
    for view in ("front", "left-profile", "right-profile", "back"):
        stem = bakeoff.PHOTO[view]
        path = photos / (stem + ".png")
        if packs.sha(path) != release[stem]:
            raise ValueError(f"The approved clean photograph changed: {stem}")
        with Image.open(path) as image:
            rgb = np.asarray(image.convert("RGB"))
        _, mask = matte(rgb)
        points = detect(rgb, mask, stem)
        if annotations and stem in annotations:
            record = annotations[stem]
            if record["sha256"] != release[stem]:
                raise ValueError("Clean landmarks belong to a different photograph")
            points.update(record["points"])
        crown = points["crown"][1]
        if stem == "front":
            frontal_height = points["chin"][1] - crown
        height = points["chin"][1] - crown if "chin" in points else frontal_height
        size = round(height / 0.74)
        y = round(crown - 0.07 * size)
        if size < rgb.shape[0] * 0.5:
            raise ValueError(f"Invalid clean crown-to-chin measurement: {stem}")
        x = round((rgb.shape[1] - size) / 2)
        crop = (x, y, x + size, y + size)
        color = Image.new("RGB", (size, size), "#cccccc")
        color.paste(Image.fromarray(rgb), (-x, -y))
        opacity = Image.fromarray(mask.astype("u1") * 255).crop(crop)
        plates[view] = (
            color.resize((resolution, resolution), Image.Resampling.LANCZOS),
            opacity.resize((resolution, resolution), Image.Resampling.NEAREST),
        )
        records[view] = {
            "source": path.relative_to(project).as_posix(),
            "sha256": release[stem],
            "crop": list(crop),
        }
        marks[stem] = {"after": points}
    return plates, records, marks


def prepare(project, root):
    project, root = Path(project), Path(root)
    out = root / "photography"
    out.mkdir(exist_ok=True)
    center, width = capture_frame(root)
    angles = {"front": 0, "left-profile": 90, "right-profile": -90, "back": 180}
    geo = root / "lookdev/surface.npz"
    base = root / "lookdev/albedo-observed.png"
    if not base.is_file():
        base = root / "lookdev/albedo.png"
    concept_lock.guides(geo, base, out, center, width, 1024, angles=angles)
    # project_views expects a frozen registered surface alongside its guides.
    import shutil

    shutil.copyfile(geo, out / "surface.npz")
    cfg = json.loads((root / "pass.json").read_text())
    if "reference_pack" in cfg:
        from ..workspace import local

        annotations = json.loads((root / "clean-landmarks.json").read_text())
        plates, records, marks = clean_pack_plates(
            project, local(project, cfg["reference_pack"]), annotations=annotations
        )
    else:
        plates, records = bakeoff.qualified_pack_plates(project, "head-clean", 1384)
        folder = project / "turnaround/tripo-v2/head-clean"
        marks = json.loads((folder / "normalization.json").read_text())["views"]
    curves = np.load(root / "scan-landmarks.npz")
    spec = {
        "size": 4096,
        "albedo": str(base.relative_to(project)),
        "photographic_detail_only": True,
        "edge_aware_pigment": "reference_pack" in cfg,
        "views": {},
        "alignment": {},
    }
    for view, angle in angles.items():
        dest = out / view
        image, mask = plates[view]
        image.putalpha(mask)
        image.save(dest / "plate.png")
        spec["views"][view] = str((dest / "plate.png").relative_to(project))
        stem = bakeoff.PHOTO[view]
        measured = marks[stem]["after"]
        crop = records[view]["crop"]
        frame = concept_lock.axes(angle)

        def screen(p):
            return (np.asarray(p) - center) @ frame[:2].T / width + 0.5

        def origin(name):
            return (np.asarray(measured[name]) - crop[:2]) / (crop[2] - crop[0])

        pins = []

        def pin(key, points):
            if key in measured and len(points):
                pins.append(
                    (screen(np.median(points, axis=0)).tolist(), origin(key).tolist())
                )

        if view == "front":
            for side, key in (("l", "pupil_right"), ("r", "pupil_left")):
                pin(key, curves["crv_iris_" + side])
                pin(
                    key.replace("pupil", "brow"),
                    curves["crv_brow_intermediate_" + side],
                )
        elif view != "back":
            side = "l" if angle > 0 else "r"
            pin("pupils", curves["crv_iris_" + side])
            pin("brow", curves["crv_brow_intermediate_" + side])
        if view != "back":
            pin("lip_seam", curves["pt_lip_upper_inner_m"])
            pin(
                "nose_base",
                np.concatenate([curves["crv_nostril_" + s] for s in ("l", "r")]),
            )
        # Silhouette support is added in register_view. Fixed frame controls prevent
        # extrapolation through the unobserved neck or beyond profile extremities.
        for xy in ([0.5, 0.07], [0.5, 0.81], [0.05, 0.45], [0.95, 0.45], [0.5, 0.97]):
            pins.append((xy, xy))
        spec["alignment"][view] = pins
        # Apply feathered eye/lip/nostril exclusions in the target camera plane.
        valid = np.full((1024, 1024), 255, "u1")
        if view != "back":
            for side in (
                ("l", "r") if view == "front" else (("l",) if angle > 0 else ("r",))
            ):
                for kind in (
                    ("crv_eyelid_upper_", "crv_eyelid_lower_"),
                    ("crv_nostril_",),
                    ("crv_lip_upper_outer_", "crv_lip_lower_outer_"),
                ):
                    pts = np.concatenate([curves[prefix + side] for prefix in kind])
                    px = np.rint(screen(pts) * 1024).astype("i4")
                    cv2.fillConvexPoly(valid, cv2.convexHull(px), 0)
        valid = cv2.erode(valid, np.ones((5, 5), "u1"))
        Image.fromarray(cv2.GaussianBlur(valid, (0, 0), 2)).save(
            dest / "detail-mask.png"
        )
    (out / "inputs.json").write_text(json.dumps(records, indent=2))
    concept_lock.project_views(project, spec, out)


def rendered_stroma(root, front_path):
    from .identity_review import limbus_circle, stroma

    center, span = capture_frame(root)
    pixels = np.array(Image.open(front_path).convert("RGB"))
    size = len(pixels)
    colors = {}
    with np.load(Path(root) / "scan-landmarks.npz") as curves:
        for role, side in (("eyeLeft", "l"), ("eyeRight", "r")):
            curve = curves["crv_iris_" + side]
            xyz = curve.mean(0) - center
            seed = [
                size * (0.5 + xyz[1] / span),
                size * (0.5 - xyz[2] / span),
                size * np.ptp(curve[:, 1]) / (2 * span),
            ]
            circle = limbus_circle(pixels, seed)
            colors[role] = stroma(pixels, circle)
    return colors


def iris(
    root, project, dcc, *, observed=None, appearance=None, prior=None, target=None
):
    from .groom import smooth
    from .identity_review import stroma

    root, project, dcc = Path(root), Path(project), Path(dcc)
    output = Path(appearance) if appearance is not None else root / "lookdev"
    cfg = json.loads((root / "pass.json").read_text())
    if "reference_pack" in cfg:
        from ..workspace import local

        pack = local(project, cfg["reference_pack"])
        annotations = json.loads((root / "clean-landmarks.json").read_text())
        _, _, marks = clean_pack_plates(project, pack, annotations=annotations)
        params = marks["front"]["after"]
        image = released_photos(pack)[0] / "front.png"
    else:
        pack = project / "turnaround/tripo-v2/head-clean"
        params = json.loads((pack / "normalization.json").read_text())["views"][
            "front"
        ]["after"]
        image = pack / "normalized/front.png"
    photo = np.array(Image.open(image).convert("RGB"))
    original = np.asarray(Image.open(dcc / "Maps/Eyes_Color.png").convert("RGB"))
    h, w = original.shape[:2]
    yy, xx = np.ogrid[:h, :w]
    rad = np.hypot((xx + 0.5) / w - 0.5, (yy + 0.5) / h - 0.5)
    band = (rad > 0.065) & (rad < 0.125)
    mask = smooth((rad - 0.04) / 0.015) * smooth((0.158 - rad) / 0.017)
    interpupillary = np.linalg.norm(
        np.subtract(params["pupil_left"], params["pupil_right"])
    )
    results = {}
    for name, mark in (("eyeLeft", "pupil_right"), ("eyeRight", "pupil_left")):
        xy = params[mark]
        color = np.array(stroma(photo, (*xy, interpupillary * 0.09)))
        if target is not None:
            color = np.asarray(target[name])
        gain = color / np.maximum(1, np.median(original[band], axis=0))
        if observed is not None:
            reference_gain = prior[name]["native_gain"] if prior is not None else gain
            gain = np.asarray(reference_gain) * color / np.maximum(1, observed[name])
        rgb = original * (1 + mask[..., None] * (gain - 1))
        Image.fromarray(np.rint(np.clip(rgb, 0, 255)).astype("u1")).save(
            output / (name + ".png")
        )
        results[name] = {
            "target_photo_stroma": color.tolist(),
            "native_gain": gain.tolist(),
            **({"rendered_probe_rgb": observed[name]} if observed else {}),
        }
    if "reference_pack" in cfg:
        # Sample the exposed wet inner canthus and neighboring sclera at the
        # clean photograph's observed landmarks. Keep skin projection off the
        # separate UV island that lines the eye pocket.
        samples = {"canthus": [], "sclera": []}
        for side, iris_key in (("left", "pupil_left"), ("right", "pupil_right")):
            corner = np.array(params["medial_" + side])
            pupil = np.array(params[iris_key])
            for key, fraction in (("canthus", 0.15), ("sclera", 0.45)):
                x, y = np.rint(corner + fraction * (pupil - corner)).astype(int)
                samples[key].extend(photo[y - 2 : y + 3, x - 2 : x + 3].reshape(-1, 3))
        (output / "ocular-lining.json").write_text(
            json.dumps(
                {
                    key: np.median(values, axis=0).tolist()
                    for key, values in samples.items()
                },
                indent=2,
            )
        )
    (output / "iris.json").write_text(json.dumps(results, indent=2))
