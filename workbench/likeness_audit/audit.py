"""Measure native images against a fixed concept packet. Write failures before exiting."""

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from ..hair_author.projection import Mesh
from .features import JAW, Measurements, rgb
from .metrics import REGIONS, crop_bounds, cut, hair_metrics, hairline, line_distance
from .models import digest
from .surface import aligned_original, track_polyline

VIEWS = {
    "front": "front",
    "front-left": "three-quarter",
    "front-right": "front-right",
    "left": "left-profile",
    "right": "right-profile",
    "back": "back",
}
FRONTAL = ("front", "front-left", "front-right")


def read(p):
    return json.loads(Path(p).read_text(encoding="utf8"))


def save(p, data):
    p.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf8")


def photographed_face_control(photo, marks, scalp, floor):
    """Positive control for a face-only change under the frozen scalp and framing."""
    if floor.shape != photo.shape or scalp.shape != photo.shape[:2]:
        raise ValueError("Control and native photograph must share the same grid")
    inside = np.zeros(scalp.shape, "u1")
    cv2.fillConvexPoly(inside, cv2.convexHull(marks[:468].round().astype("i4")), 255)
    weight = cv2.GaussianBlur(inside.astype("f4") * (~scalp) / 255, (0, 0), 1.8)[
        ..., None
    ]
    return np.rint(photo * weight + floor * (1 - weight)).astype("u1")


def measure(config, out, prior=None, phase="full"):
    out = Path(out).resolve()
    pack, hair, images = map(
        Path, (config["pack"], config["baseline_hair"], config["images"])
    )
    face = Path(config["original"])
    for protected in [pack, hair, images, Path(config["floor"])]:
        if out.is_relative_to(protected.resolve()):
            raise ValueError("Audit output overlaps a source")
    out.mkdir(parents=True, exist_ok=True)
    reference_cams = read(hair / "portrait-cameras.json")
    cams = read(config["cameras"]) if config.get("cameras") else reference_cams
    traces = read(config["pinna"])
    refhash = read(pack / "normalization.json")["views"]
    cert = read(pack / "pack.json")["originals"]["face"]
    if digest(face) != cert:
        raise ValueError("Original portrait differs from concept provenance")
    with np.load(hair / "geometry.npz") as g:
        mesh = Mesh(g["xyz"], g["triangles"])
    with np.load(config["neutral"]) as pose:
        current = pose["head"]
    old = read(prior) if prior else None
    if phase == "face" and old is None:
        raise ValueError("Face qualification requires the measured floor audit")
    networks = Measurements()
    source = rgb(face)
    base_marks = networks.landmarks(source)
    if base_marks is None:
        raise ValueError("Original face detection failed")
    origin = networks.identity(source, base_marks)
    report = {
        "phase": phase,
        "views": {},
        "original_sha256": cert,
        "models": networks.hashes,
        "device": networks.torch.cuda.get_device_name(),
        "failures": [],
    }
    embeds = {}
    face_controls = {}
    landmarks = {}
    try:
        for view, name in VIEWS.items():
            photo_path = pack / "normalized" / (view + ".png")
            if digest(photo_path) != refhash[view]["normalized_sha256"]:
                raise ValueError("Reference changed: " + view)
            file = images / (name + ".png")
            maskfile = images / (name + "-alpha.png")
            photo, pic = rgb(photo_path), rgb(file)
            key = "face" if view == "front" else view
            target = (
                np.asarray(Image.open(hair / "refs" / (key + "_mask.png")).convert("L"))
                > 127
            )
            matte = (
                np.asarray(Image.open(maskfile).convert("RGBA").getchannel("A")) > 127
            )
            row = {
                "photo_sha256": digest(photo_path),
                "beauty_sha256": digest(file),
                "matte_sha256": digest(maskfile),
            }
            obs = hair_metrics(
                photo, pic, target, matte, cams[key]["head_window"]["width"]
            )
            row["hair"] = obs
            hp = [
                networks.compare(cut(photo, p["box"]), cut(pic, p["box"]))
                for p in obs["patches"]
            ]
            row["hair_perceptual"] = {
                k: float(np.mean([v[k] for v in hp])) for k in hp[0]
            }
            proof = Image.fromarray(pic)
            draw = ImageDraw.Draw(proof)

            def lines(src, cand):
                for points, color in ((src, "orange"), (cand, "deepskyblue")):
                    draw.line([tuple(x) for x in points], fill=color, width=3)

            if view != "back":
                if view in traces:
                    photo_ear = traces[view]["photo"]
                    ear = track_polyline(
                        mesh,
                        current,
                        reference_cams[key],
                        traces[view]["baseline"],
                        cams[key],
                    )
                    row["pinna"] = line_distance(photo_ear, ear)
                    lines(photo_ear, ear)
                lm = networks.landmarks(photo)
                rc = networks.landmarks(pic)
                if lm is not None and rc is not None:
                    landmarks[view + "_photo"] = lm
                    landmarks[view + "_render"] = rc
                    row["jaw"] = line_distance(lm[JAW], rc[JAW])
                    lines(lm[JAW], rc[JAW])
                if "photo_jaw" in traces.get(view, {}):
                    src = traces[view]["photo_jaw"]
                    dst = track_polyline(
                        mesh,
                        current,
                        reference_cams[key],
                        traces[view]["baseline_jaw"],
                        cams[key],
                    )
                    row["jaw"] = line_distance(src, dst)
                    lines(src, dst)
                if view in FRONTAL:
                    if lm is None or rc is None:
                        raise ValueError("No face observations in " + view)
                    enc = networks.identity(photo, lm)
                    cand = networks.identity(pic, rc)
                    embeds[view] = enc
                    row["arcface"] = float(cand @ enc)
                    row["arcface_vs_original"] = float(cand @ origin)
                    if phase == "face" and config.get("face_control_images"):
                        floor_path = Path(config["face_control_images"]) / (
                            name + ".png"
                        )
                        if digest(floor_path) != old["views"][view]["beauty_sha256"]:
                            raise ValueError(
                                "Frozen surroundings differ from the measured floor"
                            )
                        control = photographed_face_control(
                            photo, lm, target, rgb(floor_path)
                        )
                        observed = networks.landmarks(control)
                        if observed is None:
                            raise ValueError(
                                "Photographic positive control has no face"
                            )
                        face_controls[view] = float(
                            origin @ networks.identity(control, observed)
                        )
                        Image.fromarray(control).save(
                            out / (view + "-positive-control.png")
                        )
                    ips = np.linalg.norm(lm[468] - lm[473])
                    regions = {}

                    def regions_for(ref, marks, label):
                        values = {}
                        for region, ids in REGIONS.items():
                            box = crop_bounds(marks[ids], photo.shape, ips * 0.055)
                            refpatch = cut(ref, box)
                            candidate = cut(pic, box)
                            values[region] = dict(
                                box=box, **networks.compare(refpatch, candidate)
                            )
                            if region == "cheeks_nose_under_eye":
                                # Robust cheek pigment, localized to the two malar landmarks.
                                def cheek(im):
                                    pts = [marks[50], marks[280]]
                                    samples = np.concatenate(
                                        [
                                            cut(
                                                im,
                                                crop_bounds([p], im.shape, ips * 0.065),
                                            ).reshape(-1, 3)
                                            for p in pts
                                        ]
                                    )
                                    return np.median(samples, axis=0)

                                a, b = cheek(ref), cheek(pic)
                                values[region].update(
                                    reference_rgb=a.tolist(),
                                    render_rgb=b.tolist(),
                                    color_error=float(np.linalg.norm(a - b)),
                                )
                        regions[label] = values

                    regions_for(photo, lm, "pack")
                    if view == "front":
                        orig, om, affine = aligned_original(
                            source, base_marks, lm, photo.shape[:2]
                        )
                        regions_for(orig, om, "original")
                        landmarks["original_native"] = base_marks
                        landmarks["original_aligned"] = om
                        row["original_to_front"] = affine.tolist()
                        row["jaw_vs_original"] = line_distance(om[JAW], rc[JAW])
                        panel = pic.copy()
                        panel[:, : int(lm[1, 0])] = orig[:, : int(lm[1, 0])]
                        Image.fromarray(panel).save(out / "original-split.png")
                        Image.fromarray(
                            np.minimum(abs(orig.astype(int) - pic) * 4, 255).astype(
                                "u1"
                            )
                        ).save(out / "original-diff-4x.png")
                    row["regions"] = regions
                    first = hairline(target, lm[[468, 473]])
                    second = hairline(matte, lm[[468, 473]])
                    if len(first) < 2 or len(second) < 2:
                        raise ValueError("Hairline unavailable in " + view)
                    row["hairline"] = line_distance(first, second)
                    lines(first, second)
            for p in obs["patches"]:
                draw.rectangle(p["box"], outline="white")
            proof.save(out / (view + "-measurements.png"))
            report["views"][view] = row
        if set(embeds) != set(FRONTAL):
            raise ValueError("Incomplete face identity observations")
        report["source_identity_controls"] = {
            v: float(e @ origin) for v, e in embeds.items()
        }
        report["reference_identity_floor"] = min(
            report["source_identity_controls"].values()
        )
        # A face-only phase retains the old scalp. The right three-quarter
        # photographic face can itself fail the whole-portrait threshold under
        # that constraint. Keep the final full-head threshold independent.
        if face_controls:
            report["frozen_surroundings_controls"] = face_controls
            report["face_identity_floor"] = min(face_controls.values())
        if old and (
            old["models"] != report["models"]
            or old["original_sha256"] != cert
            or any(
                old["views"][v]["photo_sha256"] != s["photo_sha256"]
                for v, s in report["views"].items()
            )
        ):
            raise ValueError(
                "Prior audit used different models or photographic targets"
            )
        for view, row in report["views"].items():
            failures = report["failures"]
            if view in FRONTAL:
                if row["arcface_vs_original"] < report.get(
                    "face_identity_floor", report["reference_identity_floor"]
                ):
                    failures.append(view + " original identity")
                if old:
                    p = old["views"][view]
                    if row["arcface_vs_original"] <= p["arcface_vs_original"]:
                        failures.append(view + " identity improvement")
                    for source_id, regions in row["regions"].items():
                        for region, x in regions.items():
                            prev = p["regions"][source_id][region]
                            if (
                                x["lpips"] >= prev["lpips"]
                                or x["dino_patch_cosine"] <= prev["dino_patch_cosine"]
                            ):
                                failures.append(
                                    f"{view} {source_id} {region} perceptual improvement"
                                )
            if phase == "full":
                hairrow = row["hair"]
                if hairrow["iou"] < 0.85:
                    failures.append(view + " hair IoU")
                if hairrow["exposed_scalp_fraction"] > 0.015:
                    failures.append(view + " exposed scalp")
                if hairrow["render_contrast"] < hairrow["reference_contrast_floor"]:
                    failures.append(view + " strand contrast")
                if old:
                    prev = old["views"][view]
                    if hairrow["gabor_error_deg"] >= prev["hair"]["gabor_error_deg"]:
                        failures.append(view + " flow improvement")
                    for k in ("lpips", "dino_patch_cosine"):
                        sign = 1 if k == "lpips" else -1
                        if (
                            row["hair_perceptual"][k] * sign
                            >= prev["hair_perceptual"][k] * sign
                        ):
                            failures.append(view + " hair " + k)
        report["passed"] = not report["failures"]
        np.savez(out / "landmarks.npz", **landmarks)
        save(out / "audit.json", report)
        return report
    finally:
        networks.close()
