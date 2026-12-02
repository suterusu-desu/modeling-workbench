"""Read back damp-ribbon identities and compare denoising at matched native pixels."""

from pathlib import Path

import numpy as np
from PIL import Image

from ..tripo_workflow import packs


def verify_release(root):
    """Verify that portraits, motion frames and both LSS encodings use the qualified assets."""
    root = Path(root)
    cfg = packs.read(root / "case.json")
    native = Path(cfg["floor"])
    hashes = {
        "shafts": packs.sha(root / "ridge/qualified.npz"),
        "facial_attachment": packs.sha(root / "facial-hair/attachment.npz"),
        "skin_albedo": packs.sha(root / "lookdev/skin-albedo.png"),
        "dna": packs.sha(native / "veteran_head.dna"),
    }
    source = packs.read(root / "ridge/clearance.json")
    export = packs.read(root / "ridge/export-check.json")
    if (
        not source["passed"]
        or source["shaft_sha256"] != hashes["shafts"]
        or not export["passed"]
        or export["groomSHA256"] != packs.sha(root / "ridge/groom.glb")
    ):
        raise ValueError(
            "The cleared curves and exported LSS do not identify the reviewed groom"
        )
    timing = packs.read(root / "blink/timing.json")
    views = ("front", "left", "right", "front-left", "back")
    frames = range(timing["first"], timing["last"] + 1)
    paths = [(root / "ridge/studio" / (v + ".json"), "neutral", v) for v in views]
    paths += [
        (
            root / "blink" / f"living-blink-{i:04d}" / "front.json",
            f"living-blink-{i:04d}",
            "front",
        )
        for i in frames
    ]
    cams = packs.read(root / "studio-cameras.json")
    for path, pose, view in paths:
        receipt = packs.read(path)
        if (
            any(receipt[k] != v for k, v in hashes.items())
            or receipt["camera"] != cams[view]
            or receipt["pose"] != pose
            or not path.with_suffix(".png").is_file()
        ):
            raise ValueError(f"Stale or missing render at {path}")
    performance = packs.read(native / "performance.json")
    native_replay = packs.read(native / "native-replay.json")
    clearance = packs.read(native / "performance-clearance.json")
    if (
        native_replay["dna_sha256"] != hashes["dna"]
        or performance["dna_sha256"] != hashes["dna"]
        or native_replay["output_sha256"] != performance["output_sha256"]
        or set(clearance) != {str(i) for i in range(native_replay["frames"])}
        or performance["frames"] != native_replay["frames"]
    ):
        raise ValueError("Incomplete or mismatched DNA replay")
    poses = {"neutral", "blink", "jaw-open", "speech", "head-turn-35"}

    def errors(groups, metrics):
        if any(set(row["poses"]) != poses for row in groups.values()):
            raise ValueError("Incomplete five-pose sweep")
        return {
            k: sum(p[k] for row in groups.values() for p in row["poses"].values())
            for k in metrics
        }

    scalp = errors(source["groups"], ("detached", "affected_strands"))
    face = errors(
        packs.read(root / "facial-hair/verification.json"),
        ("detached", "contacts", "vermilion_hits"),
    )
    lid = max(max(frame["exterior_contacts_lr"]) for frame in clearance.values())
    if any([lid, *scalp.values(), *face.values()]):
        raise ValueError("One or more motion clearance gates failed")
    if cfg.get("lower_face_polish"):
        minimum = min(
            row["minimum_root_margin_mm"]
            for group, record in packs.read(
                root / "facial-hair/verification.json"
            ).items()
            if group != "Brows"
            for row in record["poses"].values()
        )
        if packs.read(native / "pass.json").get("inner_lip_profile"):
            geometry = packs.read(native / "reopened-fit-audit.json")
            rendered = packs.read(root / "lower-face-gate/right-profile-lip-seal.json")
            if (
                geometry["dna_sha256"] != hashes["dna"]
                or rendered["dna_sha256"] != hashes["dna"]
                or geometry["profile_lip_seal"]["reopened_background_pixels"]
                or rendered["native_background_pixels_at_half_coverage"]
            ):
                raise ValueError(
                    "The reopened native profile or its render has a visible lip opening"
                )
            face["profile_background_pixels"] = rendered[
                "native_background_pixels_at_half_coverage"
            ]
        if minimum < 0.3:
            raise ValueError("A retained follicle violates the native vermilion margin")
        lip = packs.read(root / "facial-hair/lip-clearance.json")
        if (
            not lip["passed"]
            or lip["dna_sha256"] != hashes["dna"]
            or lip["attachment_sha256"] != hashes["facial_attachment"]
            or set(lip["poses"]) != poses
        ):
            raise ValueError(
                "Missing proximal lip clearance on the reviewed attachments"
            )
        face["minimum_vermilion_root_margin_mm"] = minimum
        face["proximal_lip_contacts"] = sum(
            group["proximal_hits"]
            for row in lip["poses"].values()
            for group in row.values()
        )
        for path, _, _ in paths:
            recipe = packs.read(path)
            if (
                recipe["samples"] != 384
                or recipe["denoised"]
                or recipe["filter_width"] != 0.75
                or set(recipe["scalp_groups"])
                != {"HairMain", "BabyHairFront", "BabyHairBack"}
            ):
                raise ValueError(f"Unexpected strand sampling at {path}")
    result = {
        "asset_sha256": hashes,
        "reviewed_groom_glb_sha256": export["groomSHA256"],
        "portrait_views": list(views),
        "blink_frames": len(frames),
        "riglogic_frames": len(clearance),
        "standalone_output_sha256": native_replay["output_sha256"],
        "peak_exterior_contacts": lid,
        "scalp": scalp,
        "facial_hair": face,
    }
    packs.write(root / "verification.json", result)
    return result


def local_polish(root):
    """Measure the photographed nape opening and the same material band of the chin."""
    root = Path(root)
    cfg = packs.read(root / "case.json")
    previous = Path(cfg["previous"])
    floor = Path(cfg["floor"])
    source = Path(cfg["bakeoff"]) / "cage/carved/refs"
    output = {}
    for view, box in cfg["nape_gap_boxes"].items():
        ref = (
            np.asarray(Image.open(source / (view + "_mask.png")).convert("L").crop(box))
            >= 128
        )
        row = {"box_px": box, "photo_hair_pixels": int(ref.sum())}
        for label, directory in (("previous", previous), ("current", root)):
            mask = (
                np.asarray(
                    Image.open(directory / "ridge/studio" / (view + "-matte.png"))
                    .getchannel("A")
                    .crop(box)
                )
                >= 128
            )
            row[label + "_missed_photo_hair_percent"] = float(100 * np.mean(~mask[ref]))
        output[view] = row
    from .portrait_rebind import surfaces
    from ..strand_binding import transport

    _, va, ta, vb, _ = surfaces(root)
    with (
        np.load(previous / "facial-hair/attachment.npz") as old,
        np.load(root / "facial-hair/attachment.npz") as current,
    ):
        carried = transport(
            old["Goatee"][:, :1], old["Goatee_host"], old["Goatee_bind"], va, vb, ta
        )[:, 0]
        cut = float(np.quantile(carried[:, 2], 0.33))
        initial = int((carried[:, 2] <= cut).sum())
        final = int((current["Goatee"][:, 0, 2] <= cut).sum())
    result = dict(
        nape_photo_coverage=output,
        lower_chin=dict(
            method="Bottom third of the previous goatee roots, transported into the new native rest",
            upper_z_m=cut,
            previous=initial,
            current=final,
            ratio=final / initial,
        ),
        lower_face=packs.read(floor / "reopened-fit-audit.json")["protected_surface"],
    )
    packs.write(root / "local-polish-measurements.json", result)
    return result


def silhouette_levels(root):
    """Measure visible hair edges in fixed photo pixels, including the directional displacement."""
    import cv2

    root = Path(root)
    cfg = packs.read(root / "case.json")
    marks = packs.read(Path(cfg["pack"]) / "normalization.json")["views"]
    cams = packs.read(root / "studio-cameras.json")
    out = {}
    for view, name in (
        ("front", "central_hairline"),
        ("left", "posterior_crown"),
        ("back", "nape"),
    ):
        after = marks[view]["after"]
        width, height = cams[view]["size"]
        if view == "front":
            mid = after["pupils"][0]
            lo, hi = mid - 0.04 * width, mid + 0.04 * width
            top, base = 0.15 * height, after["brow"][1]
        elif view == "left":
            lo, hi = after["ear_top"][0], after["ear_top"][0] + width * 0.13
            top, base = 0, 0.46 * height
        else:
            lo, hi = after["nape"][0] - 0.16 * width, after["nape"][0] + 0.16 * width
            top, base = 0.59 * height, height
        x0, x1, y0, y1 = map(round, (lo, hi, top, base))
        row = {"box": [x0, y0, x1, y1], "image_y_increases": "down"}
        for key, path in (
            ("photo", Path(cfg["bakeoff"]) / "cage/carved/refs" / (view + "_mask.png")),
            (
                "previous",
                Path(cfg["previous"]) / "ridge/studio" / (view + "-matte.png"),
            ),
            ("current", root / "ridge/studio" / (view + "-matte.png")),
        ):
            with Image.open(path) as image:
                mask = (
                    np.asarray(
                        image.convert("L") if key == "photo" else image.getchannel("A")
                    )
                    >= 128
                )
            band = cv2.morphologyEx(
                mask.astype("u1"), cv2.MORPH_OPEN, np.ones((5, 5), "u1")
            )[y0:y1, x0:x1]
            present = band.any(axis=0)
            if not present.any():
                raise ValueError("Empty silhouette at " + name)
            yy = (
                band.argmax(0)
                if view == "left"
                else band.shape[0] - 1 - band[::-1].argmax(0)
            )
            row[key + "_y_px"] = float(np.median(yy[present]) + y0)
        scale = cams[view]["pixel_scale_per_m"] / 1000
        row["change_from_previous_mm"] = (
            row["current_y_px"] - row["previous_y_px"]
        ) / scale
        row["current_minus_photo_mm"] = (
            row["current_y_px"] - row["photo_y_px"]
        ) / scale
        out[name] = row
    return out


def hierarchy(root):
    root = Path(root) / "ridge"
    with (
        np.load(root / "guides.npz") as guides,
        np.load(root / "evaluated.npz") as before,
        np.load(root / "qualified.npz") as kept,
    ):
        # Host, root gauge, tip gauge and lock id survive every clearance adjustment.
        def identities(data):
            return list(
                zip(
                    data["HairMain_host"],
                    data["HairMain_radius"][:, 0],
                    data["HairMain_radius"][:, -1],
                    data["HairMain_lock"],
                    strict=True,
                )
            )

        keys = identities(before)
        if len(keys) != len(set(keys)):
            raise ValueError("Ambiguous original fibre identity")
        surviving = set(identities(kept))
        labels = set(kept["HairMain_lock"].tolist())
        info = {
            "macro_guides": len(guides["points"]),
            "retained_subribbons": len(labels),
            "retained_hero_fibres": sum(
                keys[int(i)] in surviving for i in guides["hero_fibre_indices"]
            ),
            "retained_nape_bundles": len(
                labels.intersection(guides["hook_subribbons"].tolist())
            ),
            "render_sha256": packs.sha(root / "qualified.npz"),
        }
    packs.write(root / "hierarchy-audit.json", info)
    return info


def denoising(root):
    import cv2

    root = Path(root)
    records, frames = {}, {}
    for name in ("raw", "optix", "repeat", "reference"):
        folder = root / ("denoise-" + name) / "studio"
        records[name] = packs.read(folder / "back.json")
        frames[name] = np.asarray(Image.open(folder / "back.png").convert("RGB"), "f4")
    control = records["raw"]
    for name, rec in records.items():
        common = ["camera", "crop", "filter_width"]
        if name != "reference":
            common += ["samples", "seed"]
        if any(rec[k] != control[k] for k in common) or rec["denoised"] != (
            name == "optix"
        ):
            raise ValueError(f"Unmatched hair sampling in {name}")
    if (
        records["reference"]["samples"] <= control["samples"]
        or records["reference"]["seed"] == control["seed"]
    ):
        raise ValueError("Independent higher-sample reference required")
    ref = frames["reference"]

    def detail(rgb):
        lum = rgb @ np.array([0.2126, 0.7152, 0.0722])
        return lum - cv2.GaussianBlur(lum, (0, 0), 1.2)

    reference_detail = detail(ref)
    stats = {}
    for name, im in frames.items():
        hi = detail(im)
        stats[name] = {
            "samples": records[name]["samples"],
            "seed": records[name]["seed"],
            "rgb_mae": float(np.abs(im - ref).mean()),
            "highpass_rms": float(np.std(hi)),
            "highpass_correlation": float(
                np.corrcoef(hi.ravel(), reference_detail.ravel())[0, 1]
            ),
        }
    result = {
        "crop": control["crop"],
        "filter_width": control["filter_width"],
        "against_independent_raw": stats,
        "raw_repeat_max_rgb_levels": int(
            np.abs(frames["raw"] - frames["repeat"]).max()
        ),
    }
    packs.write(root / "denoising.json", result)
    return result
