"""Native-scale photographic witnesses and numerical gates for one patch proof."""

import html
import json
from pathlib import Path
import cv2
import numpy as np
from ..strand_lss import json_file
from ..trials import fingerprint


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load(path, flags=cv2.IMREAD_UNCHANGED):
    image = cv2.imread(str(path), flags)
    if image is None:
        raise FileNotFoundError(path)
    return image


def rgba_over_gray(im):
    a = im[:, :, 3:4].astype(float) / 255.0
    return np.round(im[:, :, :3] * a + 202 * (1 - a)).astype("u1")


def compare(photo, opacity):
    hit = opacity >= 0.5
    n = int(np.count_nonzero(photo))
    both = int(np.count_nonzero(hit & photo))
    if not n:
        raise ValueError("Empty reference hair mask")
    return dict(
        photo_hair_pixels=n,
        matched_pixels=both,
        missed_pixels=n - both,
        false_positive_pixels=int((hit & ~photo).sum()),
        recall=both / n,
        mean_opacity_over_photo_hair=float(opacity[photo].mean()),
        precision=both / max(1, int(hit.sum())),
        iou=both / max(1, int((hit | photo).sum())),
    )


def strip(path, frames):
    gap = 6
    pad = 8
    h = max(i.shape[0] for _, i in frames)
    out = np.full(
        (h + 31, sum(max(i.shape[1], 120) + gap for _, i in frames) + pad * 2 - gap, 3),
        25,
        "u1",
    )
    x = pad
    for name, image in frames:
        cv2.putText(
            out,
            name,
            (x, 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (225, 226, 226),
            1,
            cv2.LINE_AA,
        )
        out[23 : 23 + image.shape[0], x : x + image.shape[1]] = image
        x += max(image.shape[1], 120) + gap
    cv2.imwrite(str(path), out)


def publish(root):
    from .registration import case

    root = Path(root)
    cfg = case(root)
    plates = root / "plates"
    plates.mkdir(exist_ok=True)
    metrics = {}
    cards = []
    optical = {}
    native = read(root / "native-parity.json")
    standard = read(root / "export-check.json")
    if not standard["passed"] or standard["groomSHA256"] != fingerprint(
        root / "groom.glb"
    ):
        raise ValueError("The universal LSS readback does not describe this export")
    exchange = read(root / "exchange-parity.json")
    geometry = read(root / "geometry-checks.json")
    guides = read(root / "guide-parity.json")
    cycles = read(root / "cycles.json")
    for key, digest in cycles["sources"].items():
        if fingerprint(root / key) != digest:
            raise ValueError("Render source changed since capture: " + key)
    for plate in cycles["plates"]:
        key = plate["patch"] + "-" + plate["stage"] + ".png"
        if fingerprint(root / "renders" / key) != plate["sha256"]:
            raise ValueError("Render changed since capture: " + key)
    if (
        cycles["samples"] != 384
        or cycles["filter_width"] != 0.75
        or cycles["adaptive"]
        or cycles["denoising"]
    ):
        raise ValueError("The proof requires matched raw 384-sample frames")
    for name, p in cfg["patches"].items():
        x, y, r, b = p["box"]
        left, top, right, bottom = p["roi"]
        photo = load(Path(cfg["haired"]) / (p["view"] + ".png"), cv2.IMREAD_COLOR)[
            y:b, x:r
        ]
        target = (
            load(root / "registration" / (p["view"] + "-target.png"), 0)[y:b, x:r] > 0
        )
        raw = {
            s: load(root / "renders" / (name + "-" + s + ".png"))
            for s in ("clay", "sections", "expanded", "settled", "matte")
        }
        if any(a.shape[:2] != photo.shape[:2] for a in raw.values()):
            raise ValueError("Crop/film registration differs")
        images = {s: rgba_over_gray(v) for s, v in raw.items()}
        opacity = raw["matte"][:, :, 3] / 255.0
        repeat = load(root / "renders" / (name + "-repeat.png"))
        sample = np.s_[top - y : bottom - y, left - x : right - x]
        metrics[name] = {
            "view": p["view"],
            "box": p["box"],
            "declared_patch": p["roi"],
            "patch": compare(target[sample], opacity[sample]),
            "surrounding_frame": compare(target, opacity),
            "settled_repeat_max_rgba_levels": int(
                cv2.absdiff(raw["settled"], repeat).max()
            ),
        }
        settlement = np.abs(
            images["settled"].astype(float) - images["expanded"].astype(float)
        )
        metrics[name]["expanded_to_settled_mean_abs_rgb"] = float(settlement.mean())
        match = target & (opacity > 0.87)
        luma = lambda im: cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        optical[name] = {
            k: np.percentile(luma(v)[match], [10, 50, 90, 99]).tolist()
            for k, v in [("photo", photo), ("cycles", images["settled"])]
        }
        photodiff = cv2.absdiff(images["settled"], photo)
        color = (
            np.stack(
                (
                    (opacity >= 0.5) & ~target,
                    (opacity >= 0.5) & target,
                    target & (opacity < 0.5),
                ),
                2,
            ).astype("u1")
            * 255
        )
        cv2.rectangle(
            color,
            (left - x, top - y),
            (right - x - 1, bottom - y - 1),
            (205, 205, 205),
            1,
        )
        strip(
            plates / (name + "-stages.png"),
            list(
                zip(
                    ("Clay", "Fitted sections", "Expanded fibres", "Settled fibres"),
                    (images[s] for s in ("clay", "sections", "expanded", "settled")),
                    strict=True,
                )
            ),
        )
        strip(
            plates / (name + "-macro.png"),
            [
                ("Roll-02", photo),
                ("Settled fibres", images["settled"]),
                (
                    "4x abs RGB diff",
                    np.minimum(255, photodiff.astype(int) * 4).astype("u1"),
                ),
                ("Matte overlap", color),
            ],
        )
        cv2.imwrite(str(plates / (name + "-reference.png")), photo)
        cv2.imwrite(str(plates / (name + "-overlap.png")), color)
        cards.append(
            f'<section><h2>Patch {name} · {("Frontal hairline and part" if name == "A" else "Rear crossing and nape")}</h2><a href="plates/{name}-stages.png"><img src="plates/{name}-stages.png" alt="Clay, fitted sections, expanded fibres and settled fibres"></a><a href="plates/{name}-macro.png"><img src="plates/{name}-macro.png" alt="Photograph, settled fibres, RGB error and matte overlap"></a><p>White box on the overlap plate marks the measured patch. Green is a match, red is missed photograph hair and blue is extra fibre coverage. The surrounding crop includes the ends of neighbouring locks.</p></section>'
        )
    json_file(root / "coverage.json", metrics)
    optics = dict(
        calibration=read(root / "palette.json"),
        native_shader=native["shader_input_parity"],
        exchange=exchange,
        matched_display_luma_p10_p50_p90_p99=optical,
        rtxcr_pixels_measured=False,
    )
    json_file(root / "optical-parity.json", optics)
    coverage = metrics["B"]["patch"]
    wide = metrics["B"]["surrounding_frame"]
    rear = geometry["rear_crossing"]
    planned = sum(3 * len(p["paths"]) for p in cfg["patches"].values())
    populated = guides["groups"]["DampRibbons"]["active_families"]
    diameters = geometry["front_populations"]
    root_ranges = {"baby": (16, 24), "transition": (28, 38), "terminal": (42, 58)}
    bridge = geometry["underpass"]
    checks = dict(
        frontal_distribution=all(
            diameters[key]["count"] > 0
            and lo - 0.001
            <= diameters[key]["root_radius_um"][0]
            <= diameters[key]["root_radius_um"][1]
            <= hi + 0.001
            for key, (lo, hi) in root_ranges.items()
        )
        and diameters["terminal"]["signed_root_mm"][0] >= 5,
        rear_matte=coverage["recall"] >= 0.95
        and coverage["mean_opacity_over_photo_hair"] >= 0.95,
        all_planned_subribbons=populated == planned,
        crossing_order=rear["reversed_or_touching"] == 0,
        complete_guide_coverage=all(
            v["wrong_family_or_unguided"] == 0 for v in guides["groups"].values()
        ),
        root_attachment=all(
            v["root_error_um_max"] < 1.0 for v in guides["groups"].values()
        ),
        scalp_clearance=all(
            not (
                geometry[k]["centerline_segments_crossing"]
                or geometry[k]["swept_radius_contacts_after_root_seat"]
                or geometry[k]["inward_emergences"]
            )
            for k in guides["groups"]
        ),
        hero_curves=60 <= guides["flyaways"] <= 100
        and geometry["Heroes"]["self_or_pair_intersections"] == 0
        and not any(geometry["Heroes"]["interlayer_intersections"].values())
        and geometry["Heroes"]["max_joint_turn_deg"] < 42,
        export_parity=bool(
            native["shader_input_parity"] and exchange["material_table_exact"]
        ),
    )
    polish = ""
    if "previous_proof" in cfg:
        from .comparison import publish_comparison

        comparison = publish_comparison(root, cfg)
        front, back = (comparison["patches"][k] for k in ("A", "B"))
        shapes = comparison["sections"].values()
        levels = {
            k: back[k]["luma_p10_p50_p90_p99"]
            for k in ("photograph", "previous", "polished")
        }
        contrast = {k: v[2] - v[0] for k, v in levels.items()}
        dispatch = read(root / "layer-mattes" / "capture.json")[
            "rendered_wet_class_parity"
        ]
        optics["rendered_wet_class_parity"] = dispatch
        json_file(root / "optical-parity.json", optics)
        gate_regions = ["detail"] + (
            ["upper_part"] if "upper_part" in front["polished"] else []
        )
        checks.update(
            rendered_optical_classes=set(dispatch) == set(cfg["patches"])
            and all(
                v["max_coverage_error"] < 0.012 and min(v["wet_class_pixel_mass"]) > 1
                for v in dispatch.values()
            ),
            distal_taper=all(
                v["distal_width_and_depth_monotone"]
                and max(v["tip_to_shoulder_axes"]) < 0.015
                for v in shapes
            ),
            fair_sections=max(v["max_center_turn_deg"] for v in shapes) < 32,
            fair_settled_curves=max(
                geometry[k]["max_joint_turn_deg"] for k in guides["groups"]
            )
            < 36,
            recessed_undercoat=all(
                back["polished"][k]["visible_canopy_share"] > 0.50
                for k in ("patch", "detail")
            )
            and back["polished"]
            .get("outer_bed", {})
            .get("max_bed_extension_beyond_adjacent_tips_px", 0)
            <= 0,
            right_of_part=all(
                front["polished"][key]["hair_recall"]
                >= front["previous"][key]["hair_recall"]
                and front["polished"][key]["largest_missing_component_px"]
                < front["previous"][key]["largest_missing_component_px"]
                for key in gate_regions
            ),
            rear_optical_contrast=abs(contrast["photograph"] - contrast["polished"])
            < abs(contrast["photograph"] - contrast["previous"]),
            rear_highlights=all(
                abs(levels["polished"][i] - levels["photograph"][i])
                < abs(levels["previous"][i] - levels["photograph"][i])
                for i in (2, 3)
            ),
        )
        polish = "<section><h2>Matched control and refinement</h2><p>Each photographic pixel has one render pixel. Red identifies exposed undercoat, green damp ribbons, and blue heroes. The black areas transmit the camera ray to skin or background.</p>"
        for k, row in comparison["patches"].items():
            old, new = (row[label]["detail"] for label in ("previous", "polished"))
            zone = "Right of the part" if k == "A" else "At the nape tips"
            polish += f"<p>{zone}, damp ribbons and heroes account for {old['visible_canopy_share']:.1%} of visible strand opacity in the control and {new['visible_canopy_share']:.1%} in the refinement.</p>"
            for plate in ("before-after", "visible-layers"):
                link = f"plates/{k}-{plate}.png"
                polish += f'<a href="{link}"><img src="{link}" alt="Patch {k} {plate} at native camera scale"></a>'
        polish += '<p>The saved control routed every native curve through material slot zero. The refinement reads the optical class on each curve inside the Chiang shader. An independent emission pass identifies the three damp classes and reproduces their combined camera coverage.</p><a href="canopy-comparison.json">Layer visibility, capillary taper, and photographic contrast measurements</a> · <a href="layer-mattes/capture.json">Rendered class verification</a></section>'
    records = [
        "two-patch.blend",
        "groom.glb",
        "groom.json",
        "native-sections.npz",
        "case.json",
        "guide-parity.json",
        "geometry-checks.json",
        "coverage.json",
        "optical-parity.json",
    ]
    receipt = dict(
        passed=all(checks.values()),
        checks=checks,
        planned_subribbons=planned,
        populated_subribbons=populated,
        art_review="pending owner inspection",
        sha256={k: fingerprint(root / k) for k in records},
    )
    json_file(root / "gate.json", receipt)
    links = [
        ("Editable Blender scene", "two-patch.blend"),
        ("Bureau LSS", "groom.glb"),
        ("Groom manifest", "groom.json"),
        ("Geometric checks", "geometry-checks.json"),
        ("Guide and settle checks", "guide-parity.json"),
        ("Optical parity", "optical-parity.json"),
        ("Universal LSS readback", "export-check.json"),
        ("Native Blender readback", "native-parity.json"),
        ("Raw Cycles settings and image hashes", "cycles.json"),
        ("Matte measurements", "coverage.json"),
        ("Registration", "registration.json"),
        ("Native section support", "section-audit.json"),
        ("Clay crop ray comparison", "clay-witness.json"),
        ("Gate receipt", "gate.json"),
        ("Dependency provenance", "provenance.json"),
    ]
    links += [
        (k + " RTXCR", "rtxcr/" + k + ".gltf")
        for k in ("Undercoat", "DampRibbons", "Heroes")
    ]
    title = "Two-patch scalp hair proof"
    notes = ""
    if (root / "visual-notes.json").is_file():
        notes = (
            "<section><h2>Visual inspection</h2>"
            + "".join(
                "<p>" + html.escape(line) + "</p>"
                for line in read(root / "visual-notes.json")
            )
            + "</section>"
        )
    body = f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title>
<style>body{{font:16px/1.55 system-ui;background:#17191b;color:#eee;margin:36px auto;padding:0 22px;max-width:1080px}}h1,h2{{line-height:1.2}}a{{color:#a8dade}}img{{display:block;margin:10px 0;max-width:100%;height:auto}}section{{padding:18px 0;border-top:1px solid #484b4c}}p{{max-width:88ch}}li{{margin:5px 0}}</style>
<main><h1>{title}</h1><p>Veteran · Roll-03 LOD0 · Roll-02 photographic reference · Blender {html.escape(native["blender"])} · Warp {guides["warp"]}</p>
<p>The rear patch covers <b>{coverage["recall"]:.2%}</b> of its {coverage["photo_hair_pixels"]:,} photographed hair pixels at 50% strand opacity. Its mean opacity is {coverage["mean_opacity_over_photo_hair"]:.2%}. The wider nape crop has {wide["recall"]:.2%} coverage. The named crossing has {rear["minimum_clearance_mm"]:.2f} mm minimum measured clearance across {rear["common_subpixel_rays"]} shared subpixel rays.</p>
<p>{guides["guide_count"]} simulation guides cover {populated} of {planned} authored sub-ribbons. The third layer includes {guides["flyaways"]} single-arc flyaways and {guides["j_hooks"]} J-hooks. The renders use the locked portrait cameras at one rendered pixel per source pixel, with 384 fixed samples and a 0.75 px filter.</p>
<p>At the rear, the measured median native scalp-to-crest separation is {bridge["median_native_scalp_to_surface_mm"]:.1f} mm. Each rendered ribbon starts on a native scalp triangle and reaches its crest along a continuous bridge. The median bridge arc measures {bridge["median_continuous_root_to_crest_arc_mm"]:.1f} mm. Of its sampled interior points with a clay ray hit, {bridge["percent_hidden_behind_observed_shell"]:.1f}% sit behind the observed shell.</p>
{polish}{"".join(cards)}{notes}<section><h2>Material and geometry readback</h2><p>Blender and both LSS encodings retain the authored optical class for each lock and layer. RTXCR uses effective longitudinal roughness and glTF extras store the authored coat. The optical receipt gives the measured photographic and Cycles luminance. The pixel comparison covers Cycles only.</p><ul>{"".join(f'<li><a href="{url}">{label}</a></li>' for label, url in links)}</ul></section></main></html>"""
    (root / "review.html").write_text(body, encoding="utf8")
    return receipt
