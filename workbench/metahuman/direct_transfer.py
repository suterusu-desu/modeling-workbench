"""Stage a locked character's direct cage materials and publish matched-camera evidence."""

import hashlib
import html
import json
import shutil
from pathlib import Path
from urllib.parse import quote

from PIL import Image

from ..portrait_parity import compare
from .media import dialogue


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare(root, baseline, case, *, private_poses=False):
    """Only share read-only geometry, pose and shader inputs between sibling cases."""
    if (
        root.resolve().parent != baseline.resolve().parent
        or root.resolve() == baseline.resolve()
    ):
        raise ValueError(
            "Direct transfer requires a separate sibling of the approved baseline"
        )
    dna_name = Path(case["dna_name"])
    if (
        dna_name.name != str(dna_name)
        or digest(baseline / dna_name) != case["approved_dna_sha256"]
    ):
        raise ValueError("The baseline DNA differs from the approved digest")
    receipt = json.loads((baseline / "native-replay.json").read_text())
    if receipt["dna_sha256"] != case["approved_dna_sha256"]:
        raise ValueError("Replay belongs to another baseline")
    for folder in ("appearance", "lookdev", "input"):
        if (root / folder).resolve() != root.resolve() / folder:
            raise ValueError("Material outputs must be private to the direct case")
    for name in (
        dna_name,
        "performance.npz",
        "performance.json",
        *(() if private_poses else ("native-replay.json",)),
        "anatomy.json",
        "speech.json",
        dialogue(baseline).name,
        "input/export.json",
        "lookdev/registration.json",
        "lookdev/source-registration.json",
        "appearance/eyeLeft.png",
        "appearance/eyeRight.png",
    ):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.resolve().is_relative_to(root.resolve()):
            raise ValueError("Direct transfer input copy would overwrite a shared file")
        shutil.copyfile(baseline / name, path)
    if private_poses and (root / "poses").resolve() != root.resolve() / "poses":
        raise ValueError("Local rest calibration requires private pose outputs")
    shared = ["ue-dcc-export", "lookdev/ue-graphs"]
    if not private_poses:
        shared.append("poses")
    for name in shared:
        dest = root / name
        source = (baseline / name).resolve(strict=True)
        if not dest.exists():
            dest.symlink_to(source, target_is_directory=True)
        elif dest.resolve() != source:
            raise ValueError(f"Unexpected shared input {name}")
    (root / "appearance/material.json").write_text(
        json.dumps({"transfer": "direct-cage"})
    )


def review(root, case, baseline):
    name = case["review_filename"]
    if Path(name).name != name or not name.endswith(".html"):
        raise ValueError("Expected a local HTML review filename")
    page = root.parent / name

    def read(file):
        return json.loads(file.read_text(encoding="utf-8-sig"))

    replay = read(root / "appearance/native-replay.json")
    floor = (
        root.parent / Path(case["groom_floor"]).name
        if case.get("groom_floor")
        else None
    )
    expected = read((floor or baseline) / "native-replay.json")
    from .recipe import check_replay

    check_replay(replay)
    if len(set(read(root / "poses/poses.json")["maps"])) != 82:
        raise ValueError("Incomplete LOD0 animated map wiring")
    if case.get("feature_fit"):
        local_bake = read(root / "local-bake.json")
        if local_bake["source_dna_sha256"] != expected["dna_sha256"]:
            raise ValueError("Local fit has a different parent DNA")
        expected["dna_sha256"] = local_bake["dna_sha256"]
    if replay != expected or replay["blender_loaded"]:
        raise ValueError("Independent replay differs from the locked baseline")
    pbr = read(root / "lookdev/pbr.json")
    if pbr.get("transfer") != "direct-cage" or set(pbr["maps"]) != {
        "albedo",
        "roughness",
        "normal",
    }:
        raise ValueError("Expected the direct cage maps")
    movies = read(root / "movies.json")
    for stem, fps in (("front", 50), ("three-quarter", 50), ("quarter-speed", 12.5)):
        m = movies[stem]
        if (m["frames"], m["fps"], m["audio"]) != (replay["frames"], fps, True):
            raise ValueError("Incomplete synchronized reel")
    donor = Path(read(root / "lookdev/source-registration.json")["path"])
    donor_hash = digest(donor)
    if donor_hash != read(baseline / "cage-source.json")["sha256"]:
        raise ValueError("The registered donor differs from the baseline cage")
    files = {k: root / "lookdev" / (k + ".png") for k in pbr["maps"]}
    for path in files.values():
        with Image.open(path) as image:
            if image.size != (4096, 4096):
                raise ValueError("Expected 4096-square UV maps")

    def url(path):
        if not path.is_file():
            raise FileNotFoundError(path)
        return quote(path.relative_to(page.parent).as_posix(), safe="/")

    def figure(path, caption):
        u = url(path)
        return f'<figure><a href="{u}"><img src="{u}" loading="lazy" alt="{caption}"></a><figcaption>{caption}</figcaption></figure>'

    def link(path, label):
        return f'<a href="{url(path)}">{html.escape(label)}</a>'

    subject = html.escape(case["character"])
    floor_label = html.escape(case.get("floor_label", "Approved direct floor"))
    content = [
        f"<h1>{subject} · Direct 4K</h1>",
        "<p>Visual sign-off pending. Both heads use the same orthographic camera, lighting and AgX display transform. Open any image at native resolution.</p>",
    ]
    if "autopsy" not in case:
        with Image.open(root / "portraits/source/neutral/front.png") as reference:
            width, height = reference.size
        case = dict(
            case,
            portrait_baseline=str(baseline),
            autopsy={
                "front_crop": [0, 0, width, height],
                "facial_regions": {},
                "protected_regions": {},
                "whiskers": {},
            },
        )
    from .local_parity import autopsy

    parent = Path(case["portrait_baseline"]).name
    direct = root.parent / parent
    measurements = baseline / "identity-measures.json"
    circles = (
        read(measurements).get("image_limbus_circles")
        if measurements.is_file()
        else None
    )
    findings = autopsy(root, direct, case["autopsy"], case.get("feature_fit"), circles)
    folder = root / "autopsy"
    content.append("<h2>Pixel-aligned facial autopsy</h2><div>")
    for file, label in (
        ("cage", "Untouched 4K cage"),
        ("direct", "Direct 4K MetaHuman"),
        ("split", "Center-nose split · cage left"),
        ("diff-4x", "Absolute RGB difference ×4"),
    ):
        content.append(figure(folder / (file + ".png"), label))
    content.append(
        "</div><p>"
        + link(
            folder / "previous-diff-4x.png",
            "Previous direct transfer at the same 4× scale",
        )
        + " · "
        + link(folder / "measurements.json", "Skin controls and whisker contrast")
        + "</p>"
    )
    content.append(
        "<table><tr><th>Region</th><th>Previous mean RGB error</th><th>Current mean RGB error</th></tr>"
    )
    for label, scores in findings["regions"].items():
        content.append(
            f"<tr><td>{html.escape(label)}</td><td>{scores['previous']['mean_abs_rgb']:.2f}</td><td>{scores['current']['mean_abs_rgb']:.2f}</td></tr>"
        )
    content.append("</table>")
    if "seam_median_absolute_mm" in findings:
        seam_error = findings["seam_median_absolute_mm"]
        unchanged = findings["changed_outside_fit"]
        content.append(
            f"<p>Median absolute mouth-seam step across the measured central span: {seam_error['previous']:.2f} mm before and {seam_error['current']:.2f} mm after. Outside the local edit mask, {max(unchanged.values()):,} of {findings['protected_uv_texels']:,} texels changed on the most affected material channel.</p>"
        )
    comparison = direct
    target = root / "portraits/B"
    differences = root / "differences"
    differences.mkdir(exist_ok=True)
    metrics = {}
    for camera in (
        "front",
        "three-quarter",
        "left-profile",
        "eye-front",
        "eye-profile",
        "eye-right",
    ):
        filename = camera + ".png"
        cage = root / "portraits/source/neutral" / filename
        current = target / "neutral" / filename
        previous = comparison / "portraits/B/neutral" / filename
        repeat = comparison / "portraits/source/neutral" / filename
        delta = differences / filename
        values = compare(cage, current, delta)
        prior = compare(cage, previous, differences / ("baseline-" + filename))
        control = compare(cage, repeat, differences / ("repeat-" + filename))
        metrics[camera] = {"direct": values, "baseline": prior, "cage_repeat": control}
        content.extend(
            [
                f"<h2>{camera.replace('-', ' ').title()}</h2><div>",
                figure(cage, "Untouched 4K cage"),
                *([figure(previous, floor_label)] if floor else []),
                figure(
                    current,
                    "Bound facial hair" if floor else "Canonical MetaHuman · Direct 4K",
                ),
                figure(delta, "Absolute RGB difference"),
                "</div>",
                f"<p>Foreground mean absolute RGB error on the 0–255 scale · Direct {255 * values['L1']:.2f} · "
                f"previous {255 * prior['L1']:.2f} · repeated cage {255 * control['L1']:.2f}. "
                + link(previous, "Previous canonical render")
                + "</p>",
            ]
        )
    # The contrast edge can move with limbus reflections even on byte-identical DNA.
    from .identity_review import margins, rgb

    aperture = {}
    for camera, recipe in (
        case.get("identity_measurements", {}).get("margins", {}).items()
    ):
        heights = {}
        for label, portrait, band in (
            ("cage", root / "portraits/source/neutral", "cage"),
            ("baseline", comparison / "portraits/B/neutral", "current"),
            ("direct", target / "neutral", "current"),
        ):
            top, bottom = margins(
                rgb(portrait / (camera + ".png")),
                recipe["x"],
                recipe["bands"].get(band, recipe["bands"]["default"]),
                camera == "eye-profile",
            )
            heights[label] = bottom - top
        aperture[camera] = heights
    if aperture:
        content.append(
            "<h2>Rendered lid opening</h2><p>Absolute aperture-height error against the cage at the calibrated 512-pixel eye cameras.</p><table><tr><th>Camera</th><th>Previous (px)</th><th>Direct (px)</th></tr>"
        )
        for camera, heights in aperture.items():
            content.append(
                f"<tr><td>{html.escape(camera)}</td><td>{abs(heights['baseline'] - heights['cage']):.2f}</td><td>{abs(heights['direct'] - heights['cage']):.2f}</td></tr>"
            )
        content.append("</table>")
    if case.get("feature_fit"):
        motion = read(root / "motion-check.json")
        contacts = read(root / "dialogue-contacts.json")
        orbital = read(root / "orbital-visibility.json")
        visible = contacts["frames_with_new_visible"]
        content.append(
            f"<h2>Motion checks</h2><p>The largest displacement from the original lid-margin path was {max(motion['max_margin_path_difference_mm']):.3f} mm across {motion['margin_samples']} corresponding points and {len(motion['blink_fraction'])} blink positions. {contacts['frames_with_new_pairs']} of {contacts['frames']} performance frames contained a labial triangle pair absent from the corresponding baseline frame. The count includes internal lining. At a 0.02 mm visibility tolerance, a new contact reached the frontal view in {visible['front']} frames and the three-quarter view in {visible['three-quarter']} frames. {contacts['unresolved']} intersection segments could not be localized.</p>"
        )
        for view, count in visible.items():
            if count:
                frame = contacts["peak_visible"][view]
                file = Path("frames") / view / f"{frame:04}.png"
                content.append(
                    "<p>"
                    + html.escape(view.title())
                    + f" · peak new lip contacts at frame {frame} · "
                    + link(comparison / file, "Previous frame")
                    + " · "
                    + link(root / file, "Current frame")
                    + "</p>"
                )
        content.append(
            "<table><tr><th>Pose</th><th>Frontal visible orbital pairs, prior → current</th><th>Three-quarter visible orbital pairs, prior → current</th></tr>"
        )
        for key, label in (
            ("neutral", "Neutral"),
            ("32", "Partial closure"),
            ("40", "Closed"),
        ):
            counts = [
                orbital[k][key]["visible_skin_pairs"] for k in ("baseline", "current")
            ]
            content.append(
                f"<tr><td>{label}</td><td>{counts[0]['front']} → {counts[1]['front']}</td><td>{counts[0]['three-quarter']} → {counts[1]['three-quarter']}</td></tr>"
            )
        content.append("</table>")
    if floor:
        from .hair_trial import gate, verify_skin

        old_groom = case.get("facial_hair", {}).get("previous_groom")
        prior = root.parent / Path(old_groom).name if old_groom else None
        verify_skin(root, floor, prior)
        verdict = gate(root, floor, metrics, case["autopsy"])
        content.insert(
            1,
            "<h2>"
            + html.escape(verdict["status"])
            + "</h2><p>"
            + html.escape(" ".join(verdict["observations"]))
            + "</p>",
        )
        content.append(
            "<h2>Lit whisker contrast</h2><table><tr><th>Macro region</th><th>Cage</th><th>Floor</th><th>Strands</th></tr>"
        )
        for region, values in verdict["microcontrast"].items():
            content.append(
                f"<tr><td>{html.escape(region)}</td><td>{values['cage']:.2f}</td><td>{values['floor']:.2f}</td><td>{values['trial']:.2f}</td></tr>"
            )
        content.append(
            "</table><p>Native-pixel luminance high-pass standard deviation under the matched studio light.</p>"
        )
        polished = "clearance" in verdict["attachment"]
        if polished:
            clearance = verdict["attachment"]["clearance"]
            if prior is None:
                raise ValueError(
                    "The polished trial needs its original groom comparison"
                )
            content.append(
                f"<p>{clearance['retained']} mustache strands clear the {clearance['margin_mm']:.2f} mm upper-lip margin. "
                + link(root / "appearance/vermilion.json", "Posed contour measurements")
                + " · "
                + link(
                    root / "appearance/upper-vermilion-guide.png",
                    "Traced upper lip on the approved floor",
                )
                + "</p>"
            )
        if polished:
            content.append("<h2>Residual ridges with the fibers hidden</h2><div>")
            for camera, label in (
                ("brow-front", "Outer brow"),
                ("beard-front", "Mustache, soul patch and chin"),
            ):
                content.append(
                    figure(
                        root / "portraits/without-fibers/neutral" / (camera + ".png"),
                        label,
                    )
                )
            content.append("</div>")
        content.append("<h2>Hair at native resolution</h2>")
        for label, rel, cage_rel in (
            (
                "Neutral brow",
                "neutral/eye-front",
                "portraits/source/neutral/eye-front.png",
            ),
            (
                "Neutral mustache and chin",
                "neutral/beard-front",
                "filter-probe/cage.png",
            ),
            *(
                [
                    ("Straight brow", "neutral/brow-front", None),
                    ("Oblique brow", "neutral/brow-three-quarter", None),
                    ("Oblique beard", "neutral/beard-three-quarter", None),
                    ("Jaw open", "jaw-open/beard", None),
                    ("Other closed eye", "40/eye-right", None),
                ]
                if polished
                else []
            ),
            ("Closed brow · front", "40/eye-front", None),
            ("Closed brow · profile", "40/eye-profile", None),
            ("Speech", "speech/beard", None),
            ("Wince", "wince/beard", None),
        ):
            content.append("<h3>" + label + "</h3><div>")
            if cage_rel:
                content.append(figure(floor / cage_rel, "Untouched 4K cage"))
            content.extend(
                [
                    figure(floor / "portraits/B" / (rel + ".png"), floor_label),
                    *(
                        [
                            figure(
                                prior / "portraits/B" / (rel + ".png"), "Previous groom"
                            )
                        ]
                        if polished
                        else []
                    ),
                    figure(target / (rel + ".png"), "Bound facial hair"),
                    "</div>",
                ]
            )
        content.append(
            "<p>The cage supplies the neutral reference. The posed pairs share the same DNA performance.</p><p>"
            + link(root / "groom-gate.json", "Per-view comparisons and contrast")
            + " · "
            + link(
                root / "appearance/skin-continuity.json",
                "Saved UV footprint and boundary check",
            )
            + " · "
            + link(
                root / "appearance/attachment.npz",
                "LOD0 affine strand centers and radii",
            )
            + " · "
            + link(
                root / "appearance/strand-export.json",
                "Phase 5 surface binding and LSS streams",
            )
            + " · "
            + link(
                root / "appearance/strand-motion.json",
                "375-frame follicle verification",
            )
            + "</p>"
        )
    inspection = (
        read(root / "inspection.json")
        if (root / "inspection.json").is_file()
        else {"observations": "Pending native-size visual inspection."}
    )
    content.extend(
        [
            "<h2>Visual inspection</h2>",
            "<p>" + html.escape(inspection["observations"]) + "</p>",
        ]
    )
    content.append("<h2>Native-resolution detail</h2><div>")
    for file, caption in (
        ("neutral/brow-front", "Brow"),
        ("neutral/beard-three-quarter", "Jaw and mustache"),
        ("32/eye-front", "Partial closure"),
        ("40/eye-front", "Closed"),
        *(
            [("40/eye-right", "Closed · other eye"), ("jaw-open/beard", "Jaw open")]
            if case.get("feature_fit")
            else []
        ),
        ("speech/beard", "Speech"),
        ("wince/brow", "Wince · brow"),
        ("wince/beard", "Wince · mouth"),
    ):
        content.append(figure(target / (file + ".png"), caption))
    content.append("</div>")
    if case.get("feature_fit"):
        content.append("<h2>Mustache and chin at native resolution</h2><div>")
        for sample, caption in (
            ("cage", "Cage"),
            ("direct", "Direct transfer"),
            ("nearest", "Nearest-texel sampling control"),
        ):
            content.append(figure(root / "filter-probe" / (sample + ".png"), caption))
        content.append(
            "</div><p>"
            + link(root / "filter-probe/cage-pigment.png", "Cage pigment alone")
            + " · "
            + link(root / "filter-probe/direct-pigment.png", "Direct pigment alone")
            + " · "
            + link(
                root / "filter-probe/contrast.json",
                "Native-pixel contrast in each region",
            )
            + "</p>"
        )
    content.append("<h2>Performance</h2>")
    for stem, caption in (
        ("front", "Front · 7.5 s"),
        ("three-quarter", "Three-quarter · 7.5 s"),
        ("quarter-speed", "Paired views · quarter speed"),
        ("blink-macro", "Blink · native eye macro"),
    ):
        content.append(
            f'<figure><video controls preload="metadata" playsinline src="{url(root / (stem + ".mp4"))}"></video><figcaption>{caption}</figcaption></figure>'
        )
    receipt = {
        "donor_sha256": donor_hash,
        "dna_sha256": replay["dna_sha256"],
        "maps_sha256": {key: digest(path) for key, path in files.items()},
        "views": metrics,
        "rendered_aperture_px": aperture,
        "animated_outputs_wired": len(read(root / "poses/poses.json")["maps"]),
        "animated_outputs_active": read(root / "performance.json")["active_maps"],
    }
    audit = root / "direct-parity.json"
    audit.write_text(json.dumps(receipt, indent=2))
    fills = (
        "Hidden upper-lid UVs extend adjacent cage skin. The inner lip and ear canal use the native lining."
        if case.get("feature_fit")
        else "Hidden lid, inner lip and ear-canal regions use matched native material."
    )
    content.append(
        f"<h2>Evidence</h2><p>Standalone OpenRigLogic {html.escape(replay['runtime'])} reproduced the approved output digest across {replay['frames']} frames. The skin uses the cage color, tangent normal and roughness with the native animated WM and CM layers. {fills} {('The trial adds triangle-bound facial hair.' if floor else 'Facial hair and brows come from the cage transfer.')}</p>"
    )
    items = [
        (audit, "Parity measurements"),
        (
            (root if floor or case.get("feature_fit") else baseline)
            / "native-optics.json",
            "Locked DNA gaze and geometric iris coverage",
        ),
        (baseline / "lash-contacts.json", "Locked lash-card contact counts"),
        (root / "performance.json", "Controls and animated maps in the reel"),
        (root / "appearance/native-replay.json", "Standalone replay"),
        (root / "movies.json", "Video and audio verification"),
        (root / case["dna_name"], "Reviewed DNA"),
        *((path, key.title()) for key, path in files.items()),
    ]
    if case.get("feature_fit"):
        items.extend(
            [
                (root / "motion-check.json", "Tracked lid margins and labial contacts"),
                (
                    root / "dialogue-contacts.json",
                    "Labial triangle pairs across all dialogue frames",
                ),
                (root / "visibility.json", "Neutral camera visibility"),
                (root / "limbus-match.json", "Iris and limbal calibration"),
                (root / "orbital-visibility.json", "Orbital contacts by camera"),
                (root / "local-bake.json", "Local rest bake"),
                (root / "sculpt-ue.json", "Committed UE Character sculpt"),
                (root / "filter-probe/contrast.json", "Whisker filtering comparison"),
            ]
        )
    content.append(
        "<p>" + " · ".join(link(path, label) for path, label in items) + "</p>"
    )
    temp = page.with_suffix(".pending.html")
    temp.write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'
        + subject
        + " · Direct 4K review</title><style>body{color:#eee;background:#20201f;font:16px/1.5 system-ui;max-width:1400px;margin:auto;padding:2vw}div{display:flex;gap:12px;flex-wrap:wrap}figure{margin:0 0 1rem;flex:1 1 230px}img,video{width:100%;height:auto}video{max-width:1000px}a{color:#f2c9a1}p{max-width:100ch}</style><main>"
        + "".join(content)
        + "</main></html>",
        encoding="utf8",
    )
    if floor and page.exists():
        archived = page.with_name(floor.name + "-review.html")
        if not archived.exists() and quote(
            floor.name
        ) + "/autopsy/split.png" in page.read_text(encoding="utf-8"):
            shutil.copyfile(page, archived)
    temp.replace(page)
    return str(page)
