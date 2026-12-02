"""Publish native photograph/strand splits, absolute differences, and measured gate receipts."""

import html
import os
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageChops, ImageDraw
from ..tripo_workflow import bakeoff, packs
from ..metahuman.portrait_projection import stromas
from .finalist_studio import VIEWS
from .projection import project


def common_detail(photo, result, mark):
    pup = np.array(mark["pupils"])
    span = np.linalg.norm(np.subtract(mark["pupil_right"], mark["pupil_left"]))
    boxes = []
    for dx, dy in [(-0.66, 0.42), (0.66, 0.42), (0, -0.48)]:
        center = (pup + span * np.array([dx, dy])).round().astype(int)
        r = round(span * 0.075)
        box = (*center - r, *(center + r))
        pair = [np.array(im.crop(box), "f4") for im in (photo, result)]
        row = {"box": list(map(int, box))}
        for key, pix in zip(("photo", "ridge"), pair, strict=True):
            luma = pix @ np.array([0.2126, 0.7152, 0.0722])
            high = luma - cv2.GaussianBlur(luma, (0, 0), 1.8)
            row[key] = dict(
                median_rgb=np.median(pix, axis=(0, 1)).tolist(),
                high_pass_rms=float(np.sqrt(np.mean(high**2))),
            )
        boxes.append(row)
    return boxes


def publish(root):
    root = Path(root)
    cfg = packs.read(root / "case.json")
    floor = Path(cfg["floor"])
    src = Path(cfg["bakeoff"])
    pack = Path(cfg["pack"])
    if packs.sha(floor / "veteran_head.dna") != cfg["dna_sha256"]:
        raise ValueError("Head identity changed")
    d = root / "plates"
    d.mkdir(exist_ok=True)
    new = root / "ridge/studio"
    polish = cfg.get("polish_profile") == "damp-sweep"
    prior = cfg.get("prior_label", "v4" if polish else "v3")
    version = cfg.get("review_label", "V5" if polish else "V4")
    old = Path(cfg["previous"]) / ("ridge/studio" if polish else "artist/studio")
    if cfg.get("rebind_previous"):
        old = root / "prior-matched/studio"
    cams = packs.read(root / "studio-cameras.json")
    marks = packs.read(pack / "normalization.json")["views"]
    lm = np.load(floor / "scan-landmarks.npz")

    def url(p):
        return html.escape(os.path.relpath(p, root).replace(os.sep, "/"), quote=True)

    def link(p, title):
        return f'<a href="{url(p)}">{html.escape(title)}</a>'

    def figure(p, title):
        return f'<figure><a href="{url(p)}"><img loading="lazy" src="{url(p)}" alt="{html.escape(title)}"></a><figcaption>{html.escape(title)}</figcaption></figure>'

    def section(name, images):
        return (
            "<section><h2>"
            + html.escape(name)
            + '</h2><div class="row">'
            + "".join(figure(p, k) for p, k in images)
            + "</div></section>"
        )

    views = []
    macros = []
    metrics = {}
    pairs = {}
    grid = Image.new("RGB", (4 * 300, 40 + len(VIEWS) * 322), "#23272a")
    draw = ImageDraw.Draw(grid)
    for j, label in enumerate(
        (
            "Photograph",
            prior.upper() + " groom",
            version + " strands",
            "Photo | " + version,
        )
    ):
        draw.text((j * 300 + 10, 12), label, fill="white")
    for i, v in enumerate(VIEWS):
        reference_folder = old
        paths = [
            pack / "normalized" / (v + ".png"),
            reference_folder / (v + ".png"),
            new / (v + ".png"),
        ]
        photo, v3, b = [bakeoff.plate(p)[0] for p in paths]
        if b.size != photo.size or b.size != tuple(cams[v]["size"]):
            raise ValueError("Native grid mismatch")
        pairs[v] = (photo, b)
        split = bakeoff.split(photo, b)
        if polish:
            divider = (
                round(marks[v]["after"]["nose_base"][0])
                if v in ("front", "front-left")
                else None
            )
            if divider is not None:
                split = b.copy()
                split.paste(photo.crop((0, 0, divider, photo.height)), (0, 0))
        ps = d / (v + "-split.png")
        split.save(ps)
        diff = ImageChops.difference(photo, b)
        pd = d / (v + "-diff-4x.png")
        diff.point(lambda x: min(255, x * 4)).save(pd)
        for j, im in enumerate((photo, v3, b, split)):
            tile = im.resize((300, 300), Image.Resampling.LANCZOS)
            grid.paste(tile, (j * 300, 40 + i * 322))
        draw.text((8, 341 + i * 322), v, fill="white")
        mask = (
            np.array(
                Image.open(src / "cage/carved/refs" / (v + "_mask.png")).convert("L")
            )
            > 127
        )

        def matte(folder):
            return (
                np.array(Image.open(folder / (v + "-matte.png")).getchannel("A")) >= 128
            )

        current, previous_matte = matte(new), matte(reference_folder)
        prior_key = prior
        met = {}
        interior = cv2.erode(mask.astype("u1"), np.ones((15, 15), "u1")).astype(bool)
        control = root / "ridge/coverage-control"
        if (control / (v + "-matte.png")).is_file():
            for name, m in (("before_underlayer", matte(control)), ("ridge", current)):
                met[name + "_missed_photo_interior_percent"] = float(
                    100 * np.mean(~m[interior])
                )
        for name, m in [(prior_key, previous_matte), ("ridge", current)]:
            met[name + "_hair_iou"] = float((m & mask).sum() / (m | mask).sum())
        met["full_frame_l1_8bit"] = float(np.array(diff).mean())
        if v in ("left", "right"):
            k = "crv_ear_outer_helix_l" if v == "left" else "ear_outer_helix_r"
            polygon = cv2.convexHull(np.rint(project(cams[v], lm[k])).astype("i4"))
            pinna = np.zeros(mask.shape, "u1")
            cv2.fillConvexPoly(pinna, polygon, 1)
            inside = pinna.astype(bool)
            for name, m in [
                ("photo", mask),
                (prior, previous_matte),
                ("ridge", current),
            ]:
                met[name + "_pinna_visible_percent"] = float(100 * np.mean(~m[inside]))
        metrics[v] = met
        views.append(
            section(
                v,
                zip(
                    [*paths, ps, pd],
                    [
                        "Photograph",
                        "Previous",
                        "Ridge groom",
                        "Center split",
                        "4× RGB difference",
                    ],
                    strict=True,
                ),
            )
        )
    grid.save(root / "finalist-grid.jpg", quality=95)
    for name, v, center in [
        ("Eyes and brows", "front", marks["front"]["after"]["pupils"]),
        ("Lips and stubble", "front", marks["front"]["after"]["lip_seam"]),
        ("Forelock and ear", "front-left", marks["front-left"]["after"]["ear_top"]),
        (
            "Part and forehead",
            "front",
            0.56 * np.array(marks["front"]["after"]["crown"])
            + 0.44 * np.array(marks["front"]["after"]["brow"]),
        ),
        ("Back and nape", "back", marks["back"]["after"]["nape"]),
    ]:
        a, b = pairs[v]
        xy = (
            np.rint(np.asarray(center) - 256)
            .astype(int)
            .clip(0, np.array(a.size) - 512)
        )
        box = (*xy, *(xy + 512))
        a, b = a.crop(box), b.crop(box)
        cells = []
        for kind, im in [
            ("photo", a),
            ("ridge", b),
            ("split", bakeoff.split(a, b)),
            ("diff-4x", ImageChops.difference(a, b).point(lambda x: min(255, 4 * x))),
        ]:
            p = d / (name.lower().replace(" ", "-") + "-" + kind + ".png")
            im.save(p)
            cells.append((p, kind))
        macros.append(section(name, cells))
    file = root / "measurements.json"
    skin = common_detail(*pairs["front"], marks["front"]["after"])
    irises = {
        k: stromas(floor, cams["front"], p)
        for k, p in [
            ("photo", pack / "normalized/front.png"),
            (prior, old / "front.png"),
            ("ridge", new / "front.png"),
        ]
    }
    if cfg.get("rebind_previous"):
        previous_floor = Path(packs.read(Path(cfg["previous"]) / "case.json")["floor"])
        prior_camera = packs.read(root / "prior-cameras.json")["front"]
        irises[prior] = stromas(previous_floor, prior_camera, old / "front.png")
    packs.write(
        file,
        dict(
            views=metrics,
            skin=skin,
            stroma_rgb=irises,
            mean_hair_iou={
                k: float(np.mean([v[k + "_hair_iou"] for v in metrics.values()]))
                for k in (prior, "ridge")
            },
            head_sha256=cfg["dna_sha256"],
        ),
    )
    if polish:
        result = packs.read(file)
        regions = {}
        for name, (view, box) in cfg["review_regions"].items():
            row = {"view": view, "box": box}
            for label, folder in [
                ("photo", pack / "normalized"),
                (prior, old),
                ("ridge", new),
            ]:
                im = bakeoff.plate(folder / (view + ".png"))[0].crop(tuple(box))
                luma = np.asarray(im, "f4") @ [0.2126, 0.7152, 0.0722]
                row[label] = dict(
                    luminance=float(np.median(luma)),
                    detail_rms=float(
                        np.std(luma - cv2.GaussianBlur(luma, (0, 0), 1.7))
                    ),
                )
            regions[name] = row
        result["registered_regions"] = regions
        if cfg.get("nape_gap_boxes"):
            from .ribbon_audit import local_polish

            result["local_polish"] = local_polish(root)
        if cfg.get("groom_profile") == "damp-ribbons":
            from .ribbon_audit import silhouette_levels

            result["silhouette_levels"] = silhouette_levels(root)
        for mode in ("control", "substrate"):
            probe = root / ("eye-" + mode) / "studio/front.png"
            if probe.is_file():
                result.setdefault("iris_substrate_probe", {})[mode] = stromas(
                    floor, cams["front"], probe
                )
        result["exterior_contacts"] = packs.read(root / "posed-exterior.json")
        result["scalp"] = packs.read(root / "ridge/groom.json")["renderStrands"]
        packs.write(file, result)
    readout = [
        f"<tr><td>{v}</td><td>{s[prior + '_hair_iou']:.3f}</td><td>{s['ridge_hair_iou']:.3f}</td><td>{s.get('ridge_pinna_visible_percent', 0):.1f}%</td></tr>"
        if "ridge_pinna_visible_percent" in s
        else f"<tr><td>{v}</td><td>{s[prior + '_hair_iou']:.3f}</td><td>{s['ridge_hair_iou']:.3f}</td><td>—</td></tr>"
        for v, s in metrics.items()
    ]
    receipts = [
        ("measurements.json", "Photo measurements"),
        ("fields/registration.json", "Held-out photo alignment"),
        ("facial-hair/groom.json", "Facial LSS readback"),
        ("facial-hair/verification.json", "Facial clearance"),
        ("ridge/clearance.json", "Scalp clearance"),
        ("ridge/groom.json", "Scalp binding"),
        ("ridge/export-check.json", "RTXCR readback"),
        ("ridge/construction.json", "Shell and lock measurements"),
        ("intrinsics/inference.json", "Photo-only intrinsic inference"),
        ("lookdev/transfer.json", "Skin material transfer"),
        ("geom-hair/telemetry.json", "GeomHair CUDA orbit"),
        ("ridge/groom.glb", "Scalp LSS"),
        ("facial-hair/facial-hair.glb", "Facial LSS"),
        ("ridge/ridge-locks.blend", "Editable Geometry Nodes"),
    ]
    if polish:
        receipts = [
            (p, k)
            for p, k in receipts
            if p not in ("intrinsics/inference.json", "geom-hair/telemetry.json")
        ]
        receipts.extend(
            [
                ("lookdev/polish.json", "Localized skin transfer"),
                ("posed-exterior.json", "Five posed lid checks"),
            ]
        )
    if polish and (root / "registration-audit.json").is_file():
        receipts.append(("registration-audit.json", "Photo registration"))
    if (root / "repeatability.json").is_file():
        receipts.append(("repeatability.json", "Independent front render repeat"))
    if cfg.get("lower_face_polish"):
        receipts.extend(
            [
                ("lookdev/lip-material.json", "Lip pigment and lower-lip finish"),
                (
                    "facial-hair/lip-clearance.json",
                    "Full-radius lip and follicle clearance",
                ),
                (
                    "local-polish-measurements.json",
                    "Chin density and nape gap measurements",
                ),
                (
                    "lower-face-gate/lips-and-stubble-split.png",
                    "Pre-scalp lower-face inspection",
                ),
                (
                    "lower-face-gate/lips-and-stubble-diff-4x.png",
                    "Pre-scalp lower-face difference",
                ),
            ]
        )
    profile_strip = root / "lower-face-gate/right-profile-lip-seal.png"
    if profile_strip.is_file():
        receipts.extend(
            [
                (
                    "lower-face-gate/right-profile-lip-seal.png",
                    "Profile mouth: photo, open-lip control and corrected rig"
                    if cfg.get("lip_profile_control")
                    else "Profile mouth: photo and corrected rig",
                ),
                (
                    "lower-face-gate/right-profile-lip-seal.json",
                    "Profile mouth background-pixel check",
                ),
            ]
        )
    face = packs.read(root / "facial-hair/groom.json")
    verification = packs.read(root / "facial-hair/verification.json")
    failed = sum(
        p["contacts"] + p["detached"] + p["vermilion_hits"]
        for g in verification.values()
        for p in g["poses"].values()
    )
    face_table = (
        "<h2>Native facial strands</h2><p>"
        + ", ".join(f"{key} {g['strands']:,}" for key, g in face["groups"].items())
        + f". The five poses recorded {failed} contact, detachment or vermilion failures.</p>"
    )
    eye_table = (
        f"<h2>Rendered iris stroma</h2><table><tr><th>Eye</th><th>Photograph RGB</th><th>{version} RGB</th></tr>"
        + "".join(
            "<tr><td>"
            + role
            + "</td>"
            + "".join(
                "<td>" + ", ".join(str(round(x)) for x in irises[k][role]) + "</td>"
                for k in ("photo", "ridge")
            )
            + "</tr>"
            for role in ("eyeLeft", "eyeRight")
        )
        + "</table>"
    )
    performance = packs.read(floor / "performance-clearance.json")
    packs.write(
        root / "locked-head.json",
        {
            "sha256": cfg["dna_sha256"],
            "native_receipt": str(floor / "performance-clearance.json"),
            "verified_floor_frames": len(performance),
            "maximum_exterior_lid_contacts": max(
                max(frame["exterior_contacts_lr"]) for frame in performance.values()
            ),
            "maximum_active_wrinkles": max(
                frame["active_wrinkles"] for frame in performance.values()
            ),
        },
    )
    receipts.append(("locked-head.json", "Locked head and native clearance"))
    if cfg.get("groom_profile") == "damp-ribbons":
        receipts.extend(
            [
                ("ridge/hierarchy-audit.json", "Retained hero fibres and nape bundles"),
                ("inspection.json", "Native visual inspection"),
                ("verification.json", "Final portrait and motion asset hashes"),
                (
                    os.path.relpath(src / "review.html", root),
                    "Clay sculpt and five-view shell comparison",
                ),
                ("denoising.json", "Fixed-seed hair denoising comparison"),
                ("lookdev/bridge-repair.json", "Nasal bridge pigment repair"),
                ("ridge/clearance.json", "Five-pose scalp clearance"),
            ]
        )
        if (root / "denoise-optix/studio/back.png").is_file():
            macros.append(
                section(
                    "Rear lock detail at native scale",
                    [
                        (
                            root / "denoise-optix/studio/back.png",
                            "OptiX RGB, albedo and normal",
                        ),
                        (
                            root / "denoise-raw/studio/back.png",
                            "Raw Cycles at the same samples and seed",
                        ),
                        (
                            root / "denoise-reference/studio/back.png",
                            "Independent higher-sample raw reference",
                        ),
                    ],
                )
            )
        if (root / "bridge-verified/studio/front.png").is_file():
            macros.append(
                section(
                    "Paired marks at the nasal bridge",
                    [
                        (
                            root / "bridge-probe/studio/Appearance.png",
                            "Original appearance",
                        ),
                        (
                            root / "bridge-probe/studio/Base-Color.png",
                            "Pigment isolation",
                        ),
                        (
                            root / "bridge-verified/studio/front.png",
                            "Repaired appearance",
                        ),
                    ],
                )
            )
    if cfg.get("rebind_previous") or cfg.get("groom_profile") == "damp-ribbons":
        receipts.extend(
            [
                (
                    os.path.relpath(floor / "review.html", root),
                    "Native sculpt and replay",
                ),
                ("prior-cameras.json", "Previous portrait cameras"),
                ("blink/quarter-speed.mp4", "Quarter-speed native blink"),
                ("blink/blink-frames.jpg", "Native blink sequence"),
            ]
        )
    assessment = ""
    if (root / "inspection.json").is_file():
        assessment = "<h2>Visual inspection</h2>" + "".join(
            "<p>" + html.escape(s) + "</p>"
            for s in packs.read(root / "inspection.json")["findings"]
        )
    page = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Veteran · local strand review</title><style>
    *{box-sizing:border-box}body{max-width:1680px;margin:auto;padding:3vw;background:#171a1d;color:#edf0ee;font:16px/1.55 system-ui}h1{font-size:clamp(2rem,4vw,4.1rem);margin-bottom:.25em}h2{font-size:1.4rem;margin:2em 0 .5em}.row{display:flex;gap:.65rem;overflow-x:auto}.row figure{flex:1 0 170px;margin:0}img{width:100%;display:block}figcaption{font-size:.85rem;color:#bdc4c6}p{max-width:85ch}a{color:#bdded1}table{border-collapse:collapse}td,th{padding:.35rem 1rem;text-align:left;border-bottom:1px solid #4a4f52}.receipts{line-height:2}</style>
    <h1>Veteran · local strand review</h1><p>The groom follows the Tripo shell and registered photographic flow. Click any plate for its native pixels. Each center split shows the photograph on the left and the rendered groom on the right. The rendered portraits share registered cameras. The photographs retain their original lighting.</p>
    """
    if not polish:
        page += """<p>Arm A completed the CUDA preprocessing orbit. The released optimizer loads the Neural Haircut strand decoder. Its authors restrict the model to scientific research. Its default HAAR diffusion prior also carries non-commercial terms. No neural strand asset was exported. <a href="https://github.com/Vanessik/NeuralHaircut#license">Neural Haircut terms</a> · <a href="https://github.com/Vanessik/HAAR/blob/master/LICENSE.txt">HAAR terms</a></p>"""
    if polish and (root / "alignment.html").is_file():
        page += '<p><strong><a href="alignment.html">Inspect camera scale and drag the facial wipe</a></strong> · <a href="registration-audit.json">Landmark residuals</a></p>'
    page += (
        assessment
        + figure(root / "finalist-grid.jpg", "Five registered views")
        + f"<h2>Hair silhouette and ear exposure</h2><table><tr><th>View</th><th>{prior.upper()} IoU</th><th>Ridge IoU</th><th>Ridge pinna visible</th></tr>"
        + "".join(readout)
        + "</table><p>Ear exposure measures pixels clear of scalp strands inside the projected outer-helix outline. Beard and sideburns are separate layers.</p>"
        + "".join(views + macros)
        + face_table
        + eye_table
        + (
            section(
                "Rear neck roughness correction",
                [
                    (root / "neck-probe/studio/Appearance.png", "Before"),
                    (root / "neck-verified/studio/Appearance.png", "Corrected"),
                    (
                        root / "neck-probe/studio/Roughness.png",
                        "Original roughness channel",
                    ),
                ],
            )
            if (root / "neck-verified/studio/Appearance.png").is_file()
            else ""
        )
        + '<h2>Measurements and exports</h2><p class="receipts">'
        + " · ".join(link(root / p, k) for p, k in receipts if (root / p).is_file())
        + "</p></html>"
    )
    (root / "review.html").write_text(page, encoding="utf8")
