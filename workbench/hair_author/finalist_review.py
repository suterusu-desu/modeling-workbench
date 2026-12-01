"""Publish the photographic comparison and the physical, optical and registration evidence."""

import html
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw
from scipy.spatial import cKDTree

from ..tripo_workflow import bakeoff, packs
from .finalist_studio import VIEWS
from .projection import Mesh


def fraction(a, b):
    return float(np.count_nonzero(a) / np.count_nonzero(b)) if np.any(b) else None


def camera_metrics(root, src, cam, view, mesh, scalp_faces, im, photo):
    target = (
        np.asarray(
            Image.open(src / "cage/carved/refs" / (view + "_mask.png")).convert("L")
        )
        > 127
    )

    def matte(folder):
        return (
            np.asarray(Image.open(folder / (view + "-matte.png")).getchannel("A"))
            >= 128
        )

    current = matte(root / "artist/studio")
    old = matte(root / "control/studio")
    ids, _ = mesh.raster(cam, (0, 0, *cam["size"]))
    scalp = (ids >= 0) & scalp_faces[np.maximum(0, ids)]
    uncovered = scalp & ~current
    coverage = np.array(im)
    coverage[uncovered] = [255, 99, 67]
    Image.fromarray(coverage).save(root / "plates" / (view + "-scalp.png"))
    outline = Image.fromarray(
        np.stack([target, current, target & current], axis=2).astype("u1") * 255
    )
    outline.save(root / "plates" / (view + "-silhouette.png"))
    common = target & current
    return {
        "hair_iou": fraction(common, target | current),
        "control_iou": fraction(target & old, target | old),
        "exposed_scalp_percent": 100 * fraction(uncovered, scalp),
        "visible_scalp_pixels": int(scalp.sum()),
        "exposed_scalp_pixels": int(uncovered.sum()),
        "photo_supported_scalp_pixels": int((scalp & target).sum()),
        "photo_supported_exposed_percent": 100
        * fraction(uncovered & target, scalp & target),
        "mean_rgb_error_common_hair": float(
            np.asarray(ImageChops.difference(im, photo))[common].mean()
        ),
    }


def publish(root):
    root = Path(root)
    cfg = packs.read(root / "case.json")
    src = Path(cfg["bakeoff"])
    floor = Path(cfg["floor"])
    pack = Path(cfg["pack"])
    marks = packs.read(pack / "normalization.json")["views"]
    cameras = packs.read(root / "studio-cameras.json")
    registration = packs.read(root / "camera-audit.json")
    with np.load(floor / "lookdev/surface.npz") as s:
        mesh = Mesh(s["xyz"], s["triangles"])
    # Freeze the evaluated domain to the original donor follicles, independent of the finalist.
    with np.load(src / "artist/seated.npz") as f:
        roots = np.vstack(
            [f[k][:, 0] for k in ("HairMain", "BabyHairFront", "BabyHairBack")]
        )
    scalp = cKDTree(roots).query(mesh.xyz[mesh.tri].mean(1))[0] <= 0.004
    plates = root / "plates"
    plates.mkdir(exist_ok=True)

    def url(p):
        return html.escape(Path(os.path.relpath(p, root)).as_posix(), quote=True)

    def link(p, label):
        if not p.is_file():
            raise FileNotFoundError(p)
        return f'<a href="{url(p)}">{html.escape(label)}</a>'

    def fig(p, label):
        if not p.is_file():
            raise FileNotFoundError(p)
        return f'<figure><a href="{url(p)}"><img loading="lazy" src="{url(p)}" alt="{html.escape(label)}"></a><figcaption>{html.escape(label)}</figcaption></figure>'

    def row(items):
        return '<div class="row">' + "".join(items) + "</div>"

    grid = Image.new("RGB", (4 * 286, len(VIEWS) * 312), "#202428")
    draw = ImageDraw.Draw(grid)
    views = []
    metrics = {}
    pairs = {}
    for y, view in enumerate(VIEWS):
        paths = [
            pack / "normalized" / (view + ".png"),
            root / "artist/studio" / (view + ".png"),
        ]
        photo, im = [bakeoff.plate(p)[0] for p in paths]
        if photo.size != im.size:
            raise ValueError("Pixel grids differ for " + view)
        pairs[view] = (photo, im)
        split = bakeoff.split(photo, im)
        diff = ImageChops.difference(photo, im).point(lambda n: min(255, 4 * n))
        for op, render in [("split", split), ("diff-4x", diff)]:
            p = plates / (view + "-" + op + ".png")
            render.save(p)
            paths.append(p)
        labels = [
            "Photograph",
            "Upgraded artist groom",
            "Center split",
            "4× RGB difference",
        ]
        for x, (i, label) in enumerate(
            zip([photo, im, split, diff], labels, strict=True)
        ):
            grid.paste(
                i.resize((286, 286), Image.Resampling.LANCZOS), (x * 286, y * 312 + 26)
            )
            draw.text((x * 286 + 6, y * 312 + 6), view + " / " + label, fill="white")
        metrics[view] = camera_metrics(
            root, src, cameras[view], view, mesh, scalp, im, photo
        )
        views.append(
            "<h3>"
            + view
            + "</h3>"
            + row([fig(p, l) for p, l in zip(paths, labels, strict=True)])
            + "<p>"
            + " · ".join(
                [
                    link(
                        plates / (view + "-silhouette.png"), "Hair silhouette overlap"
                    ),
                    link(plates / (view + "-scalp.png"), "Exposed scalp overlay"),
                    link(
                        root / "control/studio" / (view + ".png"),
                        "Original artist curves in the same camera and light",
                    ),
                ]
            )
            + "</p>"
        )
    grid.save(root / "finalist-grid.jpg", quality=93)
    centers = [
        ("Eyes and brows", "front", marks["front"]["after"]["pupils"]),
        ("Lips and stubble", "front", marks["front"]["after"]["lip_seam"]),
        (
            "Part and forehead",
            "front",
            0.56 * np.array(marks["front"]["after"]["crown"])
            + 0.44 * np.array(marks["front"]["after"]["brow"]),
        ),
        ("Forelock and ear", "front-left", marks["front-left"]["after"]["ear_top"]),
        ("Back and nape", "back", marks["back"]["after"]["nape"]),
    ]
    macro = []
    for name, v, center in centers:
        a, b = pairs[v]
        lo = (
            np.rint(np.asarray(center) - 256)
            .astype(int)
            .clip(0, np.array(a.size) - 512)
        )
        box = (*lo, *(lo + 512))
        imgs = [a.crop(box), b.crop(box)]
        imgs += [
            bakeoff.split(*imgs),
            ImageChops.difference(*imgs).point(lambda n: min(255, 4 * n)),
        ]
        cells = []
        for k, img in zip(("photo", "artist", "split", "diff"), imgs, strict=True):
            path = plates / (name.lower().replace(" ", "-") + "-" + k + ".png")
            img.save(path)
            cells.append(fig(path, k))
        macro.append("<h3>" + name + "</h3>" + row(cells))
    perf = packs.read(root / "performance-clearance.json")
    sweep = packs.read(root / "exterior-replay.json")
    if perf != packs.read(floor / "performance-clearance.json") or sweep != packs.read(
        floor / "exterior-replay.json"
    ):
        raise ValueError("Reopened eye replay differs from the signed floor")
    signed = packs.read(floor / "owner-release.json")
    if not (
        cfg["dna_sha256"]
        == signed["dna_sha256"]
        == packs.sha(floor / "veteran_head.dna")
    ):
        raise ValueError("The locked DNA changed")
    contacts = sum(sum(rec["exterior_contacts_lr"]) for rec in perf.values())
    check = packs.read(root / "artist/export-check.json")
    albedo_sha = packs.sha(root / "facial-hair/forehead-albedo.png")
    attachment_sha = packs.sha(root / "facial-hair/attachment.npz")
    shafts_sha = packs.read(root / "artist/clearance.json")["shaft_sha256"]
    for view in VIEWS:
        candidate = packs.read(root / "artist/studio" / (view + ".json"))
        stock = packs.read(root / "control/studio" / (view + ".json"))
        if any(
            candidate[key] != stock[key]
            for key in (
                "dna",
                "pose",
                "samples",
                "camera",
                "facial_attachment",
                "suprabrow_albedo",
                "filter_width",
                "exposure",
            )
        ):
            raise ValueError(
                "Unmatched camera, lighting or look development for " + view
            )
        if (
            candidate["shafts"],
            candidate["suprabrow_albedo"],
            candidate["facial_attachment"],
        ) != (shafts_sha, albedo_sha, attachment_sha):
            raise ValueError("Photograph does not reflect the qualified assets")
    legacy_target = (
        np.asarray(
            Image.open(src / "cage/carved/refs/front-left_mask.png").convert("L")
        )
        > 127
    )
    legacy_artist = (
        np.asarray(
            Image.open(root / "legacy/studio/front-left-matte.png").getchannel("A")
        )
        >= 128
    )
    face = packs.read(root / "facial-hair/verification.json")
    current = sum(g["strands"] for k, g in check["groups"].items() if k != "Guides")
    compare = root / "repeat/studio/front.png"
    noise = {}
    for suffix in ("", "-matte"):
        p = root / "artist/studio" / ("front" + suffix + ".png")
        q = compare.with_name("front" + suffix + ".png")
        a = np.asarray(Image.open(p)).astype("i2")
        b = np.asarray(Image.open(q)).astype("i2")
        d = np.abs(a - b)
        noise[suffix or "beauty"] = {
            "max_channel_difference": int(d.max()),
            "mean_abs": float(d.mean()),
            "changed_pixels": int(np.any(d != 0, axis=2).sum()),
        }
    release = {
        "dna_sha256": signed["dna_sha256"],
        "locked_replay_frames": len(perf),
        "locked_replay_exterior_contacts": contacts,
        "fresh_exterior_sweep_poses": len(sweep),
        "original_37_degree_finalist_iou": fraction(
            legacy_artist & legacy_target, legacy_artist | legacy_target
        ),
        "views": metrics,
        "native_front_repeat": noise,
        "scalp_domain": "First visible native head triangle, centroid within 4 mm of a signed original artist follicle. Exposed at less than 50% rendered strand coverage.",
        "silhouette_pass": all(e["hair_iou"] >= 0.85 for e in metrics.values()),
        "scalp_pass": all(e["exposed_scalp_percent"] <= 1.5 for e in metrics.values()),
    }
    packs.write(root / "measurements.json", release)
    stats = "".join(
        f"<tr><th>{k}</th><td>{m['control_iou']:.3f}</td><td>{m['hair_iou']:.3f}</td><td>{m['exposed_scalp_percent']:.2f}%</td><td>{m['photo_supported_exposed_percent']:.2f}%</td></tr>"
        for k, m in metrics.items()
    )
    poses = row(
        [
            fig(root / "artist" / p / "front.png", p)
            for p in ("head-turn-35", "speech", "blink")
        ]
    )
    receipts = " · ".join(
        link(p, l)
        for p, l in [
            (root / "measurements.json", "Measurements and repeat"),
            (root / "exterior-replay.json", "Reopened 22-pose eye sweep"),
            (root / "performance-clearance.json", "Reopened 375-frame eye replay"),
            (root / "legacy/studio/front-left.png", "Original 37° camera cross-check"),
            (root / "artist/rtxcr/HairMain.gltf", "RTXCR main strands"),
            (root / "artist/clearance.json", "Four-pose shaft audit"),
            (root / "facial-hair/verification.json", "Facial and vermilion clearance"),
            (root / "facial-hair/forehead-repair.json", "Suprabrow UV repair"),
            (root / "facial-hair/forehead-source.png", "Original suprabrow pigment"),
            (root / "facial-hair/forehead-corrected.png", "Repaired suprabrow pigment"),
            (root / "facial-hair/facial-hair.glb", "Facial LSS"),
            (root / "facial-hair/attachment.npz", "Native facial attachment"),
            (root / "artist/export-check.json", "Bureau and RTXCR readback"),
            (root / "artist/groom.glb", "Bound LSS groom"),
            (
                root / "artist/artist-locks.blend",
                "Editable clump graph before clearance",
            ),
            (floor / "owner-release.json", "Locked eye release"),
            (floor / "eye-clearance-audit.json", "Native socket lining"),
            (root / "geom-hair/admission.json", "GeomHair spike"),
            (root / "geom-hair/rasterizer-install.log", "Rasterizer wheel result"),
        ]
    )
    note = (
        html.escape(packs.read(root / "inspection.json")["assessment"])
        if (root / "inspection.json").is_file()
        else ""
    )
    style = "body{margin:3vw auto;width:94%;background:#1d2023;color:#efeee9;font:16px/1.5 system-ui}header,p{max-width:88ch}a{color:#a8d9d4}h2{margin-top:2.5rem}.row{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:.6rem}img{width:100%;display:block;background:#ccc}figure{margin:0}th,td{text-align:left;padding:.3rem 1rem .3rem 0}figcaption{font-size:.9rem}@media(max-width:800px){.row{grid-template-columns:repeat(2,1fr)}}"
    doc = f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Veteran • artist groom finalist</title><style>{style}</style><header><h1>Veteran / artist groom finalist</h1><p>{note}</p><p>{link(root / "finalist-grid.jpg", "Open the five-view contact sheet")}</p></header>
<h2>Photographic fit</h2><table><tr><th>View</th><th>Original artist IoU</th><th>Finalist IoU</th><th>Exposed scalp</th><th>Exposure inside photographed hair</th></tr>{stats}</table>
<p>The target is 0.850 IoU and at most 1.50% exposed scalp in each view. The red and green silhouette overlays identify photograph-only and groom-only pixels. White indicates agreement. The scalp overlays highlight visible donor follicle territory with less than half-pixel hair coverage.</p>
<p>The photograph retains its original light. Both artist renders use the same soft key, rim, optical parameters and registered camera. Ten facial landmarks set the front-left camera. Eight independent facial landmarks improved from {registration["before_median_px"]:.1f} to {registration["after_median_px"]:.1f} px median reprojection error. {link(root / "camera-audit.json", "Camera registration")}</p>
{"".join(views)}<h2>Native 512 px crops</h2>{"".join(macro)}<h2>Posed groom</h2>{poses}
<p>{current:,} scalp fibres were retained. The shaft check covers neutral, head turn, speech and blink. Reopening the locked DNA reproduced {contacts} exterior lid contacts across {len(perf)} performance frames and the separate {len(sweep)}-pose sweep. The facial bristles have 90–110 µm root diameters. Strand counts are {", ".join(f"{k} {f['retained']:,}" for k, f in face.items())}.</p>
<h2>GeomHair</h2><p>The replacement Chamfer operator ran on the RTX 5080. The next stage requires the native PyTorch3D mesh rasterizer. The compatible wheel lookup returned no build. This arm produced no strands.</p><p>{receipts}</p></html>"""
    (root / "review.html").write_text(doc, encoding="utf8")
    return release
