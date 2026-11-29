"""Native-pixel technical gate comparing measured volume and editable profile lofts."""

import html
import itertools
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from ..strand_binding import unit
from .edits import read_state, spline_samples
from .envelopes import loft
from .geometry import FIT_VIEWS, HOLDOUT_VIEWS, digest
from .projection import Mesh, crop_box, load_field, project, read_json


def studio_camera(xyz, toward, size=640):
    d = unit(np.array(toward, dtype=float))
    a = np.array([0, 1.0, 0]) if abs(d[2]) > 0.98 else unit(np.cross([0, 0, 1], d))
    b = -unit(np.cross(d, a))
    basis = np.array([a, b])
    uv = xyz @ basis.T
    low, high = uv.min(0), uv.max(0)
    scale = size * 0.83 / max(high - low)
    return {
        "projection": np.column_stack(
            (basis * scale, size / 2 - (low + high) * scale / 2)
        ).tolist(),
        "toward_camera": d.tolist(),
        "size": [size, size],
    }


def panel(path, images, names):
    w, h = images[0].size
    sheet = Image.new("RGB", (w * len(images), h + 28), (22, 26, 30))
    draw = ImageDraw.Draw(sheet)
    for i, (im, name) in enumerate(zip(images, names)):
        sheet.paste(im, (i * w, 28))
        draw.text((i * w + 4, 7), name, fill="white")
    sheet.save(path)


def color(image, mask, colors, alpha=1.0):
    out = np.asarray(image, dtype=float).copy()
    out[mask] = (1 - alpha) * out[mask] + alpha * colors
    return Image.fromarray(np.uint8(np.clip(out, 0, 255)))


def iou(a, b, outside=0):
    union = (a | b).sum() + outside
    return float((a & b).sum() / union) if union else None


def draw_wires(im, locks, cam, box, depth, colors):
    draw = ImageDraw.Draw(im)
    h, w = depth.shape
    toward = np.asarray(cam["toward_camera"])
    for lock in locks:
        p = spline_samples(lock)
        xy = project(cam, p) - box[:2]
        for j, (a, b) in enumerate(itertools.pairwise(xy)):
            c = (a + b) / 2
            x, y = np.rint(c).astype(int)
            z = (p[j] + p[j + 1]) @ toward / 2
            if 0 <= x < w and 0 <= y < h and z >= depth[y, x] - 0.001:
                draw.line(
                    [tuple(a), tuple(b)],
                    fill=tuple(colors[lock["lock_id"]]),
                    width=max(1, round(w / 520)),
                )
    return im


def shaded(mesh, ids, visible, cam, colors):
    tri = mesh.xyz[mesh.tri[ids[visible]]]
    n = unit(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]))
    light = unit(np.asarray(cam["toward_camera"]) + [0.12, -0.23, 0.52])
    return colors * (0.54 + 0.46 * np.abs(n @ light))[:, None]


def falsecolors(path, hair, head, locks, labels, lut, camera):
    cam = studio_camera(hair.xyz, camera["toward_camera"], 700)
    box = crop_box(cam, hair.xyz)
    ids, z = hair.raster(cam, box)
    skin, sz = head.raster(cam, box)
    mask = (ids >= 0) & (z >= sz)
    visible = skin >= 0
    base = Image.new("RGB", (box[2] - box[0], box[3] - box[1]), (47, 50, 53))
    base = color(
        base, visible, shaded(head, skin, visible, cam, np.array([150, 148, 143]))
    )
    show = color(base, mask, shaded(hair, ids, mask, cam, lut[labels[ids[mask]]]))
    clear = draw_wires(
        show.copy(),
        locks,
        cam,
        box,
        sz,
        {l["lock_id"]: [18, 19, 21] for l in locks},
    )
    panel(path, [show, clear], ["Original triangles by lock", "Fitted centerlines"])


def inspect(folder):
    folder = Path(folder)
    spec = read_json(folder / "case.json")
    doc, labels, revision = read_state(folder)
    fit = read_json(folder / "fit-report.json")
    if fit["output_revision"] != revision:
        raise ValueError("Fit receipt predates these guides")
    cams = read_json(folder / "cameras.json") | read_json(
        folder / "cameras-heldout.json"
    )
    g = np.load(folder / "geometry.npz")
    hair = Mesh(g["hair_xyz"], g["hair_tri"])
    head = Mesh(g["xyz"], g["triangles"])
    locks = doc["locks"]
    tubes, tl = loft(locks, np.percentile(hair.xyz, [2, 98], axis=0).mean(0))
    measured, _ = loft(
        [
            {k: v for k, v in lock.items() if k != "profile_clearance_scale"}
            for lock in locks
        ],
        doc["profile_frame"]["origin_m"],
    )
    original = read_json(folder / "locks-original.json")
    initial, _ = loft(original["locks"], original["profile_frame"]["origin_m"])
    palette = {
        l["lock_id"]: np.uint8(np.clip(np.asarray(l["rgba"][:3]) * 255, 0, 255))
        for l in locks
    }
    lut = np.full((max(palette) + 2, 3), 100, np.uint8)
    for key, value in palette.items():
        lut[key] = value
    stats = {}
    for name in (*FIT_VIEWS, *HOLDOUT_VIEWS, "top"):
        label = {"face": "front", "front-left": "three-quarter"}.get(name, name)
        cam = cams[name] if name != "top" else studio_camera(hair.xyz, [0, 0, 1])
        field = None if name == "top" else load_field(folder, name, cam, hair, head)
        box = crop_box(cam, hair.xyz)
        x0, y0, x1, y1 = box
        if field:
            photo = Image.open(spec["references"][name]).convert("RGB").crop(tuple(box))
            h_ids, hz = field.hair_ids, field.hair_depth
            s_ids, sz = field.head_ids, field.head_depth
        else:
            photo = Image.new("RGB", (x1 - x0, y1 - y0), (39, 44, 49))
            h_ids, hz = hair.raster(cam, box)
            s_ids, sz = head.raster(cam, box)
        t_ids, tz = tubes.raster(cam, box)
        raw_ids, raw_depth = measured.raster(cam, box)
        pre_ids, pre_depth = initial.raster(cam, box)
        hv = (h_ids >= 0) & (hz >= sz)
        tv = (t_ids >= 0) & (tz >= sz)
        base = Image.new("RGB", photo.size, (51, 55, 58))
        face = s_ids >= 0
        if face.any():
            tri = head.xyz[head.tri[s_ids[face]]]
            n = unit(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]))
            val = np.abs(n @ cam["toward_camera"]) * 86 + 70
            base = color(base, face, np.repeat(val[:, None], 3, axis=1))
        if name in (*FIT_VIEWS, "front-left", "top"):
            falsecolors(
                folder / f"locks-falsecolor-{label}.png",
                hair,
                head,
                locks,
                labels,
                lut,
                cam,
            )
        if field is None:
            continue
        vol = color(photo, hv, np.array([25, 184, 182]), 0.38)
        if name in FIT_VIEWS:
            panel(
                folder / f"tripo-volume-overlay-{label}.png",
                [
                    photo,
                    color(
                        base, hv, shaded(hair, h_ids, hv, cam, np.array([105, 100, 93]))
                    ),
                    vol,
                ],
                ["Reference", "Registered scan", "Silhouette overlay"],
            )
        tubes_view = color(photo, tv, lut[tl[t_ids[tv]]], 0.60)
        wires = draw_wires(photo.copy(), locks, cam, box, sz, palette)
        mask = field.mask
        diff = np.zeros((*mask.shape, 3), np.uint8)
        diff[mask & tv] = [145, 147, 150]
        diff[mask & ~tv] = [244, 153, 56]
        diff[tv & ~mask] = [60, 176, 235]
        tag = {"front-left": "heldout-three-quarter"}.get(name, label)
        panel(
            folder / f"wires-overlay-{tag}.png",
            [photo, tubes_view, wires, Image.fromarray(diff)],
            ["Reference", "Fitted profiles", "Fitted wires", "Mask difference"],
        )
        # Count the entire annotated photo mask, including any missing locks beyond the crop.
        full_mask = (
            np.asarray(Image.open(folder / "refs" / (name + "_mask.png")).convert("L"))
            >= 128
        )
        extra = int(full_mask.sum() - mask.sum())

        errors = []
        for lock in locks:
            err, w, _, _ = field.sample(np.asarray(lock["points_m"]))
            errors.extend(np.degrees(err[w > 0.12]).tolist())
        stats[name] = {
            "set": "fit" if name in FIT_VIEWS else "held-out",
            "source_volume_iou": iou(mask, hv, extra),
            "lock_tube_iou": iou(mask, tv, extra),
            "original_profile_iou": iou(
                mask, (pre_ids >= 0) & (pre_depth >= sz), extra
            ),
            "unseated_profile_iou": iou(
                mask, (raw_ids >= 0) & (raw_depth >= sz), extra
            ),
            "median_orientation_error_deg": float(np.median(errors))
            if errors
            else None,
            "visible_orientation_samples": len(errors),
            "native_crop_xyxy": list(map(int, box)),
            "photo_mask_pixels": int(full_mask.sum()),
        }
    from .wisps import verify_wisps

    verify_wisps(folder)
    registration = read_json(folder / "geometry-registration.json")
    source_hashes = registration["source"]["inputs"]
    for key, h in source_hashes.items():
        if digest(spec[key]) != h:
            raise ValueError(f"Registered input {key} changed during authoring")
    for view, hashes in fit["inputs"]["fields"].items():
        suffixes = ("_mask.png", "_orientation.npy", "_confidence.npy")
        if hashes != [digest(folder / "refs" / (view + s)) for s in suffixes]:
            raise ValueError(f"Training field changed after fit: {view}")
    import tempfile

    from ..strand_clearance import Probe
    from .fitting import qualify

    spline_counts = {}
    probe = Probe(Path(tempfile.gettempdir()) / "workbench-clearance")
    for count in sorted({len(lock["points_m"]) for lock in locks}):
        group = [lock for lock in locks if len(lock["points_m"]) == count]
        _, numbers = qualify(
            probe,
            np.array([spline_samples(lock) for lock in group]),
            np.array([lock["_HOST"] for lock in group]),
            head.xyz.astype(float),
            head.tri,
        )
        for key, value in numbers.items():
            spline_counts[key] = spline_counts.get(key, 0) + value
    report = {
        "lock_count": len(locks),
        "manifest_revision": revision,
        "evaluated_blender_splines": spline_counts,
        "verified_source_hashes": source_hashes,
        "measured_profile_envelopes": fit["macro_profile_clearance"],
        "assigned_faces": int((labels >= 0).sum()),
        "source_faces": len(labels),
        "roles": {
            r: sum(l["role"] == r for l in locks)
            for r in sorted({l["role"] for l in locks})
        },
        "views": stats,
        "clearance": fit["clearance"],
        "max_root_error_mm": fit["max_root_error_mm"],
        "detached_roots": fit["detached_roots"],
        "scope": "Neutral fitted guide cores. Macro lofts express measured full transverse spans. No final strands synthesized.",
    }
    report["verified_artifacts"] = gate_files(folder, revision)
    if read_state(folder)[2] != revision:
        raise ValueError(
            "Guides changed during inspection; refit and rebuild the review"
        )
    (folder / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    publish(folder, report)
    return {"review": str(folder / "review.html"), "metrics": report}


def gate_files(folder, revision):
    names = {
        "locks.blend",
        "locks-original.blend",
        "locks-original.json",
        "hairline-density-uv.png",
        "hairline_density.png",
        "parting.json",
        "appearance-calibration.json",
        "appearance-swatch.png",
    }
    for pattern, views in (
        ("tripo-volume-overlay", ("front", "left", "right", "back")),
        ("ref-orientation", ("front", "left", "right", "back")),
        ("hairline-overlay", ("front", "three-quarter", "left", "right", "back")),
        (
            "locks-falsecolor",
            ("front", "three-quarter", "left", "right", "back", "top"),
        ),
        (
            "wires-overlay",
            (
                "front",
                "left",
                "right",
                "back",
                "heldout-three-quarter",
                "front-right",
                "back-three-quarter",
            ),
        ),
    ):
        names.update(pattern + "-" + v + ".png" for v in views)
    for name in sorted(names):
        path = folder / name
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Incomplete Gate 1 inspection: missing {name}")
        if path.suffix == ".png":
            with Image.open(path) as image:
                image.verify()
    proof = read_json(folder / "blender-roundtrip.json")
    if not proof["passed"] or proof["original_revision"] != revision:
        raise ValueError("Native verification belongs to a different manifest")
    return sorted(names)


def publish(folder, metrics):
    esc = html.escape
    assessment = ""
    note = folder / "visual-review.json"
    if note.exists():
        qa = read_json(note)
        if qa.get("manifest_revision") == metrics["manifest_revision"]:
            assessment = (
                "<section><h2>Visual findings</h2><ul>"
                + "".join(
                    "<li>" + esc(str(item)) + "</li>" for item in qa["observations"]
                )
                + "</ul></section>"
            )
    blocks = []
    for title, pattern in (
        ("Frontal cheek contour split", "section-study/section-compare-face-crop.png"),
        ("Original volume registration", "tripo-volume-overlay-*.png"),
        ("Hairline, sideburns and parting", "hairline-*.png"),
        ("Reference orientation", "ref-orientation-*.png"),
        ("Face assignment and guides", "locks-falsecolor-*.png"),
        ("Profile silhouette and wire fit", "wires-overlay-*.png"),
        ("Parting measured on the original portrait", "parting-trace-front.png"),
        ("Traced face-framing wisps", "wisp-traces-*.png"),
        ("Segmentation controls", "decomposition-options.png"),
        ("Hair material", "*swatch*.png"),
    ):
        tiles = []
        for path in sorted(folder.glob(pattern)):
            name = esc(path.relative_to(folder).as_posix())
            tiles.append(
                f'<figure><a href="{name}"><img loading="lazy" src="{name}" alt="{name}"></a><figcaption>{name}</figcaption></figure>'
            )
        blocks.append(f"<section><h2>{title}</h2>{''.join(tiles)}</section>")
    rows = []
    for name, v in metrics["views"].items():
        deg = v["median_orientation_error_deg"]
        rows.append(
            f"<tr><td>{name}</td><td>{v['set']}</td><td>{v['source_volume_iou']:.3f}</td><td>{v['original_profile_iou']:.3f}</td><td>{v['lock_tube_iou']:.3f}</td><td>{round(deg, 1) if deg is not None else '—'}</td><td>{v['visible_orientation_samples']}</td></tr>"
        )
    links = " · ".join(
        f'<a href="{esc(p.name)}">{esc(p.name)}</a>'
        for p in sorted(folder.glob("*.json"))
        if p.name != "case.json"
    )
    text = f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Hair authoring · Gate 1</title><style>
    body{{background:#171a1b;color:#e5e6e3;font:16px/1.55 system-ui;margin:auto;max-width:1300px;padding:28px}} a{{color:#8dd5d3}} h1,h2{{line-height:1.15}} section{{border-top:1px solid #495052;padding:18px 0}} figure{{margin:12px 0}} img{{max-width:100%;height:auto;display:block}} figcaption,th,td{{font-size:14px}} td,th{{padding:4px 12px;text-align:left}} .scroll{{overflow:auto}}</style>
    <h1>Macro locks and flow · Gate 1</h1><p>{metrics["lock_count"]} guides · {metrics["assigned_faces"]:,} assigned source triangles · {metrics["detached_roots"]} detached roots. <a href="locks.blend">Fitted Blender scene</a> · <a href="locks-original.blend">Original decomposition</a></p>
    <p>Compare the original volume with the measured profiles in the same photo grid. Orange marks reference-only hair, blue marks profile-only hair and gray marks agreement. Open an image for native pixels. The three held-out photos enter after fitting. Camera calibration details are recorded per view. Their native head crops contain fewer pixels than the face portrait. The validation registrations use exposed cheek and jaw skin; the fit receipt records the four training fields.</p>
    <div class="scroll"><table><tr><th>Photo</th><th>Set</th><th>Volume IoU</th><th>Initial profile IoU</th><th>Fitted profile IoU</th><th>Median flow error °</th><th>Samples</th></tr>{"".join(rows)}</table></div>
    <p>Clearance counts across Skull, ears and neck · {esc(str(metrics["clearance"]))}. After local profile seating, {metrics["measured_profile_envelopes"]["crossings_after"]} tested surface edges cross the head. Maximum binding reconstruction error {metrics["max_root_error_mm"]:.6g} mm.</p>
    {assessment}{"".join(blocks)}<section><h2>Measurements and editable data</h2><p>{links}</p></section></html>"""
    (folder / "review.html").write_text(text, encoding="utf8")
