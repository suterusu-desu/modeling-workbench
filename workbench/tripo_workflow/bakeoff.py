"""Compare untouched provider PBR and clay renders with the original photographs."""

import html
import itertools
import os
import tempfile
import textwrap
from pathlib import Path

import numpy as np
from filelock import FileLock
from PIL import Image, ImageChops, ImageDraw, ImageFont

from .. import blender, workspace
from . import packs
from .ingest import AREA, TAGS, key

VIEWS = ("front", "three-quarter", "left-profile", "right-profile", "back")
PHOTO = dict(zip(VIEWS, ("front", "front-left", "left", "right", "back"), strict=True))


def mapping(root, value):
    if value is None:
        return {}
    if isinstance(value, dict):
        return value
    return packs.read(workspace.local(root, value))


def photos(root, slot, references):
    spec = packs.read(packs.pack(root, slot) / "pack.json")
    if "design" in spec and not references:
        native = packs.raw_inputs(root, slot)
        return {view: native[name] for view, name in PHOTO.items() if name in native}
    ident = spec["original_turnaround"]
    paths = {}
    for view, name in PHOTO.items():
        if references:
            if view not in references:
                continue
            path = workspace.local(root, references[view])
            folder = packs.original_folder(root, ident)
            if path.parent != folder or path.suffix != ".png":
                raise ValueError(
                    "Raw bake-off photo must come from the pinned original turnaround"
                )
            path = packs.original(root, ident, path.stem)
        else:
            source = "face" if name == "front" and slot.startswith("head-") else name
            path = packs.original_folder(root, ident) / (source + ".png")
            if not path.is_file():
                continue
            path = packs.original(root, ident, source)
        pin = spec["originals"].get(path.stem)
        if pin is not None and packs.sha(path) != pin:
            raise ValueError("Pinned original photograph changed")
        paths[view] = path
    if set(references) - set(VIEWS):
        raise ValueError("Unknown reference camera")
    return paths


def raw_photo(root, record, settings, resolution, samples, cache, *, camera_angles=None):
    raw = workspace.local(root, record["source"])
    if packs.sha(raw) != record["sha256"]:
        raise ValueError("Stored raw candidate changed")
    spec = {
        "source_sha256": record["sha256"],
        "calibration": settings,
        "resolution": resolution,
        "samples": samples,
        "renderer": packs.sha(Path(__file__).with_name("native_raw.py")),
        "blender": blender.executable(),
    }
    views = VIEWS
    if camera_angles is not None:
        allowed = {"front", "front-left", "front-right", "left", "right", "back"}
        if not camera_angles or set(camera_angles) - allowed:
            raise ValueError("Unknown photo camera names")
        for angles in camera_angles.values():
            if len(angles) != 2 or not np.isfinite(angles).all() or abs(angles[1]) >= 90:
                raise ValueError("Expected finite yaw and nonpolar pitch")
        spec["camera_angles"] = {k: list(v) for k, v in camera_angles.items()}
        views = tuple(camera_angles)
    stamp = key(spec)
    dst = cache / stamp
    names = {f"{v}-{m}.png" for v in views for m in ("overcast", "clay")}
    if (dst / "photography.json").is_file():
        doc = packs.read(dst / "photography.json")
        if (
            doc["request"] == spec
            and set(doc["images"]) == names
            and all(packs.sha(dst / name) == val for name, val in doc["images"].items())
        ):
            return dst, doc
        raise ValueError("Cached comparison photography differs from its receipt")
    with tempfile.TemporaryDirectory(dir=cache, prefix=".photo-") as tmp:
        stage = Path(tmp) / "output"
        stage.mkdir()
        from ..trials import run_native

        config = Path(tmp) / "request.json"
        packs.write(
            config,
            {
                "source": str(raw),
                "output": str(stage),
                "tripo_raw": "photograph",
                "calibration": settings,
                "resolution": resolution,
                "samples": samples,
                **({"camera_angles": spec["camera_angles"]} if camera_angles is not None else {}),
            },
        )
        run_native(
            None,
            "from pathlib import Path; from workbench.blender import worker; worker(Path(sys.argv[-1]))",
            (config,),
            progress_dir=stage,
            stall_timeout=145,
            timeout=1600,
        )
        receipt = packs.read(Path(tmp) / "result.json")
        images = {
            v + "-" + m + ".png": packs.sha(stage / (v + "-" + m + ".png"))
            for v in views
            for m in ("overcast", "clay")
        }
        if packs.sha(raw) != record["sha256"]:
            raise ValueError("Raw source changed during photography")
        doc = {"request": spec, "images": images, **receipt}
        packs.write(stage / "photography.json", doc)
        stage.rename(dst)
    return dst, doc


def reference_plate(path, slot, crop, resolution):
    from scipy import ndimage

    from ..hair_author.cameras import head_window

    with Image.open(path) as im:
        rgb = im.convert("RGB")
    arr = np.asarray(rgb)
    if slot.startswith("head-"):
        foreground, window = head_window(arr)
    else:
        # Estimate the studio backdrop per scanline; masks remain separately labeled.
        side = max(2, rgb.width // 40)
        bg = np.median(np.concatenate((arr[:, :side], arr[:, -side:]), axis=1), axis=1)
        foreground = np.linalg.norm(arr.astype(float) - bg[:, None], axis=-1) > 24
        window = {"box": [0, 0, rgb.width, rgb.height]}
    if crop is None:
        x0, y0, x1, y1 = window["box"]
        side = max(x1 - x0, y1 - y0)
        x0 = round((x0 + x1 - side) / 2)
        y0 = round((y0 + y1 - side) / 2)
        crop = [x0, y0, x0 + side, y0 + side]
    if (
        len(crop) != 4
        or any(type(v) is not int for v in crop)
        or crop[2] - crop[0] != crop[3] - crop[1]
        or crop[2] <= crop[0]
    ):
        raise ValueError("Reference crop must be a nonempty square [x0,y0,x1,y1]")
    if crop[2] <= 0 or crop[3] <= 0 or crop[0] >= rgb.width or crop[1] >= rgb.height:
        raise ValueError("Reference crop outside the photo")
    # Preserve a neutral pad when a square frame extends past a tight crop.
    canvas = Image.new("RGB", (crop[2] - crop[0], crop[3] - crop[1]), (204, 204, 204))
    canvas.paste(rgb, (-crop[0], -crop[1]))
    mask = Image.fromarray(
        ndimage.binary_fill_holes(foreground).astype("uint8") * 255
    ).crop(tuple(crop))
    return (
        canvas.resize((resolution, resolution), Image.Resampling.LANCZOS),
        mask.resize((resolution, resolution), Image.Resampling.NEAREST),
        crop,
    )


def plate(path):
    with Image.open(path) as source:
        rgba = source.convert("RGBA")
    rgb = Image.new("RGB", rgba.size, (204, 204, 204))
    rgb.paste(rgba, mask=rgba.getchannel("A"))
    return rgb, rgba.getchannel("A").point(lambda x: 255 if x >= 128 else 0)


def split(a, b):
    result = b.copy()
    w, h = a.size
    result.paste(a.crop((0, 0, w // 2, h)), (0, 0))
    return result


def contours(a, b, ma, mb):
    """Both native silhouettes over the same camera image; cyan A, orange B."""
    rgb = Image.blend(a, b, 0.50)
    for image, color in [(ma, (12, 187, 222)), (mb, (252, 119, 28))]:
        x = np.asarray(image) > 127
        from scipy.ndimage import binary_erosion

        edge = x ^ binary_erosion(x, iterations=max(1, a.width // 320))
        rgb.paste(color, mask=Image.fromarray(edge.astype("u1") * 255))
    return rgb


def qualified_pack_plates(root, slot, resolution):
    """Use the exact QA-accepted inputs to measure reconstruction separately from concept drift."""
    from .landmarks import matte

    folder = packs.pack(root, slot)
    qa_file = folder / "qa.json"
    if not qa_file.is_file():
        return {}, {}
    qa = packs.read(qa_file)
    if not qa.get("passed"):
        return {}, {}
    norm_file = folder / "normalization.json"
    if qa["normalization_sha256"] != packs.sha(norm_file):
        raise ValueError("The qualified normalization receipt changed")
    records = packs.read(norm_file)["views"]
    photos = {}
    provenance = {}
    frontal = records["front"]["after"]
    for name, stem in PHOTO.items():
        if stem not in qa["normalized_sha256"]:
            continue
        rec = records[stem]
        file = folder / "normalized" / (stem + ".png")
        if (
            packs.sha(file) != qa["normalized_sha256"][stem]
            or rec["normalized_sha256"] != qa["normalized_sha256"][stem]
        ):
            raise ValueError("The QA-approved source pack changed")
        with Image.open(file) as image:
            rgb = image.convert("RGB")
        _, mask = matte(np.asarray(rgb))
        if slot.startswith("head-") and "chin" in frontal:
            crown = rec["after"]["crown"][1]
            chin = rec["after"].get(
                "chin", [0, crown + frontal["chin"][1] - frontal["crown"][1]]
            )[1]
            side = round((chin - crown) / 0.74)
            y = round(crown - side * 0.07)
            x = round((rgb.width - side) / 2)
        else:
            side = max(rgb.size)
            x = (rgb.width - side) // 2
            y = (rgb.height - side) // 2
        crop = (x, y, x + side, y + side)
        canvas = Image.new("RGB", (side, side), "#cccccc")
        canvas.paste(rgb, (-x, -y))
        photos[name] = (
            canvas.resize((resolution, resolution), Image.Resampling.LANCZOS),
            Image.fromarray(mask)
            .crop(crop)
            .resize((resolution, resolution), Image.Resampling.NEAREST)
            .convert("L"),
        )
        provenance[name] = {
            "source": workspace.relative(root, file),
            "sha256": qa["normalized_sha256"][stem],
            "crop": list(crop),
        }
    return photos, provenance


def gallery(stage, slot, photoset, candidates, resolution, verified_pack, failures=()):
    tile = min(220, resolution)
    labelw = 205
    rows = []
    links = []
    derivatives = {}

    def row(label, seq, *, native=False):
        if native:
            folder = stage / f"comparison-{len(derivatives):02}"
            folder.mkdir()
            names = {}
            for view, im in zip(VIEWS, seq, strict=True):
                if im is not None:
                    file = folder / (view + ".png")
                    im.save(file)
                    names[view] = file.relative_to(stage).as_posix()
            derivatives[label] = names
        rows.append(
            (
                label,
                [
                    im.resize((tile, tile), Image.Resampling.LANCZOS)
                    if im is not None
                    else None
                    for im in seq
                ],
            )
        )

    def is_profile(n):
        return n in ("left-profile", "right-profile")

    photo = {n: i[:2] for n, i in photoset.items()}
    row(
        "Original photographs",
        [photo[n][0] if n in photo else None for n in VIEWS],
        native=True,
    )
    if verified_pack:
        row(
            "QA-approved normalized input",
            [verified_pack[n][0] if n in verified_pack else None for n in VIEWS],
            native=True,
        )
    groups = []
    for rec, path, receipt in candidates:
        label = rec["generator"] + " / " + rec["sha256"][:9]
        if rec.get("glb", {}).get("embedded_images") == 0:
            label += " (no image maps)"
        colored = {n: plate(path / (n + "-overcast.png")) for n in VIEWS}
        row(label + " | overcast", [colored[n][0] for n in VIEWS])
        row(label + " | clay", [plate(path / (n + "-clay.png"))[0] for n in VIEWS])
        row(
            "Photo | " + label,
            [split(photo[n][0], colored[n][0]) if n in photo else None for n in VIEWS],
            native=True,
        )
        row(
            "Photo / " + label + " outline",
            [
                contours(photo[n][0], colored[n][0], photo[n][1], colored[n][1])
                if is_profile(n) and n in photo
                else None
                for n in VIEWS
            ],
            native=True,
        )
        if verified_pack:
            row(
                "Approved input | " + label,
                [
                    split(verified_pack[n][0], colored[n][0])
                    if n in verified_pack
                    else None
                    for n in VIEWS
                ],
                native=True,
            )
            row(
                "Approved input / " + label + " outline",
                [
                    contours(
                        verified_pack[n][0],
                        colored[n][0],
                        verified_pack[n][1],
                        colored[n][1],
                    )
                    if is_profile(n) and n in verified_pack
                    else None
                    for n in VIEWS
                ],
                native=True,
            )
        groups.append((label, colored))
        links.append((label, path, receipt))
    for (la, a), (lb, b) in itertools.combinations(groups, 2):
        row(la + " | " + lb, [split(a[n][0], b[n][0]) for n in VIEWS], native=True)
        row(
            la + " / " + lb + " outline",
            [
                contours(a[n][0], b[n][0], a[n][1], b[n][1]) if is_profile(n) else None
                for n in VIEWS
            ],
            native=True,
        )
    if verified_pack:
        for label, colored in groups:
            row(
                "Approved input / " + label + " absolute RGB difference ×4",
                [
                    ImageChops.difference(verified_pack[n][0], colored[n][0]).point(
                        lambda x: min(255, 4 * x)
                    )
                    if n in verified_pack
                    else None
                    for n in VIEWS
                ],
                native=True,
            )
    expected = [g for g in TAGS if slot == "head-clean" or g != "tripo-h3.5-3view"]
    missing = [
        g for g in expected if not any(c[0]["generator"] == g for c in candidates)
    ]
    failed = {f["generator"] for f in failures}
    footers = [name + " | awaiting export" for name in missing if name not in failed]
    footers = [failure_label(f) for f in failures] + footers
    im = Image.new(
        "RGB",
        (labelw + len(VIEWS) * tile, 36 + len(rows) * (tile + 8) + 28 * len(footers)),
        (26, 32, 37),
    )
    draw = ImageDraw.Draw(im)
    font = ImageFont.load_default(size=15)
    for i, n in enumerate(VIEWS):
        draw.text((labelw + i * tile + 4, 9), n, fill="white", font=font)
    for j, (label, images) in enumerate(rows):
        y = 36 + j * (tile + 8)
        draw.multiline_text(
            (9, y + 8),
            "\n".join(textwrap.wrap(label, width=23)),
            fill="white",
            font=font,
            spacing=4,
        )
        for i, img in enumerate(images):
            if img is not None:
                im.paste(img, (labelw + i * tile, y))
    for i, message in enumerate(footers):
        draw.text(
            (9, 36 + len(rows) * (tile + 8) + 28 * i),
            message,
            fill="#b9c3cc",
            font=font,
        )
    im.save(stage / "contact-sheet.jpg", quality=94, subsampling=0)
    return missing, links, derivatives


def failure_label(failure):
    if "canvas_project_id" in failure:
        if failure.get("failed_node"):
            return f"{failure['generator']} | {failure['failed_node']} timed out | No output from this node"
        return f"{failure['generator']} | Canvas generation timed out ({failure['attempt_count']} attempts) | No GLB returned"
    return (
        f"{failure['generator']} | HTTP {failure['http_status']} "
        f"{failure.get('error_type') or ''} | No GLB returned by this request"
    )


def terminal_receipts(root, slot, entries):
    if entries is None:
        return []
    output = []
    for entry in entries if isinstance(entries, (list, tuple)) else [entries]:
        f = mapping(root, entry)
        if f.get("slot") != slot or f.get("generator") not in TAGS:
            raise ValueError("Expected a terminal provider error receipt for this slot")
        if (
            f.get("request_id")
            and type(f.get("http_status")) is int
            and 400 <= f["http_status"] < 600
        ):
            keys = ("slot", "generator", "request_id", "http_status", "error_type")
        elif (
            f.get("canvas_project_id")
            and f.get("terminal_state") == "timeout"
            and type(f.get("attempt_count")) is int
            and f["attempt_count"] > 0
        ):
            keys = (
                "slot",
                "generator",
                "canvas_project_id",
                "terminal_state",
                "attempt_count",
            )
            if f.get("failed_node"):
                keys += ("failed_node",)
        else:
            raise ValueError("Expected a terminal provider error receipt for this slot")
        output.append({k: f.get(k) for k in keys})
    return output


def bakeoff(
    root,
    slot,
    *,
    references=None,
    calibration=None,
    resolution=640,
    samples=16,
    provider_error=None,
):
    root = Path(root).resolve(strict=True)
    packs.views(slot)
    failures = terminal_receipts(root, slot, provider_error)
    failed = {f["generator"] for f in failures}
    if (
        type(resolution) is not int
        or not 32 <= resolution <= 4096
        or type(samples) is not int
        or not 1 <= samples <= 4096
    ):
        raise ValueError("Invalid Cycles resolution or sample count")
    records = workspace.read(root).get("tripo_bakeoff", {}).get("candidates", {})
    records = sorted(
        (r for r in records.values() if r["slot"] == slot),
        key=lambda r: (r["generator"], r["id"]),
    )
    conf = mapping(root, calibration)
    references = mapping(root, references)
    if set(conf) - {"candidates", "reference_crops"}:
        raise ValueError("Unknown calibration document keys")
    subjects = conf.get("candidates", {})
    crops = conf.get("reference_crops", {})
    if set(crops) - set(VIEWS):
        raise ValueError("Unknown camera in reference crop calibration")
    if set(subjects) - {
        key for rec in records for key in (rec["id"], rec["generator"], rec["sha256"])
    }:
        raise ValueError("Calibration refers to an unavailable candidate")
    refs = photos(root, slot, references)
    base = workspace.local(root, AREA + "/" + slot)
    base.mkdir(exist_ok=True, parents=True)
    cache = workspace.local(root, AREA + "/raw-photography")
    cache.mkdir(exist_ok=True, parents=True)
    with FileLock(str(base / ".comparison.lock"), timeout=180):
        batch = []
        for record in records:
            args = next(
                (
                    subjects[k]
                    for k in (record["id"], record["sha256"], record["generator"])
                    if k in subjects
                ),
                {},
            )
            with FileLock(
                str(cache / (".raw-" + record["sha256"] + ".lock")), timeout=180
            ):
                path, receipt = raw_photo(
                    root, record, args, resolution, samples, cache
                )
            batch.append((record, path, receipt))
        plates = {
            n: reference_plate(path, slot, crops.get(n), resolution)
            for n, path in refs.items()
        }
        verified_pack, pack_provenance = qualified_pack_plates(root, slot, resolution)
        from ..skin_maps import inspect as inspect_materials

        inputs = {
            "slot": slot,
            "approved_source_pack": pack_provenance,
            "resolution": resolution,
            "samples": samples,
            "photos": {
                n: {
                    "path": workspace.relative(root, p),
                    "sha256": packs.sha(p),
                    "crop": plates[n][2],
                }
                for n, p in refs.items()
            },
            "candidates": [
                {
                    "id": rec["id"],
                    "sha256": rec["sha256"],
                    "generator": rec["generator"],
                    "model": rec["model"],
                    "mesh_objects": rec["native"]["objects"],
                    "triangles": sum(
                        obj["triangles"] for obj in rec["native"]["objects"]
                    ),
                    "materials": inspect_materials(
                        workspace.local(root, rec["source"])
                    ),
                    "settings": rec["settings"],
                    "photography": workspace.relative(root, path / "photography.json"),
                }
                for rec, path, _ in batch
            ],
            "gallery": packs.sha(Path(__file__)),
            "calibration": conf,
        }
        if failures:
            inputs["provider_errors"] = failures
            if len(failures) == 1:
                inputs["provider_error"] = failures[0]
        out = base / key(inputs)
        if not (out / "review.html").exists():
            with tempfile.TemporaryDirectory(dir=base, prefix=".gallery-") as tmp:
                stage = Path(tmp) / "review"
                stage.mkdir()
                missing, links, derivatives = gallery(
                    stage, slot, plates, batch, resolution, verified_pack, failures
                )
                receipt = {
                    **inputs,
                    "unavailable_generators": missing,
                    "comparison_plates": derivatives,
                }
                cards = []
                esc = html.escape
                for label, path, proof in links:
                    rel = Path(os.path.relpath(path, out)).as_posix()
                    anchors = " ".join(
                        f'<a href="{esc(rel)}/{view}-{kind}.png">{view} {kind}</a>'
                        for view in VIEWS
                        for kind in ("overcast", "clay")
                    )
                    cards.append(
                        f"<p><b>{esc(label)}</b> · {esc(proof['framing'])}<br>{anchors}</p>"
                    )
                for raw in inputs["candidates"]:
                    dimensions = sorted(
                        {
                            f"{role} {mat[role]['width']}×{mat[role]['height']}"
                            for mat in raw["materials"]
                            for role in ("base_color", "normal")
                            if (mat.get(role) or {}).get("width")
                        }
                    )
                    cards.append(
                        f"<p><b>{esc(raw['generator'])}</b> · {raw['triangles']:,} native triangles · {len(raw['mesh_objects'])} mesh objects · {esc(', '.join(dimensions) or 'No verified base-color or normal map')}</p>"
                    )
                for label, files in derivatives.items():
                    anchors = " ".join(
                        f'<a href="{esc(file)}">{esc(view)}</a>'
                        for view, file in files.items()
                    )
                    cards.append(f"<p><b>{esc(label)}</b><br>{anchors}</p>")
                (stage / "review.html").write_text(
                    "<!doctype html><meta charset=utf-8><title>Raw mesh bake-off</title><style>body{font:16px system-ui;background:#f7f7f7;color:#222}img{max-width:100%}a{margin-right:.4em}</style>"
                    + f"<h1>{esc(slot)} raw mesh comparison</h1><p>All mesh views use the same orthographic camera directions, neutral overcast lighting and zero exposure compensation. Center splits place the first named source on the left. Profile outlines are cyan for the first source and orange for the second. Original photo contours are backdrop estimates.</p>"
                    + "".join(
                        f"<p><strong>{esc(failure_label(f))}</strong> · {esc(f.get('request_id') or f['canvas_project_id'])}</p>"
                        for f in failures
                    )
                    + '<a href="contact-sheet.jpg"><img src="contact-sheet.jpg" alt="Five-view portraits, clay, split comparisons and silhouette overlays"></a>'
                    + "".join(cards)
                    + "<p>Awaiting provider exports: "
                    + esc(", ".join(g for g in missing if g not in failed) or "none")
                    + '</p><a href="receipt.json">Provenance, camera calibration and native crop coordinates</a>',
                    encoding="utf8",
                )
                receipt["output_sha256"] = {
                    f.relative_to(stage).as_posix(): packs.sha(f)
                    for f in stage.rglob("*")
                    if f.is_file()
                }
                packs.write(stage / "receipt.json", receipt)
                stage.rename(out)
        else:
            receipt = packs.read(out / "receipt.json")
            if any(receipt.get(k) != v for k, v in inputs.items()):
                raise ValueError("Comparison inputs differ from the cached receipt")
            hashes = receipt.get("output_sha256", {})
            if not {"review.html", "contact-sheet.jpg"} <= set(hashes) or any(
                not workspace.local(out, name).is_file()
                or packs.sha(workspace.local(out, name)) != digest
                for name, digest in hashes.items()
            ):
                raise ValueError("Comparison output differs from its receipt")
        return {
            "review": str(out / "review.html"),
            "contact_sheet": str(out / "contact-sheet.jpg"),
            "receipt": str(out / "receipt.json"),
            "candidates": len(batch),
        }


def signature(rgb, mask):
    """A scale-independent cardinal plate with broad colour and silhouette evidence."""
    import cv2

    y, x = np.nonzero(mask)
    if len(x) < 24:
        raise ValueError("Empty camera-registration plate")
    box = np.s_[y.min() : y.max() + 1, x.min() : x.max() + 1]
    thumb = cv2.resize(rgb[box], (64, 80), interpolation=cv2.INTER_AREA)
    silhouette = (
        cv2.resize(mask[box].astype("f4"), (64, 80), interpolation=cv2.INTER_AREA) > 0.5
    )
    low = cv2.GaussianBlur(thumb, (0, 0), 1.8).astype("f4") / 255
    from scipy.ndimage import gaussian_filter1d

    # A profile's projecting nose and chin disambiguate a cropped bust whose
    # shoulder contour disagrees with a tight head-and-neck reference.
    top = int(y.min())
    h = int(np.ptp(y))
    rows = np.arange(top + int(0.25 * h), top + int(0.68 * h))
    window = max(1, round(0.1 * h))
    relief = []
    for side in (mask, np.fliplr(mask)):
        edge = gaussian_filter1d(
            np.argmax(side, axis=1).astype(float), max(0.7, h * 0.009)
        )
        outward = (edge[rows - window] + edge[rows + window]) * 0.5 - edge[rows]
        relief.append(float(np.quantile(outward, 0.93)) / h)
    return low, silhouette, relief[0] - relief[1]


def cardinal_scores(refs, rendered):
    def distance(a, b):
        ac, am, ad = a
        bc, bm, bd = b
        common = am & bm
        if not common.any():
            return 2.0
        silhouette = 1 - common.sum() / (am | bm).sum()
        residual = ac[common] - bc[common]
        return (
            silhouette
            + np.abs(residual - np.median(residual, axis=0)).mean()
            + 3.0 * abs(ad - bd)
        )

    return [
        float(np.mean([distance(refs[i], rendered[(i + k) % 4]) for i in range(4)]))
        for k in range(4)
    ]


def measure_head_frame(root, slot, rec, raw_cache, *, references=None):
    """Measure cardinal orientation from all four pack views and rim-to-chin height in projection."""
    from .landmarks import detect, matte

    if references is None:
        folder = packs.pack(root, slot)
        norm = packs.read(folder / "normalization.json")
        references = {
            view: (folder / "normalized" / (view + ".png"), item["normalized_sha256"])
            for view, item in norm["views"].items()
        }
    ref = []
    for view in ("front", "left", "back", "right"):
        img, digest = references[view]
        if packs.sha(img) != digest:
            raise ValueError("Changed normalized registration reference")
        with Image.open(img) as src:
            rgb = np.asarray(
                src.convert("RGB").resize((256, 256), Image.Resampling.LANCZOS)
            )
        _, mask = matte(rgb)
        ref.append(signature(rgb, mask))
    # Four cardinal views of the unaltered import resolve a rotated export before final photography.
    probe, doc = raw_photo(root, rec, {}, 256, 4, raw_cache)
    ring = ("front", "left-profile", "back", "right-profile")
    plates = []
    for name in ring:
        rgb, alpha = plate(probe / (name + "-overcast.png"))
        plates.append((np.asarray(rgb), np.asarray(alpha) > 127))
    scores = cardinal_scores(ref, [signature(*p) for p in plates])
    turn = int(np.argmin(scores))
    world = np.asarray(doc["views"][ring[turn]]["matrix_world"])
    forward = world[:3, 2]
    up = world[:3, 1]
    center = np.array(doc["center_m"])
    span = doc["views"]["front"]["ortho_span_m"]
    height = doc["resolution"]
    chins = []
    crowns = []
    observations = {}
    shifts = []
    for i, name in ((0, "front"), (1, "left"), (3, "right")):
        j = (turn + i) % 4
        rgb, mask = plates[j]
        points = detect(rgb, mask, name)
        yy, xx = np.nonzero(mask)
        crown = float(np.quantile(yy, 0.001))
        crowns.append(crown)
        if "chin" in points:
            chins.append(float(points["chin"][1]))
        # Mid-skull silhouette, above the neck and shoulders, determines the transverse centre.
        band = xx[(yy >= crown + 0.23 * np.ptp(yy)) & (yy <= crown + 0.55 * np.ptp(yy))]
        midpoint = (np.quantile(band, 0.003) + np.quantile(band, 0.997)) * 0.5
        axis = np.asarray(doc["views"][ring[j]]["matrix_world"])[:3, 0]
        shifts.append(axis * ((midpoint + 0.5) / height - 0.5) * span)
        observations[name] = {
            "probe_view": ring[j],
            "crown_y_px": crown,
            "landmarks": points,
            "silhouette_center_x_px": float(midpoint),
        }
    if not chins:
        raise ValueError(
            "No visible chin landmark for registration. Supply an explicit camera calibration."
        )
    crown_y = float(np.median(crowns))
    chin_y = float(np.median(chins))
    if chin_y - crown_y < height * 0.2:
        raise ValueError(
            "Degenerate registered head height; supply explicit camera calibration"
        )
    center += shifts[0] + (shifts[1] + shifts[2]) * 0.5

    def at_y(py):
        return (center + up * (0.5 - (py + 0.5) / height) * span).tolist()

    settings = {
        "front": forward.tolist(),
        "up": up.tolist(),
        "crown": at_y(crown_y),
        "chin": at_y(chin_y),
    }
    return settings, {
        "probe": workspace.relative(root, probe / "photography.json"),
        "orientation_scores": dict(zip(ring, scores, strict=True)),
        "selected_front": ring[turn],
        "runner_up_gap": float(sorted(scores)[1] - min(scores)),
        "observations": observations,
        "chin_range_px": float(np.ptp(chins)),
        "source_bounds": rec["native"]["bounds"],
        "camera": settings,
    }


def run_bakeoff(
    root,
    slot=None,
    *,
    references=None,
    calibration=None,
    resolution=512,
    samples=48,
    provider_error=None,
):
    """Discover and register raw drops, reuse calibrated v1 controls, then photograph the requested slots."""
    from .ingest import discover_inbox

    root = Path(root).resolve(strict=True)
    if provider_error is not None and slot is None:
        raise ValueError("Specify the slot for the provider error receipt")
    ingestion, _ = discover_inbox(root)
    records = (
        workspace.read(root).get("tripo_bakeoff", {}).get("candidates", {}).values()
    )
    if slot is not None:
        slots = [slot]
    else:
        slots = sorted({r["slot"] for r in records})
    if (references or calibration) and len(slots) != 1:
        raise ValueError(
            "Specify one slot when overriding reference or calibration files"
        )
    cache = workspace.local(root, AREA + "/raw-photography")
    cache.mkdir(exist_ok=True, parents=True)
    reviews = {}
    for subject in slots:
        baseline = workspace.local(
            root, AREA + "/v1-control/" + subject + "-calibration.json"
        )
        conf = packs.read(baseline) if baseline.exists() else {}
        changes = mapping(root, calibration)
        if set(changes) - {"candidates", "reference_crops"}:
            raise ValueError("Unknown calibration keys")
        for k, v in changes.items():
            conf[k] = {**conf.get(k, {}), **v}
        cameras = conf.setdefault("candidates", {})
        measurements = {}
        for rec in records:
            if rec["slot"] != subject or any(
                k in cameras for k in (rec["id"], rec["sha256"], rec["generator"])
            ):
                continue
            if (
                subject.startswith("head-")
                and (packs.pack(root, subject) / "normalization.json").is_file()
            ):
                with FileLock(
                    str(cache / (".raw-" + rec["sha256"] + ".lock")), timeout=180
                ):
                    cameras[rec["id"]], measurements[rec["id"]] = measure_head_frame(
                        root, subject, rec, cache
                    )
        review = bakeoff(
            root,
            subject,
            references=references,
            calibration=conf,
            resolution=resolution,
            samples=samples,
            provider_error=provider_error,
        )
        if measurements:
            file = Path(review["receipt"]).parent / "registration.json"
            packs.write(file, measurements)
            review["registration"] = str(file)
        reviews[subject] = review
    if slot is not None:
        return reviews[slot]
    return {"inbox": ingestion, "reviews": reviews}
