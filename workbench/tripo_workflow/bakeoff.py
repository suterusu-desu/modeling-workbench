"""Compare untouched provider PBR and clay renders with the original photographs."""

import html
import itertools
import os
import tempfile
import textwrap
from pathlib import Path

import numpy as np
from filelock import FileLock
from PIL import Image, ImageDraw, ImageFont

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


def raw_photo(root, record, settings, resolution, samples, cache):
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
    stamp = key(spec)
    dst = cache / stamp
    names = {f"{v}-{m}.png" for v in VIEWS for m in ("overcast", "clay")}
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
            for v in VIEWS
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


def gallery(stage, slot, photoset, candidates, resolution):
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
    groups = []
    for rec, path, receipt in candidates:
        label = rec["generator"] + " / " + rec["sha256"][:9]
        colored = {n: plate(path / (n + "-overcast.png")) for n in VIEWS}
        row(label + " | PBR", [colored[n][0] for n in VIEWS])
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
    missing = [g for g in TAGS if not any(c[0]["generator"] == g for c in candidates)]
    im = Image.new(
        "RGB",
        (labelw + len(VIEWS) * tile, 36 + len(rows) * (tile + 8) + 28 * len(missing)),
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
    for i, name in enumerate(missing):
        draw.text(
            (9, 36 + len(rows) * (tile + 8) + 28 * i),
            name + " | awaiting export",
            fill="#b9c3cc",
            font=font,
        )
    im.save(stage / "contact-sheet.jpg", quality=94, subsampling=0)
    return missing, links, derivatives


def bakeoff(
    root, slot, *, references=None, calibration=None, resolution=640, samples=16
):
    root = Path(root).resolve(strict=True)
    packs.views(slot)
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
        inputs = {
            "slot": slot,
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
                    "settings": rec["settings"],
                    "photography": workspace.relative(root, path / "photography.json"),
                }
                for rec, path, _ in batch
            ],
            "gallery": packs.sha(Path(__file__)),
            "calibration": conf,
        }
        out = base / key(inputs)
        if not (out / "review.html").exists():
            with tempfile.TemporaryDirectory(dir=base, prefix=".gallery-") as tmp:
                stage = Path(tmp) / "review"
                stage.mkdir()
                missing, links, derivatives = gallery(
                    stage, slot, plates, batch, resolution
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
                for label, files in derivatives.items():
                    anchors = " ".join(
                        f'<a href="{esc(file)}">{esc(view)}</a>'
                        for view, file in files.items()
                    )
                    cards.append(f"<p><b>{esc(label)}</b><br>{anchors}</p>")
                (stage / "review.html").write_text(
                    "<!doctype html><meta charset=utf-8><title>Raw mesh bake-off</title><style>body{font:16px system-ui;background:#f7f7f7;color:#222}img{max-width:100%}a{margin-right:.4em}</style>"
                    + f"<h1>{esc(slot)} raw mesh comparison</h1><p>All mesh views use the same orthographic camera directions, neutral overcast lighting and zero exposure compensation. Center splits place the first named source on the left. Profile outlines are cyan for the first source and orange for the second. Original photo contours are backdrop estimates.</p>"
                    + '<a href="contact-sheet.jpg"><img src="contact-sheet.jpg" alt="Five-view portraits, clay, split comparisons and silhouette overlays"></a>'
                    + "".join(cards)
                    + "<p>Awaiting provider exports: "
                    + esc(", ".join(missing) or "none")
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
