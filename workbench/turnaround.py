"""ImageGen handoff and deterministic four-column, two-row turnaround layout."""

from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

from . import workspace as ws

VIEWS = (
    "front",
    "left",
    "back",
    "right",
    "front-left",
    "front-right",
    "back-three-quarter",
    "face",
)


def prompt():
    return (
        "Use the supplied concept as the identity, proportion, costume and palette reference. "
        "Produce one unlabeled 4-column by 2-row sheet of equal square cells, ordered left to "
        "right, top to bottom: " + ", ".join(VIEWS) + ". Left and right name the subject's side. "
        "Use the same relaxed rest pose, orthographic scale, neutral lighting and background. "
        "Keep feet and head inside every full-body cell. Fill the final cell with the face. "
        "No borders, gutters, captions or extra views."
    )


def prepare(root, concept):
    with ws.artifact(root, "concepts") as folder:
        path = folder / "concept.png"
        with Image.open(concept) as im:
            ImageOps.exif_transpose(im).convert("RGBA").save(path)
        with ws.change(root) as state:
            state.update(
                concept=ws.relative(root, path), turnaround=None, selected=None, decisions={}
            )
    return {"reference": str(path), "prompt": prompt()}


def sheet(paths, labels, output, size=240):
    canvas = Image.new("RGB", (size * 4, (size + 26) * ((len(paths) + 3) // 4)), "#eff3ef")
    draw = ImageDraw.Draw(canvas)
    for index, (path, label) in enumerate(zip(paths, labels, strict=True)):
        x, y = index % 4 * size, index // 4 * (size + 26)
        with Image.open(path) as im:
            thumb = ImageOps.contain(im.convert("RGBA"), (size, size))
            canvas.paste(
                thumb, (x + (size - thumb.width) // 2, y + (size - thumb.height) // 2), thumb
            )
        draw.text((x + 8, y + size + 5), label, fill="#203b37")
    canvas.save(output)


def register(root, source):
    """Accept one generated sheet or eight individually named PNGs."""
    state = ws.read(root)
    if not state["concept"]:
        raise ValueError("Prepare a concept first")
    source = Path(source)
    with ws.artifact(root, "turnaround") as folder:
        paths = [folder / (view + ".png") for view in VIEWS]
        if source.is_dir():
            for path in paths:
                with Image.open(source / path.name) as im:
                    im.convert("RGBA").save(path)
        else:
            with Image.open(source) as im:
                if im.width % 4 or im.height % 2 or im.width != 2 * im.height:
                    raise ValueError(
                        "Supply a 4 by 2 sheet with equal square cells or eight named PNGs"
                    )
                n = im.width // 4
                for i, path in enumerate(paths):
                    x, y = i % 4 * n, i // 4 * n
                    im.crop((x, y, x + n, y + n)).save(path)
        sheet(paths, VIEWS, folder / "sheet.png")
        record = {
            "concept": state["concept"],
            "sheet": ws.relative(root, folder / "sheet.png"),
            "views": {view: ws.relative(root, path) for view, path in zip(VIEWS, paths)},
        }
        with ws.change(root, state["revision"]) as updated:
            updated.update(turnaround=record, decisions={}, selected=None)
        return record
