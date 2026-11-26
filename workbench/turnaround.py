"""ImageGen handoff and deterministic four-column, two-row turnaround layout."""

from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

from . import workspace as ws

CARDINALS = ("front", "left", "back", "right")
VIEWS = tuple(f"{slot}-{side}" for slot in ("body", "head") for side in CARDINALS)
LEGACY_VIEWS = (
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
        "Generate a separate native square photograph for each requested view. "
        "Use the approved concept for identity, proportions, clothing and palette. "
        "Create four orthographic full-body cardinals in a relaxed A-pose with the outer garment removed. "
        "For the four head-and-collar cardinals, anchor the front to the approved facial portrait. "
        "Use native images of at least 1024 pixels per side, consistent framing and dry neutral studio light. "
        "Expose the ears, eyelids, cheeks and forehead, retain intentional facial hair, "
        "and keep scalp hair tightly pulled back or the head bald. "
        "Save individual sources as " + ", ".join(view + ".png" for view in VIEWS) + ". "
        "Inspect originals at 1:1 and resolve visible defects before using their views downstream."
    )


def prepare(root, concept):
    with ws.artifact(root, "concepts") as folder:
        path = folder / "concept.png"
        with Image.open(concept) as im:
            ImageOps.exif_transpose(im).convert("RGBA").save(path)
        with ws.change(root) as state:
            state.update(
                concept=ws.relative(root, path),
                turnaround=None,
                selected=None,
                selected_parts={},
                assembly=None,
                decisions={},
            )
    return {"reference": str(path), "prompt": prompt()}


def sheet(paths, labels, output, size=240):
    canvas = Image.new(
        "RGB", (size * 4, (size + 26) * ((len(paths) + 3) // 4)), "#eff3ef"
    )
    draw = ImageDraw.Draw(canvas)
    for index, (path, label) in enumerate(zip(paths, labels, strict=True)):
        x, y = index % 4 * size, index // 4 * (size + 26)
        with Image.open(path) as im:
            thumb = ImageOps.contain(im.convert("RGBA"), (size, size))
            canvas.paste(
                thumb,
                (x + (size - thumb.width) // 2, y + (size - thumb.height) // 2),
                thumb,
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
        names = (
            LEGACY_VIEWS
            if source.is_dir()
            and all((source / (v + ".png")).is_file() for v in LEGACY_VIEWS)
            and not (source / "body-front.png").exists()
            else VIEWS
        )
        paths = [folder / (view + ".png") for view in names]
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
        sheet(paths, names, folder / "sheet.png")
        record = {
            "concept": state["concept"],
            "sheet": ws.relative(root, folder / "sheet.png"),
            "views": {
                view: ws.relative(root, path) for view, path in zip(names, paths)
            },
        }
        if source.is_dir():
            garment = {}
            for angle in CARDINALS:
                name = f"garment-{angle}.png"
                if (source / name).exists():
                    with Image.open(source / name) as im:
                        im.save(folder / name)
                    garment[angle] = ws.relative(root, folder / name)
            if garment:
                if len(garment) != 4:
                    raise ValueError("Supply all four optional outer garment views")
                record["garment_views"] = garment
                sheet(
                    [ws.local(root, p) for p in garment.values()],
                    CARDINALS,
                    folder / "garment.png",
                )
                record["garment_sheet"] = ws.relative(root, folder / "garment.png")
        with ws.change(root, state["revision"]) as updated:
            updated.update(
                turnaround=record,
                decisions={},
                selected=None,
                selected_parts={},
                assembly=None,
            )
        return record
