"""Pin owner-designated original art and track each native image to its exact inputs."""

import hashlib
import json
import os
import re
import shutil
from pathlib import Path

from PIL import Image

from .. import workspace
from ..turnaround import CARDINALS

SLOTS = ("head-clean", "head-haired", "garment", "garment-poncho", "prop", "body")
SOURCE_VIEWS = ("face", "left", "back", "right")
SLOT_SPEC = {
    "head-clean": "Bald and freshly clean-shaven. Remove whiskers, moustache, goatee and sideburn stubble. Keep brows, faint freckles, natural pores, warm olive-tan weathered skin and slightly hooded stoic eyes. Relaxed closed mouth. No printed stipple or crosshatching.",
    "head-haired": "Match the original portrait's asymmetric wet part, loose locks and natural facial hair. Respect the separate original profiles and their different near-ear exposure.",
    "body": "Full body in relaxed symmetrical A-pose, empty hands, five separated open fingers. Prepare parts separately.",
    "garment": "One isolated garment in its neutral worn shape, same scale and hem height in all views, no mannequin or accessories.",
    "garment-poncho": "One isolated poncho in its neutral worn shape, with the same hood, hardware, lining and hem in all four views.",
    "prop": "One isolated, pre-split prop with fixed scale and orientation. Show all extents.",
}
HEAD_SPEC = "Tight head to mid-neck just below the Adam's apple; exclude shoulders, clothing and chest. Seven percent crown margin."
PHOTO_SPEC = "Level orthographic 200 mm equivalent, centered front at zero rotation and cardinal profiles at 90 degrees, no far eye. Uniform #CCCCCC background; shadowless, cross-polarized overcast light."


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def write(path, data):
    workspace._save(Path(path), data)


def views(slot):
    if slot not in SLOTS:
        raise ValueError("Unknown pack slot")
    return (
        (*CARDINALS, "front-left", "front-right")
        if slot == "head-haired"
        else CARDINALS
    )


def area(root):
    path = Path(root).resolve() / "turnaround" / "tripo-v2"
    if path.resolve() != path:
        raise ValueError("Redirected workflow directory")
    return path


def native_output_root():
    return (
        Path(os.environ.get("CODEX_HOME", Path.home() / ".codex")).resolve()
        / "generated_images"
    )


def pack(root, slot):
    views(slot)
    path = workspace.local(root, f"turnaround/tripo-v2/{slot}")
    if path != area(root) / slot:
        raise ValueError("Pack escaped its output directory")
    return path


def original_folder(root, ident):
    if not re.fullmatch("[0-9a-f]{32}", ident):
        raise ValueError("Bind an original workbench turnaround ID")
    base = Path(root).resolve() / "turnaround" / ident
    if base.resolve(strict=True) != base:
        raise ValueError("Original art must not be redirected")
    return base


def original(root, ident, name):
    if name not in (*SOURCE_VIEWS, "front", "front-left", "front-right"):
        raise ValueError(
            "Only original photographic references may condition generation"
        )
    f = original_folder(root, ident) / (name + ".png")
    if f.resolve(strict=True) != f or f.suffix != ".png":
        raise ValueError("Redirected reference")
    with Image.open(f) as im:
        if im.format != "PNG":
            raise ValueError("Expected original PNG")
    return f


def design_source(root, path, digest):
    image = workspace.local(root, path)
    if (
        Path(path).parts[:1] != ("concepts",)
        or ".." in Path(path).parts
        or image != Path(root).resolve() / path
        or image.suffix.lower() != ".png"
        or sha(image) != digest
    ):
        raise ValueError("Expected the pinned owner-designated concept PNG")
    with Image.open(image) as im:
        if im.format != "PNG":
            raise ValueError("Expected a PNG wardrobe design")
    return image


def initialize(root, slot, ident, *, subject=None, design=None, design_sha256=None):
    workspace.read(root)
    folder = pack(root, slot)
    folder.mkdir(parents=True, exist_ok=True)
    from filelock import FileLock

    registry = workfile(area(root), "original-art.json")
    originals_dir = original_folder(root, ident)
    names = (
        SOURCE_VIEWS if slot.startswith("head-") else ("front", "left", "back", "right")
    )
    if design is not None or design_sha256 is not None:
        if (
            slot not in ("body", "garment", "garment-poncho")
            or not design
            or not design_sha256
        ):
            raise ValueError(
                "A wardrobe design binding requires the concept path and digest"
            )
        design_source(root, design, design_sha256)
        names = ("face",)
    if slot == "head-haired":
        names = (
            *names,
            *(
                name
                for name in ("front-left", "front-right")
                if (originals_dir / (name + ".png")).is_file()
            ),
        )
    pins = {n: sha(original(root, ident, n)) for n in names}
    provenance = workfile(originals_dir, "provenance.json")
    if provenance.is_file():
        acquired = read(provenance)
        if any(
            n in acquired and acquired[n].get("sha256") != h for n, h in pins.items()
        ):
            raise ValueError("Original art differs from its acquisition receipt")
    spec = {
        "original_turnaround": ident,
        "originals": pins,
        "slot": slot,
        "views": views(slot),
        "camera": PHOTO_SPEC,
        "subject": subject or SLOT_SPEC[slot],
        "frame": HEAD_SPEC
        if slot.startswith("head-")
        else "Frame the full subject with 7 percent headroom.",
    }
    spec["views"] = list(spec["views"])
    if design is not None:
        spec["design"] = {"path": Path(design).as_posix(), "sha256": design_sha256}
    p = workfile(folder, "pack.json")
    with FileLock(str(registry) + ".lock", timeout=10):
        if registry.exists() and read(registry)["original_turnaround"] != ident:
            raise ValueError(
                "This project has already bound its owner-designated original art"
            )
        if p.exists() and read(p) != spec:
            raise ValueError("Original binding differs from existing pack")
        if not registry.exists():
            write(registry, {"original_turnaround": ident})
        write(p, spec)
    return spec


def checked_originals(root, slot):
    spec = read(workfile(pack(root, slot), "pack.json"))
    if (
        read(workfile(area(root), "original-art.json"))["original_turnaround"]
        != spec["original_turnaround"]
    ):
        raise ValueError("Pack original directory differs from the project binding")
    expected = set(SOURCE_VIEWS if slot.startswith("head-") else CARDINALS)
    if "design" in spec:
        if slot not in ("body", "garment", "garment-poncho"):
            raise ValueError("Unexpected wardrobe design binding")
        expected = {"face"}
    allowed = expected | (
        {"front-left", "front-right"} if slot == "head-haired" else set()
    )
    if spec["slot"] != slot or not expected <= set(spec["originals"]) <= allowed:
        raise ValueError("Invalid original art declaration")
    out = (
        {
            "design": design_source(
                root, spec["design"]["path"], spec["design"]["sha256"]
            )
        }
        if "design" in spec
        else {}
    )
    for n, h in spec["originals"].items():
        p = original(root, spec["original_turnaround"], n)
        if sha(p) != h:
            raise ValueError("Original source changed")
        out[n] = p
    return out


def workfile(folder, name):
    p = folder / name
    if p.resolve() != p:
        raise ValueError("Redirected generation artifact")
    return p


def input_paths(root, slot, view, *, anchor=None):
    originals = checked_originals(root, slot)
    files = [p for n, p in originals.items() if n in (*SOURCE_VIEWS, "front", "design")]
    if anchor is not None:
        if (
            "design" not in originals
            or anchor not in CARDINALS
            or view not in CARDINALS
            or anchor == view
        ):
            raise ValueError("Expected a different cardinal view of this wardrobe pack")
        raw = workfile(pack(root, slot), "raw/" + anchor + ".png")
        receipt = read(raw.with_suffix(".json"))
        if (
            receipt.get("generator") != "native-codex"
            or receipt.get("anchor") is not None
            or sha(raw) != receipt["sha256"]
            or receipt["parents"] != [sha(p) for p in input_paths(root, slot, anchor)]
        ):
            raise ValueError(
                "Wardrobe anchor must be a directly registered native view"
            )
        return [*files, raw]
    if view == "sheet":
        return files
    if view not in views(slot):
        raise ValueError("Unknown pack view")
    folder = pack(root, slot)
    witness = read(workfile(folder, "sheet.json"))
    sheet = workfile(folder, "sheet.png")
    if sha(sheet) != witness["sha256"] or witness["parents"] != [
        sha(p) for p in input_paths(root, slot, "sheet")
    ]:
        raise ValueError("Sheet provenance mismatch")
    cell = view if view in CARDINALS else "front"
    p = workfile(folder, "cells/" + cell + ".png")
    if sha(p) != witness["cells"][cell]:
        raise ValueError("Strip cell changed")
    return [*files, p]


def record_native(root, slot, view, native_file, native_dir, prompt, *, anchor=None):
    """The operator supplies a native-generator output; arbitrary private renders are ineligible."""
    from filelock import FileLock

    native_file = Path(native_file).absolute()
    native_dir = Path(native_dir).resolve(strict=True)
    if (
        native_file.resolve(strict=True) != native_file
        or not native_file.is_relative_to(native_dir)
        or native_dir != native_output_root()
        or not re.fullmatch(r"(?:exec-|ig_)[a-zA-Z0-9-]+\.png", native_file.name)
    ):
        raise ValueError("Expected an unchanged native image-generation output")
    folder = pack(root, slot)
    dest = workfile(folder, "sheet.png" if view == "sheet" else "raw/" + view + ".png")
    dest.parent.mkdir(exist_ok=True)
    log = dest.with_suffix(".json")
    with FileLock(str(folder / ".record.lock"), timeout=15):
        parents = [sha(p) for p in input_paths(root, slot, view, anchor=anchor)]
        if dest.is_file() and log.is_file() and sha(dest) != sha(native_file):
            history = folder / "trials" / view / sha(dest)
            history.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(dest, history / "native.png")
            shutil.copyfile(log, history / "receipt.json")
        with Image.open(native_file) as im:
            if im.format != "PNG":
                raise ValueError("Native result must be PNG")
            receipt = {
                "generator": "native-codex",
                "sha256": sha(native_file),
                "native_size": list(im.size),
                "parents": parents,
                "prompt": prompt,
            }
            if anchor is not None:
                receipt["anchor"] = anchor
            if view == "sheet":
                if im.width < 2 * im.height:
                    raise ValueError("Expected a horizontal four-view sheet")
                cells = folder / "cells"
                cells.mkdir(exist_ok=True)
                receipt["cells"] = {}
                for i, n in enumerate(CARDINALS):
                    path = workfile(folder, "cells/" + n + ".png")
                    im.crop(
                        (
                            round(i * im.width / 4) + 2,
                            2,
                            round((i + 1) * im.width / 4) - 2,
                            im.height - 2,
                        )
                    ).save(path)
                    receipt["cells"][n] = sha(path)
        shutil.copyfile(native_file, dest)
        write(log, receipt)
    return receipt


def raw_inputs(root, slot):
    folder = pack(root, slot)
    out = {}
    for n in views(slot):
        p = workfile(folder, "raw/" + n + ".png")
        receipt = read(p.with_suffix(".json"))
        if (
            receipt["generator"] != "native-codex"
            or sha(p) != receipt["sha256"]
            or receipt["parents"]
            != [
                sha(x) for x in input_paths(root, slot, n, anchor=receipt.get("anchor"))
            ]
        ):
            raise ValueError("Native image or its source lineage changed: " + n)
        with Image.open(p) as im:
            if list(im.size) != receipt["native_size"] or min(im.size) < 1024:
                raise ValueError(
                    "Native view below 1024 px or dimension mismatch: " + n
                )
        out[n] = p
    return out
