"""Build a reversible proportion trial from exact hashes for body, bust and outerwear."""

import json
from pathlib import Path
from . import blender, tripo, workspace as ws


def derive_part(root, key, triangles):
    state = ws.read(root)
    entry = state["candidates"][key]
    if entry.get("art_hold"):
        raise ValueError("Art review hold: " + entry["art_hold"])
    source = ws.local(root, entry["source"])
    if (
        entry.get("slot") not in {"body", "head", "garment"}
        or tripo.digest(source) != key
    ):
        raise ValueError("Use a registered, unchanged segmented part")
    with ws.artifact(root, "edits") as out:
        report = blender.run(
            {"source": str(source), "hero_triangles": triangles, "slot": entry["slot"], "output": str(out)},
            timeout=1200,
        )
        result = {
            **report,
            "source_sha256": key,
            "sha256": tripo.digest(out / "hero.glb"),
            "source": ws.relative(root, out / "hero.glb"),
        }
        with ws.change(root, state["revision"]) as updated:
            updated["candidates"][key]["runtime"] = result
            if (
                updated.get("assembly", {})
                and key in updated["assembly"]["parts"].values()
            ):
                updated["assembly"] = None
                updated["selected"] = None
                updated["decisions"].pop("3", None)
        return result


def trial(root, selection, fit, *, revision=None):
    state = ws.read(root)
    if revision is not None and state["revision"] != revision:
        raise ValueError("Assembly inputs changed. Reload the trial.")
    if not {"body", "head"} <= selection.keys() or set(selection) - {
        "body",
        "head",
        "garment",
    }:
        raise ValueError("Select a body and head, with an optional garment")
    inputs = {}
    for slot, key in selection.items():
        entry = state["candidates"][key]
        if entry.get("art_hold"):
            raise ValueError("Art review hold: " + entry["art_hold"])
        src = ws.local(root, entry["source"])
        if entry.get("slot") != slot or tripo.digest(src) != key:
            raise ValueError("Part no longer matches its slot or source")
        if runtime := entry.get("runtime"):
            src = ws.local(root, runtime["source"])
            if (
                runtime["source_sha256"] != key
                or tripo.digest(src) != runtime["sha256"]
            ):
                raise ValueError("Runtime part differs from its recorded source")
        inputs[slot] = str(src)
    with ws.artifact(root, "edits") as out:
        job = {
            "source": inputs["body"],
            "assembly": {**inputs, "fit": fit},
            "output": str(out),
        }
        report = blender.run(job, timeout=600)
        receipt = {"parts": dict(selection), "fit": fit, "measurements": report}
        for name, file in [
            ("glb", "assembly.glb"),
            ("bare", "bare.glb"),
            ("seam", "view.png"),
            ("silhouette", "orbit-0.png"),
            ("back", "orbit-4.png"),
        ]:
            receipt[name] = ws.relative(root, out / file)
        with ws.change(root, state["revision"]) as updated:
            updated["assembly"] = receipt
            updated["selected"] = None
            updated["decisions"].pop("3", None)
        return receipt
