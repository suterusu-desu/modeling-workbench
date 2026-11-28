"""Publish the clothing comparison against the exact face-tested character."""

import json
from pathlib import Path
import shutil

from . import blender, workspace as ws
from .shape_rig import contact_sheet
from .tripo import digest
from .turnaround import sheet


def build(root, key, garment, *, translucent):
    state = ws.read(root)
    candidate = state["candidates"][key]
    from .shape_rig import rig_source
    source, source_hash = rig_source(root, candidate, key)
    with ws.artifact(root, "edits") as folder:
        result = blender.run(
            {
                "source": str(source),
                "output": str(folder),
                "poncho": {
                    "translucent": translucent,
                    "garment": str(garment.resolve(strict=True)),
                },
            },
            timeout=600,
        )
        from .face_motion import encode

        deformation = folder / "deformation"
        deformation.mkdir()
        blender.run(
            {
                "source": str(folder / "layered.blend"),
                "output": str(deformation),
                "deformation": True,
            },
            timeout=600,
        )
        encode(deformation, "walk-arms-up.mp4", 12)
        output = {"deformation": ws.relative(root, deformation / "walk-arms-up.mp4")}
        for layer in ("bare", "dressed"):
            directory = folder / layer
            frames = [directory / f"orbit-{i}.png" for i in range(8)]
            sheet(
                frames,
                [f"{i * 45}°" for i in range(8)],
                directory / "turntable.png",
                size=320,
            )
            contact_sheet(directory)
            for kind in ("turntable", "expressions"):
                output[f"{layer}_{kind}"] = ws.relative(
                    root, directory / (kind + ".png")
                )
        result["garment_sha256"] = digest(garment)
        result["facial_export_sha256"] = source_hash
        (folder / "layer-report.json").write_text(
            json.dumps(result, indent=2), encoding="utf-8"
        )
        if license_path := candidate.get("face_test", {}).get("license"):
            shutil.copyfile(ws.local(root, license_path), folder / Path(license_path).name)
        output["blend"] = ws.relative(root, folder / "layered.blend")
        output["report"] = ws.relative(root, folder / "layer-report.json")
        with ws.change(root, state["revision"]) as new:
            new["candidates"][key]["layers"] = output
            if new["selected"] == key:
                new["decisions"].pop("3", None)
        return output
