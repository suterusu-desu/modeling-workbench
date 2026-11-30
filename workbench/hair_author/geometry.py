"""Read-only registration of the original volume in the signed head frame."""

import hashlib
import json
from pathlib import Path

import numpy as np

from ..trials import run_native

FIT_VIEWS = ("face", "left", "right", "back")
HOLDOUT_VIEWS = ("front-left", "front-right", "back-three-quarter")


def fit_views(folder):
    """Legacy cases reserve their three-quarter photographs for validation."""
    file = Path(folder) / "case.json"
    if not file.exists():
        return FIT_VIEWS
    requested = json.loads(file.read_text(encoding="utf8")).get("training_views")
    if requested is None:
        return FIT_VIEWS
    names = tuple(requested)
    if names[:4] != FIT_VIEWS or len(set(names)) != len(names):
        raise ValueError("Photo set must start with face, left, right and back")
    return names


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare(folder):
    folder = Path(folder)
    case = folder / "case.json"
    spec = json.loads(case.read_text(encoding="utf8"))
    inputs = {
        k: digest(spec[k])
        for k in (
            "rest",
            "dna",
            "volume",
            "volume_registration",
            "source_registration",
            "export_frame",
        )
    }
    stamp = {"inputs": inputs, "part": spec["volume_part"]}
    receipt = folder / "geometry-registration.json"
    output = folder / "geometry.npz"
    if receipt.exists() and output.exists():
        old = json.loads(receipt.read_text(encoding="utf8"))
        if old["source"] == stamp and old["geometry_sha256"] == digest(output):
            return old
    run_native(
        None,
        "from workbench.strand_blender import read_scan; read_scan(sys.argv[-1])",
        [case],
        threads=6,
        timeout=180,
    )
    with np.load(folder / "volume-measurement.npz") as v, np.load(spec["rest"]) as head:
        meshes = {k: head[k] for k in ("xyz", "triangles", "uv")}
        meshes.update(hair_xyz=v["xyz"], hair_tri=v["tri"])
        np.savez(output, **meshes)
    result = {
        "source": stamp,
        "geometry_sha256": digest(output),
        "head_faces": len(meshes["triangles"]),
        "hair_faces": len(meshes["hair_tri"]),
        "units": "metres",
        "axes": "+X anterior, +Y anatomical left, +Z superior",
        "method": "Original GLB part through Blender, volume-to-cage registration, cage-to-head registration and signed export frame",
    }
    receipt.write_text(json.dumps(result, indent=2), encoding="utf8")
    return result
