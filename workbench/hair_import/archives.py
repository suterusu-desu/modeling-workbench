"""Preserve and round-trip the authored render strands and native simulation guides."""

import json
import shutil
from pathlib import Path

import numpy as np

from ..strand_ue_fit import read_curves
from ..trials import fingerprint
from .interchange import _open, curve_points
from .studio import native_curves, select_only, strand_material


def publish_sources(root, name):
    root = Path(root)
    directory = root / name
    shutil.copytree(
        root / "atlas" / name, directory / "cards" / "textures", dirs_exist_ok=True
    )
    shutil.copytree(root / "baked" / name, directory / "native", dirs_exist_ok=True)
    target = json.loads((root / "mesh" / "target.json").read_text())
    bound = json.loads((root / "baked" / "bindings.json").read_text())
    receipt = {
        "binding": bound["bindings"][name],
        "target": target,
        "native_files": {
            p.name: fingerprint(p) for p in sorted((directory / "native").glob("*.bin"))
        },
    }
    (directory / "origin.json").write_text(json.dumps(receipt, indent=2))


def verify_archive(path, masters, mount):
    objects = _open(path)
    by_name = {o.name: o for o in objects}
    if set(by_name) != {f.stem for f in masters}:
        raise ValueError(f"Unexpected native groups in {path}")
    result = []
    with np.load(mount) as xf:
        inv = np.linalg.inv(xf["linear"]).astype("f4")
        for f in masters:
            counts, ue, radii, uv, _ = read_curves(f)
            obj = by_name[f.stem]
            if obj.type != "CURVES" or not np.allclose(
                obj.matrix_world, np.eye(4), atol=1e-7
            ):
                raise ValueError(
                    "Unexpected transform or curve type after Alembic reopen"
                )
            got, xyz = curve_points(obj.data)
            if not np.array_equal(counts, got):
                raise ValueError("Changed curve topology or order after Alembic reopen")
            expected = (ue - xf["shift"].astype("f4")) @ inv
            delta = np.linalg.norm(xyz - expected, axis=1)
            radius = np.empty(len(xyz), "f4")
            obj.data.attributes["radius"].data.foreach_get("value", radius)
            radius_error = np.abs(radius - np.maximum(radii, 0) * 0.01)
            if delta.max() > 1e-6 or radius_error.max() > 1e-7:
                raise ValueError(
                    f"Unexpected Alembic position or radius change: {delta.max()}, {radius_error.max()}"
                )
            result.append(
                {
                    "group": f.stem,
                    "curves": len(got),
                    "points": len(xyz),
                    "max_position_error_mm": float(delta.max() * 1000),
                    "max_radius_error_um": float(radius_error.max() * 1e6),
                    "native_root_uv_count": len(uv),
                    "negative_authored_radii": int((radii < 0).sum()),
                    "source_sha256": fingerprint(f),
                }
            )
    return {"archive_sha256": fingerprint(path), "groups": result}


def export_guides(root, name):
    import bpy

    root = Path(root)
    directory = root / name
    masters = sorted((directory / "native").glob("*_guides.bin"))
    if not masters:
        raise ValueError("The installed groom did not supply guides")
    out = directory / "guides"
    out.mkdir(exist_ok=True)
    mount = root / "mesh" / "mount.npz"
    bpy.ops.wm.read_factory_settings(use_empty=True)
    with np.load(mount) as xf:
        mat = strand_material()
        objects = [native_curves(f, xf, mat)[0] for f in masters]
    select_only(objects)
    abc = out / "guides.abc"
    bpy.ops.wm.alembic_export(
        filepath=str(abc),
        selected=True,
        start=1,
        end=1,
        curves_as_mesh=False,
        as_background_job=False,
    )
    paths = (
        (abc, masters),
        (
            directory / "strands/hair.abc",
            sorted((directory / "native").glob("*_strands.bin")),
        ),
    )
    for path, files in paths:
        record = verify_archive(path, files, mount)
        (path.parent / "archive-reopen.json").write_text(json.dumps(record, indent=2))
