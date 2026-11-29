"""Build editable Blender scenes, install the local sidebar and prove a native reopen."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from ..blender import executable
from ..trials import run_native
from .edits import read_state


def install_panel():
    """Install an idempotent local Blender startup module. Embedded blend scripts stay disabled."""
    cmd = [
        executable(),
        "-b",
        "--disable-autoexec",
        "--python-exit-code",
        "7",
        "--python-expr",
        "import bpy;print('HA_STARTUP='+bpy.utils.user_resource('SCRIPTS',path='startup',create=True))",
    ]
    proc = subprocess.run(cmd, timeout=45, capture_output=True, text=True, check=True)
    path = Path(
        next(
            x.split("=", 1)[1]
            for x in proc.stdout.splitlines()
            if x.startswith("HA_STARTUP=")
        )
    )
    file = path / "workbench_hair_author.py"
    marker = "# Installed by modeling-workbench Hair Author"
    if file.exists() and not file.read_text(encoding="utf8").startswith(marker):
        raise FileExistsError(f"Existing unrelated script at {file}")
    package = Path(__file__).resolve().parents[2]
    code = f"""{marker}
import sys
from pathlib import Path
_workbench = {str(package)!r}
_host = {sys.executable!r}

def register():
    if _workbench not in sys.path:
        sys.path.append(_workbench)
    from workbench.hair_author import blender_panel
    blender_panel.HOST_PYTHON = _host
    blender_panel.register()

def unregister():
    from workbench.hair_author import blender_panel
    blender_panel.unregister()
"""
    if not file.exists() or file.read_text(encoding="utf8") != code:
        file.write_text(code, encoding="utf8")
    return str(file)


def build_native(folder):
    import bpy
    import numpy as np
    from mathutils import Vector

    from . import blender_panel as panel

    folder = Path(folder).resolve(strict=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    panel.register()
    scene = bpy.context.scene
    scene["hair_build_folder"] = str(folder)
    scene.unit_settings.system = "METRIC"
    with np.load(folder / "geometry.npz") as data:
        head = panel.mesh_object(panel.HEAD, data["xyz"], data["triangles"])
        head.hide_select = True
        head.data.materials.append(
            panel.material("Signed scalp", (0.30, 0.23, 0.20, 1))
        )
        panel.uv_density(head, data["uv"], folder)
        xyz = data["hair_xyz"]
        panel.mesh_object(panel.VOLUME, xyz, data["hair_tri"])
        lo, hi = xyz.min(0), xyz.max(0)
    panel.load_editable(scene, folder)
    doc, _, _ = read_state(folder)
    if doc["locks"]:
        scene.hair_target = doc["locks"][0]["lock_id"]
    for area in bpy.context.screen.areas:
        if area.type == "VIEW_3D":
            s = area.spaces.active
            s.shading.type = "SOLID"
            s.shading.color_type = "MATERIAL"
            s.shading.light = "STUDIO"
            s.clip_start = 0.001
            s.region_3d.view_distance = float(max(hi - lo) * 2.5)
            s.region_3d.view_location = (lo + hi) / 2
            s.region_3d.view_rotation = Vector((1.0, 0.24, 0.05)).to_track_quat(
                "Z", "Y"
            )
            s.region_3d.view_perspective = "ORTHO"
            s.overlay.show_floor = False
            s.overlay.show_axis_x = s.overlay.show_axis_y = False
            s.show_region_ui = True
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(folder / "locks.blend"), compress=True)


def build_blend(folder):
    folder = Path(folder).resolve(strict=True)
    read_state(folder)
    path = install_panel()
    run_native(
        None,
        "from workbench.hair_author.native_editor import build_native;build_native(sys.argv[-1])",
        [folder],
        timeout=240,
        threads=4,
    )
    return {
        "blend": str(folder / "locks.blend"),
        "trusted_panel": path,
        "revision": read_state(folder)[2],
    }


def snapshot_original(folder):
    """Keep the first extracted JSON and native scene as the view-only control."""
    from filelock import FileLock

    from .edits import atomic

    folder = Path(folder).resolve(strict=True)
    target = folder / "locks-original.json"
    scene = folder / "locks-original.blend"
    with FileLock(str(folder / "locks.snapshot.lock"), timeout=5):
        # Once the pair exists, later fits and artist edits cannot replace either source.
        if target.exists() and scene.exists():
            return {"blend": str(scene), "manifest": str(target), "retained": True}
        raw = (folder / "locks.json").read_bytes()
        if target.exists() and target.read_bytes() != raw:
            raise ValueError(
                "The pre-fit scene is missing and the active manifest has moved beyond that snapshot"
            )
        if scene.exists() and not target.exists():
            raise ValueError(
                "An orphan pre-fit scene needs its original manifest restored"
            )
        native = build_blend(folder)
        if (folder / "locks.json").read_bytes() != raw:
            raise ValueError("The manifest changed during pre-fit scene creation")
        if not target.exists():
            atomic(target, raw)
        temporary = folder / "locks-original.pending.blend"
        shutil.copyfile(folder / "locks.blend", temporary)
        os.replace(temporary, scene)
        return {
            **native,
            "blend": str(scene),
            "manifest": str(target),
            "retained": False,
        }


def native_check(folder, edit=False):
    import bpy
    import numpy as np

    from . import blender_panel as panel

    folder = Path(folder)
    s = bpy.context.scene
    if not hasattr(bpy.types, "HA_PT_author") or not panel.HOST_PYTHON:
        raise RuntimeError(
            "Hair Author sidebar did not register through ordinary local startup"
        )
    doc, labels, rev = read_state(folder)
    if rev != s["hair_revision"]:
        raise ValueError("Saved scene is stale relative to its manifest")
    vol = bpy.data.objects[panel.VOLUME]
    face = np.empty(len(vol.data.polygons), np.int32)
    vol.data.polygons.foreach_get("material_index", face)
    ids = np.asarray([-1] + [k["lock_id"] for k in doc["locks"]])
    if not np.array_equal(ids[face], labels):
        raise ValueError("Material face assignment mismatch on reopen")
    sources = {k["lock_id"]: k for k in doc["locks"]}
    wires = list(bpy.data.collections[panel.WIRES].objects)
    if len(wires) != len(sources):
        raise ValueError("Native guide count differs from the manifest")
    if panel.capture(s, folder):
        raise ValueError("An unedited reopened guide does not match its saved controls")
    for w in wires:
        expected = sources[w["lock_id"]]
        saved = panel.stored_controls(expected)["co"]
        co = panel.controls(w)["co"]
        if not np.allclose(co, saved, atol=2e-7, rtol=0):
            raise ValueError(f"Native control points differ on lock {w['lock_id']}")
    head = bpy.data.objects[panel.HEAD]
    with np.load(folder / "geometry.npz", allow_pickle=False) as mesh:
        for obj, positions, indices in (
            (head, "xyz", "triangles"),
            (vol, "hair_xyz", "hair_tri"),
        ):
            v = np.empty(len(obj.data.vertices) * 3, "f4")
            obj.data.vertices.foreach_get("co", v)
            corners = np.empty(len(obj.data.loops), "i4")
            obj.data.loops.foreach_get("vertex_index", corners)
            if not np.array_equal(
                v.reshape(-1, 3), mesh[positions].astype("f4")
            ) or not np.array_equal(corners, mesh[indices].ravel()):
                raise ValueError(
                    f"{obj.name} changed position or face order on native reopen"
                )
        uv = np.empty(len(head.data.loops) * 2, "f4")
        head.data.uv_layers.active.uv.foreach_get("vector", uv)
        if not np.array_equal(uv, mesh["uv"].astype("f4").ravel()):
            raise ValueError("Native scalp UV0 differs from the source corner stream")
    report = {
        "registered": True,
        "blender": bpy.app.version_string,
        "wire_count": len(wires),
        "face_count": len(labels),
        "uv_corner_count": len(head.data.uv_layers.active.uv),
        "packed_density": any(
            i.packed_file and i.name.startswith("Hairline density")
            for i in bpy.data.images
        ),
        "revision": rev,
    }
    if not report["packed_density"]:
        raise ValueError("Missing packed source density image on native reopen")
    import hashlib

    packed = head.data.materials[0].node_tree.nodes["Scalp density image"].image
    report["density_sha256"] = hashlib.sha256(packed.packed_file.data).hexdigest()
    # Exercise the real sidebar callbacks on the standalone scene.
    s.hair_density = True
    if not vol.hide_get():
        raise RuntimeError("Density overlay did not expose the scalp")
    s.hair_density = False
    s.hair_falsecolor = False
    s.hair_falsecolor = True
    if edit:
        from .edits import arc

        key = max(sources, key=lambda k: arc(np.asarray(sources[k]["points_m"]))[-1])
        if arc(np.asarray(sources[key]["points_m"]))[-1] < 0.045:
            raise ValueError(
                "The test needs a wire with editable length beyond its root hold"
            )
        wire = next(w for w in wires if w["lock_id"] == key)
        protected = panel.protected_count(
            np.asarray(sources[key]["points_m"]),
            sources[key].get("root_anchor_mm", 40.0),
        )
        original_controls = panel.controls(wire)
        if not all(k.hide for k in wire.data.splines[0].bezier_points[:protected]):
            raise RuntimeError(
                "Protected spline knots are selectable in the ordinary editor"
            )
        # Force the exact regression an unguarded free handle permits while also
        # making a genuine distal edit. Compare all four controls of every protected cubic.
        wire.data.splines[0].bezier_points[0].handle_right.x += 0.09
        endpoint = wire.data.splines[0].bezier_points[-1]
        endpoint.co.x += 0.002
        bpy.context.view_layer.update()
        result = bpy.ops.hair_author.lock(action="sync")
        if result != {"FINISHED"}:
            raise RuntimeError("Native sidebar operator refused the edit")
        after, postlabels, revision = read_state(folder)
        old = np.asarray(sources[key]["points_m"])
        new = np.asarray(
            next(k["points_m"] for k in after["locks"] if k["lock_id"] == key)
        )
        root_error = float(np.linalg.norm((old - new)[arc(old) <= 0.040], axis=1).max())
        restored = next(
            w for w in bpy.data.collections[panel.WIRES].objects if w["lock_id"] == key
        )
        final_controls = panel.controls(restored)
        control_error = max(
            np.max(
                np.abs(
                    np.asarray(original_controls[k])[:protected]
                    - np.asarray(final_controls[k])[:protected]
                )
            )
            for k in original_controls
        )
        measured = float(np.linalg.norm(old[-1] - new[-1]))
        if (
            revision == rev
            or root_error > 1e-10
            or control_error > 1e-8
            or measured < 0.0018
            or not np.array_equal(postlabels, labels)
        ):
            raise RuntimeError(
                "Native bend failed to preserve the anchor and reach the saved stations"
            )
        report.update(
            lock_id=key,
            tip_change_mm=measured * 1000,
            protected_arc_drift_mm=root_error * 1000,
            protected_bezier_control_drift_mm=float(control_error * 1000),
            edited_revision=revision,
        )
    print("HA_RESULT=" + json.dumps(report))


def ordinary_open(folder, edit):
    folder = Path(folder)
    expr = (
        "import sys;from workbench.hair_author.native_editor import native_check;native_check(sys.argv[-1],"
        + repr(edit)
        + ")"
    )
    proc = subprocess.run(
        [
            executable(),
            "-b",
            "--disable-autoexec",
            str(folder / "locks.blend"),
            "-t",
            "4",
            "--python-exit-code",
            "7",
            "--python-expr",
            expr,
            "--",
            str(folder),
        ],
        capture_output=True,
        text=True,
        timeout=240,
        check=False,
    )
    if proc.returncode:
        raise RuntimeError((proc.stdout + proc.stderr)[-3000:])
    return json.loads(
        next(
            k.split("=", 1)[1]
            for k in proc.stdout.splitlines()
            if k.startswith("HA_RESULT=")
        )
    )


def verify_blend(folder):
    """Read original file then bend, synchronize, save and reopen independent private copies."""
    folder = Path(folder).resolve(strict=True)
    doc, _, before = read_state(folder)
    with tempfile.TemporaryDirectory(prefix="hair-author-roundtrip-") as temp:
        temp = Path(temp)
        # Every file the operator may replace is an independent copy. Read-only large
        # inputs are hard linked locally when both folders are on the same volume.
        for name in ("geometry.npz", "locks.blend", "locks.json", doc["face_labels"]):
            src = folder / name
            if name == "geometry.npz":
                try:
                    os.link(src, temp / name)
                    continue
                except OSError:
                    pass
            shutil.copyfile(src, temp / name)
        after = ordinary_open(temp, True)
        reopened = ordinary_open(temp, False)
        # Replay from the original independent inputs to separate deterministic
        # serialization from merely opening a previously saved result.
        shutil.copyfile(folder / "locks.blend", temp / "locks.blend")
        shutil.copyfile(folder / "locks.json", temp / "locks.json")
        repeat = ordinary_open(temp, True)
        from .geometry import digest

        if after["density_sha256"] != digest(folder / "hairline_density.png"):
            raise ValueError("Packed scalp texture differs from the authoring UV image")
        if (
            after["edited_revision"] != reopened["revision"]
            or after["edited_revision"] != repeat["edited_revision"]
            or read_state(folder)[2] != before
        ):
            raise RuntimeError("Round-trip isolation or reopen verification failed")
    receipt = {
        "original_revision": before,
        "native_operator": after,
        "reopen": reopened,
        "repeat_revision": repeat["edited_revision"],
        "native_panel_registration": "trusted local startup module with embedded script execution disabled",
        "passed": True,
    }
    (folder / "blender-roundtrip.json").write_text(
        json.dumps(receipt, indent=2), encoding="utf8"
    )
    return receipt
