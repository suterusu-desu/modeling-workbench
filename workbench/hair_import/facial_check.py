"""Compare saved artist curves, fixed facial surfaces and the original sheet pixels."""

import hashlib
import json
from pathlib import Path

import numpy as np

from ..trials import fingerprint
from .interchange import _open, curve_points
from .witness import locked_objects


def reference_inputs(path):
    from PIL import Image, ImageChops

    root = Path(path).parent
    cfg = json.loads(Path(path).read_text())
    face = Path(cfg["face"])
    ref = Path(cfg["reference"])
    record = json.loads((face / "case.json").read_text())
    sheet = ref / record["winner"]
    signed = fingerprint(sheet)
    if signed != cfg["references_sha256"]:
        raise ValueError("Unexpected source photograph")
    cells = ("front", "left", "right", "back", "front-left", "front-right")
    images = {}
    with Image.open(sheet) as raw:
        side = cfg["sensor_px"]
        if raw.size != (3 * side, 2 * side):
            raise ValueError("The source sheet and camera cells differ")
        for view in cfg["views"]:
            row, col = divmod(cells.index(view), 3)
            crop = raw.convert("RGB").crop(
                (col * side, row * side, (col + 1) * side, (row + 1) * side)
            )
            p = face / "sheet-inspection" / (view + ".png")
            with Image.open(p) as copy:
                if (
                    copy.size != crop.size
                    or ImageChops.difference(copy.convert("RGB"), crop).getbbox()
                ):
                    raise ValueError(f"Edited photo or wrong sheet cell in {view}")
            images[view] = fingerprint(p)
    case = json.loads(Path(cfg["native_source_recipe"]).read_text())
    target = Path(case["positions"]).read_bytes()
    for family in set(cfg["families"].values()):
        with (root / "native" / family / "target-vertices.bin").open("rb") as f:
            f.read(4)
            if f.read() != target:
                raise ValueError(f"UE transfer used a different head for {family}")
    return {
        "roll_sha256": signed,
        "untouched_cells": images,
        "dna_sha256": record["dna_sha256"],
        "ue_target_vertex_sha256": hashlib.sha256(target).hexdigest(),
    }


def geometry(obj):
    n, p = curve_points(obj.data)
    radii = np.empty(len(p), "f4")
    obj.data.attributes["radius"].data.foreach_get("value", radii)
    return n, p, radii


def scalp_digest():
    import bpy

    graph = bpy.context.evaluated_depsgraph_get()
    result = {}
    for obj in bpy.context.scene.objects:
        if (
            obj.type != "CURVES"
            or not obj.name.startswith("group_")
            or not obj.name.endswith("_strands")
        ):
            continue
        digest = hashlib.sha256(np.asarray(obj.matrix_world, "f4").tobytes())
        for array in geometry(obj.evaluated_get(graph)):
            digest.update(array.tobytes())
        result[obj.name] = digest.hexdigest()
    if not result:
        raise ValueError("No wardrobe scalp strands in scene")
    return result


def studio_inputs():
    """Read back the source image bytes, lights and the scalp pigment actually in use."""
    import bpy

    images = {}
    for image in bpy.data.images:
        if image.source == "FILE" and image.filepath and image.users:
            images[image.name] = (
                hashlib.sha256(image.packed_file.data).hexdigest()
                if image.packed_file
                else fingerprint(bpy.path.abspath(image.filepath))
            )
    lights = {
        obj.name: [
            np.asarray(obj.matrix_world).tolist(),
            list(obj.data.color),
            obj.data.energy,
            obj.data.type,
            getattr(obj.data, "size", None),
            getattr(obj.data, "size_y", None),
        ]
        for obj in bpy.context.scene.objects
        if obj.type == "LIGHT"
    }
    pigment = {}
    for obj in bpy.context.scene.objects:
        if (
            obj.type == "CURVES"
            and obj.name.startswith("group_")
            and obj.name.endswith("_strands")
        ):
            graph = obj.data.materials[0].node_tree
            node = next(n for n in graph.nodes if n.type == "BSDF_HAIR_PRINCIPLED")
            pigment[obj.name] = {
                k: node.inputs[k].default_value
                for k in (
                    "Melanin",
                    "Melanin Redness",
                    "Roughness",
                    "Radial Roughness",
                    "Coat",
                )
            }
    return {"textures_sha256": images, "studio_lights": lights, "scalp_optics": pigment}


def reopen(path):
    import bpy

    path = Path(path)
    root = path.parent
    cfg = json.loads(path.read_text())
    target = root / cfg["winner"]
    base = locked_objects()
    scalp = scalp_digest()
    studio = studio_inputs()
    bpy.ops.wm.open_mainfile(filepath=str(target / "Veteran.blend"), load_ui=False)
    current = locked_objects()
    protected = [
        k for k in base if not k.startswith("Photo ") or k == "Photo Eyelashes"
    ]
    if any(current.get(k) != base[k] for k in protected) or scalp_digest() != scalp:
        raise ValueError("The approved face, eyes, eyelashes or scalp changed")
    if studio_inputs() != studio:
        raise ValueError("A locked image, light or scalp pigment changed")
    if any(
        i.filepath and not i.packed_file for i in bpy.data.images if i.source == "FILE"
    ):
        raise ValueError("The saved character references an unpacked texture")
    groups = {}
    styles = cfg["variants"][cfg["winner"]]["styles"]
    for name in [*styles, "Photo Brows"]:
        obj = bpy.data.objects[name]
        counts, xyz, rad = geometry(obj)
        if name in styles:
            with np.load(root / "trim" / (name + ".npz")) as z:
                n, p, r = z["counts"], z["xyz"], z["radius"]
            if not obj.data.surface or not obj.data.attributes.get(
                "surface_uv_coordinate"
            ):
                raise ValueError(f"Missing neutral skin attachment for {name}")
        else:
            with np.load(root / "trim/brows.npz") as z:
                p = z["xyz"].reshape(-1, 3)
                r = z["radius"].ravel()
                n = np.full(len(z["xyz"]), z["xyz"].shape[1])
        if not all(np.array_equal(a, b) for a, b in ((counts, n), (xyz, p), (rad, r))):
            raise ValueError(f"The saved scene changed the authored curves in {name}")
        groups[name.replace(" ", "_")] = (counts, xyz, rad)
    archive = target / "facial-hair.abc"
    objects = _open(archive)
    if set(groups) != {o.name.replace(" ", "_") for o in objects}:
        raise ValueError(
            f"Unexpected groups in the facial Alembic: {[o.name for o in objects]}"
        )
    result = {}
    for obj in objects:
        n, p, r = groups[obj.name.replace(" ", "_")]
        count, xyz, rad = geometry(obj)
        if not np.array_equal(n, count):
            raise ValueError("Alembic changed per-follicle topology")
        delta = np.linalg.norm(p - xyz, axis=1).max()
        width = np.abs(r - rad).max()
        if delta > 2e-7 or width > 2e-8:
            raise ValueError("Alembic changed strand positions or radii")
        result[obj.name] = {
            "follicles": len(n),
            "points": len(p),
            "max_position_error_mm": float(delta * 1000),
            "max_radius_error_um": float(width * 1e6),
        }
    receipt = {
        "scalp_evaluated_sha256": scalp,
        "matched_studio_inputs": studio,
        "protected_objects": {k: base[k] for k in protected},
        "archive_sha256": fingerprint(archive),
        "groups": result,
        "inputs": json.loads((root / "inputs.json").read_text()),
    }
    (root / "reopen.json").write_text(json.dumps(receipt, indent=2))
    return receipt


def transported_curves(
    points, counts, rest_triangles, posed_triangles, bary, rest_offset
):
    from ..strand_binding import frame

    starts = np.cumsum(counts, dtype="i8") - counts
    destination = frame(posed_triangles)
    roots = np.einsum("ni,nij->nj", bary, posed_triangles) + np.einsum(
        "ni,nij->nj", rest_offset, destination
    )
    rotations = frame(rest_triangles).transpose(0, 2, 1) @ destination
    local = points - np.repeat(points[starts], counts, axis=0)
    return np.einsum(
        "ni,nij->nj", local, np.repeat(rotations, counts, axis=0)
    ) + np.repeat(roots, counts, axis=0)


def verify_poses(path):
    path = Path(path)
    root = path.parent
    cfg = json.loads(path.read_text())
    floor = Path(cfg["floor"])
    with (
        np.load(floor / "pose-topology.npz") as topology,
        np.load(floor / "poses/neutral.npz") as neutral,
    ):
        triangles = topology["head"]
        rest = neutral["head"].astype(float)
    result = {}
    for name in cfg["source_zones"]:
        with np.load(root / "trim" / (name + ".npz")) as z:
            points = z["xyz"]
            counts = z["counts"]
            host = z["host"]
            bary = z["barycentric"]
            offset = z["root_frame_offset"]
        if not np.allclose(bary.sum(1), 1) or (bary < -1e-6).any():
            raise ValueError("Invalid native skin attachment weights")
        tri = triangles[host]
        entry = {}
        starts = np.cumsum(counts, dtype="i8") - counts
        for pose in sorted((floor / "poses").glob("*.npz")):
            with np.load(pose) as z:
                vertices = z["head"].astype(float)
            moved = transported_curves(
                points, counts, rest[tri], vertices[tri], bary, offset
            )
            if not np.isfinite(moved).all():
                raise ValueError(f"Invalid transport in {name}, {pose.stem}")
            if pose.stem == "neutral" and np.max(np.abs(moved - points)) > 1e-7:
                raise ValueError(
                    "Neutral strand transport changed the native rest shape"
                )
            skin = np.einsum("ni,nij->nj", bary, vertices[tri])
            drift = np.abs(
                np.linalg.norm(moved[starts] - skin, axis=1)
                - np.linalg.norm(offset, axis=1)
            )
            if drift.max() > 1e-7:
                raise ValueError(
                    "Native root offset changed through the posed triangle frame"
                )
            entry[pose.stem] = {
                "max_rest_offset_error_mm": float(drift.max() * 1000),
                "max_root_motion_mm": float(
                    np.linalg.norm(moved[starts] - points[starts], axis=1).max() * 1000
                ),
            }
        result[name] = entry
    (root / "poses.json").write_text(json.dumps(result, indent=2))
    return result
