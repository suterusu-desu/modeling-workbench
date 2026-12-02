"""C2 height-only crown correction on the original native glTF streams, in Blender."""

import json
import struct
from pathlib import Path

import numpy as np

from ..shape_rig import read_glb


def falloff(z, brow, top):
    if not top > brow:
        raise ValueError("Crown must be above brow")
    t = np.clip((z - brow) / (top - brow), 0.0, 1.0)
    return t**3 * (10 + t * (6 * t - 15)), 30 * t**2 * (1 - t) ** 2 / (top - brow)


def native(source, dest, frame, brow, drop_mm):
    import bpy
    from ..trials import fingerprint

    doc, binary = read_glb(source)
    blob = bytearray(binary)
    (prim,) = doc["meshes"][0]["primitives"]
    if len(doc["meshes"]) != 1 or any(
        set(n) & {"translation", "rotation", "scale", "matrix"} for n in doc["nodes"]
    ):
        raise ValueError("Expected one untransformed native scan")

    def stream(name):
        acc = doc["accessors"][prim["attributes"][name]]
        view = doc["bufferViews"][acc["bufferView"]]
        if acc["type"] != "VEC3" or acc["componentType"] != 5126 or view["buffer"] != 0:
            raise ValueError("Expected a packed float three-vector")
        return acc, np.ndarray(
            (acc["count"], 3),
            dtype="<f4",
            buffer=blob,
            offset=view.get("byteOffset", 0) + acc.get("byteOffset", 0),
            strides=(view.get("byteStride", 12), 4),
        )

    pos_acc, xyz = stream("POSITION")
    n_acc, normals = stream("NORMAL")
    if not np.allclose(frame[2][:2], 0.0) or frame[2][2] <= 0:
        raise ValueError("Expected upright registered GLB")
    if drop_mm <= 0:
        raise ValueError("Expected a positive crown lowering")
    mesh = bpy.data.meshes.new("Native dome in registered glTF coordinates")
    mesh.vertices.add(len(xyz))
    mesh.vertices.foreach_set("co", xyz.copy().ravel())
    work = np.empty_like(xyz)
    mesh.vertices.foreach_get("co", work.ravel())
    z = work[:, 1].astype("f8") * frame[2][2] + frame[2][3]
    weights, deriv = falloff(z, brow, z.max())
    jac = 1 - drop_mm / 1000 * deriv
    if min(jac) <= 0:
        raise ValueError("Dome displacement would fold the surface")
    active = z > brow
    initial = xyz[~active].copy()
    work[active, 1] -= drop_mm / (1000 * frame[2][2]) * weights[active]
    mesh.vertices.foreach_set("co", work.ravel())
    mesh.vertices.foreach_get("co", work.ravel())
    xyz[active] = work[active]
    n = normals[active].copy()
    n[:, 1] /= jac[active]
    normals[active] = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1.0e-12)
    for acc, data in ((pos_acc, xyz), (n_acc, normals)):
        acc.update(min=data.min(0).tolist(), max=data.max(0).tolist())
    header = json.dumps(doc, separators=(",", ":")).encode()
    header += b" " * (-len(header) % 4)
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_suffix(".partial")
    with temp.open("wb") as f:
        f.write(
            struct.pack(
                "<4sIIII",
                b"glTF",
                2,
                28 + len(header) + len(blob),
                len(header),
                0x4E4F534A,
            )
        )
        f.write(header)
        f.write(struct.pack("<II", len(blob), 0x004E4942))
        f.write(blob)
    temp.replace(dest)
    # Re-read the byte stream through independent accessors before accepting the edit.
    outdoc, outblob = read_glb(dest)
    for a in ("POSITION", "NORMAL"):
        acc = outdoc["accessors"][prim["attributes"][a]]
        view = doc["bufferViews"][acc["bufferView"]]
        start = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
        expected = xyz if a == "POSITION" else normals
        actual = np.ndarray(
            expected.shape,
            "<f4",
            buffer=outblob,
            offset=start,
            strides=(view.get("byteStride", 12), 4),
        )
        if not np.array_equal(actual, expected):
            raise ValueError("Saved vertex stream mismatch")
    for v in doc["bufferViews"]:
        if v not in [doc["bufferViews"][a["bufferView"]] for a in (pos_acc, n_acc)]:
            start = v.get("byteOffset", 0)
            if (
                outblob[start : start + v["byteLength"]]
                != binary[start : start + v["byteLength"]]
            ):
                raise ValueError("An unrelated glTF stream changed")
    report = dict(
        source_sha256=fingerprint(source),
        output_sha256=fingerprint(dest),
        protected_vertices=len(initial),
        vertices=len(xyz),
        brow_plane_m=brow,
        protected_vertex_max_mm=float(
            np.abs(initial - xyz[~active]).max() * frame[2][2] * 1000
        ),
        crown_drop_mm=float(
            (z.max() - (xyz[:, 1].max() * frame[2][2] + frame[2][3])) * 1000
        ),
        minimum_vertical_jacobian=float(jac.min()),
        other_streams="byte-identical",
        blender=bpy.app.version_string,
    )
    dest.with_name("native-edit.json").write_text(json.dumps(report, indent=2))
