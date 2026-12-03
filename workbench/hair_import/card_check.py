"""Read the shipped GLB, its actual tangent handedness and normalized material atlases."""

import json
import struct
from pathlib import Path

import numpy as np

from ..shape_rig import read_glb
from ..strand_binding import unit
from ..strand_lss import json_file
from ..trials import fingerprint
from .asset_scene import load_case


def array(doc, blob, key):
    acc = doc["accessors"][key]
    view = doc["bufferViews"][acc["bufferView"]]
    typ = np.dtype(
        {5121: "u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}[acc["componentType"]]
    )
    n = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[acc["type"]]
    return np.ndarray(
        (acc["count"], n),
        dtype=typ,
        buffer=blob,
        offset=view.get("byteOffset", 0) + acc.get("byteOffset", 0),
        strides=(view.get("byteStride", n * typ.itemsize), typ.itemsize),
    )


def check(path, destination=None):
    root, cfg = load_case(path)
    dst = Path(destination) if destination else root / "deployment"
    glb = dst / "hair-cards.glb"
    doc, blob = read_glb(glb)
    if (
        len(doc["meshes"]) != 1
        or doc["meshes"][0].get("name") != "Hair"
        or not any(n.get("name") == "Hair" and n.get("mesh") == 0 for n in doc["nodes"])
    ):
        raise ValueError("The card fallback must resolve to the Hair mesh and node")
    rows = []
    for mesh in doc["meshes"]:
        for pr in mesh["primitives"]:
            p, n, uv, t = [
                array(doc, blob, pr["attributes"][key])
                for key in ("POSITION", "NORMAL", "TEXCOORD_0", "TANGENT")
            ]
            ix = array(doc, blob, pr["indices"]).reshape(-1, 3)
            if not np.isfinite(np.c_[p, n, uv, t]).all() or not np.all(
                np.isin(t[:, 3], [-1, 1])
            ):
                raise ValueError("Invalid card tangent stream")
            if len(p) == 0 or np.min(np.linalg.norm(t[:, :3], axis=1)) < 0.99:
                raise ValueError("Missing mapped GLB tangents")
            a, b = (uv[ix[:, j]] - uv[ix[:, 0]] for j in (1, 2))
            e, f = (p[ix[:, j]] - p[ix[:, 0]] for j in (1, 2))
            det = a[:, 0] * b[:, 1] - b[:, 0] * a[:, 1]
            if np.any(np.abs(det) < 1e-12):
                raise ValueError("Degenerate deployed UV triangle")
            if not np.all(t[ix, 3] == np.sign(det)[:, None]):
                raise ValueError(
                    "An exported tangent has the wrong UV island handedness"
                )
            dv = (a[:, 0, None] * f - b[:, 0, None] * e) / det[:, None]
            # Bureau's strand_bsdf::direction computes cross(T, N) * handedness.
            axis = unit(np.cross(t[ix, :3], n[ix]) * t[ix, 3, None])
            geometric = unit(np.cross(e, f))
            projected = unit(dv - (dv * geometric).sum(1)[:, None] * geometric)
            dot = np.einsum("ij,ij->i", unit(axis.mean(1)), -projected)
            mat = doc["materials"][pr["material"]]
            if mat.get("extras", {}).get("bureau") != {
                "response": "strands",
                "family": "fitted",
            }:
                raise ValueError("Card material lost the Bureau strand response")
            atlas = mat["extras"]["bureau_atlas"]
            channels = json.loads(
                (dst / "atlases" / atlas / "channels.json").read_text()
            )
            if (
                channels["observed_after"] != "-v"
                or "baseColorTexture" not in mat["pbrMetallicRoughness"]
            ):
                raise ValueError(
                    "Hair material or measured atlas direction lost in export"
                )
            # On folded cards split normals need not follow the face normal.
            # Report those corners separately from the coordinate-frame contract.
            face_axis = unit(np.cross(t[ix, :3], geometric[:, None]) * t[ix, 3, None])
            corner = np.einsum("ijk,ik->ij", face_axis, -projected)
            rows.append(
                {
                    "material": mat["name"],
                    "triangles": len(ix),
                    "atlas": atlas,
                    "mapped_axis_positive_fraction": float((dot > 0).mean()),
                    "geometric_axis_positive_fraction": float((corner > 0).mean()),
                    "axis_dot_median": float(np.median(dot)),
                    "uv0_root_to_tip": "decreasing V",
                }
            )
    if not rows or sum(a["triangles"] for a in rows) > cfg.get(
        "max_card_triangles", 40000
    ):
        raise ValueError("Card triangle budget exceeded")
    if any(q["geometric_axis_positive_fraction"] < 0.99 for q in rows):
        raise ValueError(
            f"Exported card tangent axis disagrees with decreasing V: {rows}"
        )
    result = {
        "sha256": fingerprint(glb),
        "primitives": rows,
        "triangles": sum(a["triangles"] for a in rows),
    }
    json_file(dst / "card-readback.json", result)
    return result


def orient_tangents(path):
    """Set Mikk handedness from the UVs actually serialized by the Blender exporter.

    Blender 5.2 flips V on export but copies the bottom-origin bitangent sign.
    UV seams and mirrored islands are already split by Mikk. Refuse an ambiguous
    vertex instead of changing its tangent, geometry, or atlas coordinate.
    """
    path = Path(path)
    doc, source = read_glb(path)
    binary = bytearray(source)
    assigned = {}
    for mesh in doc["meshes"]:
        for pr in mesh["primitives"]:
            attr = pr["attributes"]
            ix = array(doc, binary, pr["indices"]).reshape(-1, 3)
            uv = array(doc, binary, attr["TEXCOORD_0"])[ix]
            sign = np.sign(np.linalg.det(uv[:, 1:] - uv[:, :1]))
            t = array(doc, binary, attr["TANGENT"])
            seen = assigned.setdefault(attr["TANGENT"], np.zeros(len(t), dtype="i1"))
            for s in (-1, 1):
                ids = np.unique(ix[sign == s])
                if np.any(seen[ids] == -s) or np.any(sign == 0):
                    raise ValueError(
                        "Card vertices must split opposing tangent islands"
                    )
                seen[ids] = s
                t[ids, 3] = s
    # Preserve the exporter's JSON and every non-tangent buffer byte.
    with path.open("rb+") as stream:
        stream.seek(12)
        (size,) = struct.unpack("<I", stream.read(4))
        stream.seek(28 + size)
        stream.write(binary)
