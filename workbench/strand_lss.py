"""Write a bureau.groom/1 line mesh and the three standalone RTXCR glTFs."""

import argparse
import hashlib
import heapq
import json
import struct
from pathlib import Path

import numpy as np

from .strand_binding import GROUPS

MATERIAL = {
    "baseColor": [0.025, 0.020, 0.017],
    "melanin": 0.82,
    "melaninRedness": 0.15,
    "longitudinalRoughness": 0.32,
    "azimuthalRoughness": 0.34,
    "diffuseReflectionWeight": 0.04,
    "diffuseReflectionTint": [0.012, 0.009, 0.008],
    "ior": 1.55,
    "cuticleAngle": 3.0,
}


def guide_neighbours(v, triangles, data):
    """Three closest guide follicles by edge-path distance, with exact within-face shortcuts."""
    from scipy.sparse import csr_matrix

    n = len(v)
    edges = np.unique(
        np.sort(triangles[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0
    )
    edges = np.vstack((edges, edges[:, ::-1]))
    graph = csr_matrix(
        (np.linalg.norm(v[edges[:, 0]] - v[edges[:, 1]], axis=1), edges.T), (n, n)
    )
    roots = data["Guides"][:, 0]
    faces = data["Guides_host"]
    best = [{} for _ in range(n)]
    heap = []
    by_face = {}
    for guide, (root, face) in enumerate(zip(roots, faces, strict=True)):
        by_face.setdefault(int(face), []).append(guide)
        for vert in triangles[face]:
            heap.append((float(np.linalg.norm(root - v[vert])), int(vert), guide))
    heapq.heapify(heap)
    while heap:
        d, vert, guide = heapq.heappop(heap)
        if guide in best[vert] or len(best[vert]) == 3:
            continue
        best[vert][guide] = d
        for j in range(graph.indptr[vert], graph.indptr[vert + 1]):
            other = graph.indices[j]
            if len(best[other]) < 3 and guide not in best[other]:
                heapq.heappush(heap, (d + graph.data[j], other, guide))
    result = {}
    for name in GROUPS[:-1]:
        ids = np.empty((len(data[name]), 3), "u4")
        weights = np.empty((len(ids), 3), "f4")
        for i, (face, p) in enumerate(
            zip(data[name + "_host"], data[name][:, 0], strict=True)
        ):
            ds = {
                g: float(np.linalg.norm(p - roots[g]))
                for g in by_face.get(int(face), ())
            }
            for vert in triangles[face]:
                off = float(np.linalg.norm(p - v[vert]))
                for g, d in best[vert].items():
                    ds[g] = min(ds.get(g, np.inf), d + off)
            if len(ds) < 3:
                raise ValueError("Fewer than three connected scalp guides")
            selected = sorted(ds, key=lambda g: (ds[g], g))[:3]
            ids[i] = selected
            w = 1 / np.maximum([ds[g] for g in selected], 1.0e-8) ** 2
            weights[i] = w / w.sum()
        result[name] = (ids, weights)
    return result


def yup(p):
    return np.stack((p[..., 0], p[..., 2], -p[..., 1]), axis=-1)


def head_capsule(vertices, triangles, eyes):
    """Fit the runtime head collider inside the cranial section above the iris line."""
    from .strand_binding import Surface

    span = np.linalg.norm(eyes[0] - eyes[1])
    z = eyes[:, 2].mean() + span * 0.49
    section = vertices[abs(vertices[:, 2] - z) < span * 0.1]
    low, high = np.quantile(section[:, 0], [0.025, 0.975])
    endpoints = np.array(
        [[x, eyes[:, 1].mean(), z] for x in np.linspace(low, high, 6)[2:4]]
    )
    samples = np.linspace(*endpoints, 65)
    surface = Surface(vertices, triangles)
    ids, feet, _ = surface.nearest(samples)
    delta = samples - feet
    if np.any((delta * surface.normals[ids]).sum(1) >= 0):
        raise ValueError("Simulation capsule axis lies outside the native cranium")
    return {
        "joint": "head",
        "space": "neutral mesh Y-up metres; apply joint skinning matrix",
        "a": yup(endpoints[0]).tolist(),
        "b": yup(endpoints[1]).tolist(),
        "radius_m": float(np.linalg.norm(delta, axis=1).min() * 0.92),
    }


def json_file(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8")


class LineAsset:
    def __init__(self, materials=None):
        self.bin = bytearray()
        self.doc = {
            "asset": {"version": "2.0", "generator": "modeling-workbench"},
            "extensionsUsed": ["NV_materials_hair"],
            "buffers": [],
            "bufferViews": [],
            "accessors": [],
            "materials": [],
            "meshes": [],
            "nodes": [],
            "scenes": [{"nodes": []}],
            "scene": 0,
        }
        for name, params in materials or [
            ("Charcoal", MATERIAL),
            (
                "Weathered silver",
                {**MATERIAL, "melanin": 0.22, "baseColor": [0.26, 0.23, 0.21]},
            ),
        ]:
            self.doc["materials"].append(
                {
                    "name": name,
                    "extensions": {"NV_materials_hair": params},
                    "pbrMetallicRoughness": {
                        "metallicFactor": 0,
                        "roughnessFactor": params["longitudinalRoughness"],
                        "baseColorFactor": [*params["baseColor"], 1],
                    },
                }
            )

    def array(self, data, *, indices=False, bounds=False):
        arr = np.asarray(data)
        if arr.dtype.kind == "u":
            dtype, component = "<u4", 5125
        else:
            dtype, component = "<f4", 5126
        arr = np.ascontiguousarray(arr, dtype=dtype)
        width = 1 if arr.ndim == 1 else arr.shape[1]
        self.bin.extend(b"\0" * (-len(self.bin) % 4))
        view = {
            "buffer": 0,
            "byteOffset": len(self.bin),
            "byteLength": arr.nbytes,
            "target": 34963 if indices else 34962,
        }
        accessor = {
            "bufferView": len(self.doc["bufferViews"]),
            "componentType": component,
            "count": len(arr),
            "type": ("SCALAR", "VEC2", "VEC3", "VEC4")[width - 1],
        }
        if bounds:
            accessor.update(
                min=arr.reshape(-1, width).min(0).tolist(),
                max=arr.reshape(-1, width).max(0).tolist(),
            )
        self.doc["bufferViews"].append(view)
        self.doc["accessors"].append(accessor)
        self.bin.extend(memoryview(arr).cast("B"))
        return len(self.doc["accessors"]) - 1

    def group(self, name, data, bindings, *, portable, first_strand, material_ids=None, rigid_to_host=False):
        p = data[name]
        n, k = p.shape[:2]
        pr = []
        if material_ids is None:
            material_ids = (
                data[name + "_silver"].astype("i4")
                if name != "Guides"
                else np.zeros(n, "i4")
            )
        if (
            np.shape(material_ids) != (n,)
            or np.min(material_ids) < 0
            or np.max(material_ids) >= len(self.doc["materials"])
        ):
            raise ValueError("Invalid strand material partition")
        for material in np.unique(material_ids).tolist():
            ids = np.flatnonzero(material_ids == material).astype("u4")
            if not len(ids):
                continue
            # RTXCR's standalone reference repeats adjacent segment endpoints in a nonindexed line list.
            pattern = (
                np.column_stack((np.arange(k - 1), np.arange(1, k))).ravel()
                if portable
                else np.arange(k)
            )
            count = len(pattern)
            pos = yup(p[ids][:, pattern]).reshape(-1, 3)
            uv = data[name + "_uv"][ids].copy()
            uv[:, 1] = 1 - uv[:, 1]
            attrs = {
                "POSITION": self.array(pos, bounds=True),
                "_RADIUS": self.array(data[name + "_radius"][ids][:, pattern].ravel()),
                "TEXCOORD_0": self.array(np.repeat(uv, count, axis=0)),
            }
            group = {"attributes": attrs, "mode": 1, "material": material}
            if not portable:
                host = data[name + "_host"][ids]
                if host.dtype.kind not in "iu" or host.min() < 0 or host.max() > 0xFFFFFFFF:
                    raise ValueError("Host triangle indices must fit unsigned 32-bit integers")
                per_strand = {
                    "_STRAND": ids + first_strand,
                    "_HOST": host.astype("u4", copy=False),
                    "_BIND": data[name + "_bind"][ids],
                }
                if name != "Guides" and not rigid_to_host:
                    per_strand["_GUIDES"] = bindings[0][ids]
                    per_strand["_GUIDE_WEIGHTS"] = bindings[1][ids]
                for key, suffix in (
                    ("_LAYER", "_layer"),
                    ("_ROUGHNESS", "_roughness"),
                    ("_PIGMENT", "_pigment"),
                    ("_FAMILY", "_export_family"),
                ):
                    if name + suffix in data:
                        per_strand[key] = data[name + suffix][ids]
                for key, values in per_strand.items():
                    attrs[key] = self.array(np.repeat(values, count, axis=0))
                start = (np.arange(len(ids), dtype="u4") * k)[:, None] + np.arange(
                    k - 1, dtype="u4"
                )
                group["indices"] = self.array(
                    np.stack((start, start + 1), axis=-1).ravel(), indices=True
                )
            pr.append(group)
        node = len(self.doc["nodes"])
        self.doc["nodes"].append({"name": name, "mesh": len(self.doc["meshes"])})
        self.doc["meshes"].append({"name": name, "primitives": pr})
        if name == "Guides":
            self.doc["scenes"].append({"name": "Simulation guides", "nodes": [node]})
        else:
            self.doc["scenes"][0]["nodes"].append(node)

    def save(self, path):
        self.doc["buffers"] = [{"byteLength": len(self.bin)}]
        if path.suffix == ".gltf":
            self.doc["buffers"][0]["uri"] = path.with_suffix(".bin").name
            path.with_suffix(".bin").write_bytes(self.bin)
            json_file(path, self.doc)
        else:
            header = json.dumps(
                self.doc, separators=(",", ":"), allow_nan=False
            ).encode()
            header += b" " * (-len(header) % 4)
            self.bin.extend(b"\0" * (-len(self.bin) % 4))
            with path.open("wb") as f:
                f.write(
                    struct.pack(
                        "<4sIIII",
                        b"glTF",
                        2,
                        28 + len(header) + len(self.bin),
                        len(header),
                        0x4E4F534A,
                    )
                )
                f.write(header)
                f.write(struct.pack("<II", len(self.bin), 0x004E4942))
                f.write(self.bin)


def export(
    arm,
    rest,
    config,
    *,
    bindings=None,
    materials=None,
    material_ids=None,
    portable_guides=False,
    groups=GROUPS,
    material_extras=None,
):
    arm = Path(arm)
    with np.load(arm / "bound.npz") as loaded:
        data = dict(loaded)
    guide = (
        bindings
        if bindings is not None
        else guide_neighbours(rest["xyz"], rest["triangles"], data)
    )
    if material_ids is None:
        material_ids = {}
    folder = arm / "rtxcr"
    folder.mkdir(exist_ok=True)
    combined = LineAsset(materials)

    tri_hash = hashlib.sha256(rest["triangles"].astype("<u4").tobytes()).hexdigest()

    def metadata(asset):
        asset.doc["asset"]["extras"] = {
            "dnaSHA256": config["dnaSHA256"],
            "trianglesSHA256": tri_hash,
        }
        if material_extras is not None:
            for item, extra in zip(
                asset.doc["materials"], material_extras, strict=True
            ):
                item["extras"] = extra

    metadata(combined)
    summary = {}
    offset = 0
    for name in groups:
        shape = data[name].shape
        summary[name] = {
            "strands": shape[0],
            "pointsPerStrand": shape[1],
            "segments": shape[0] * (shape[1] - 1),
            "firstStrand": 0 if name == "Guides" else offset,
        }
        combined.group(
            name,
            data,
            guide.get(name),
            portable=False,
            first_strand=summary[name]["firstStrand"],
            material_ids=material_ids.get(name),
        )
        if name != "Guides" or portable_guides:
            portable = LineAsset(materials)
            metadata(portable)
            portable.group(
                name,
                data,
                None,
                portable=True,
                first_strand=0,
                material_ids=material_ids.get(name),
            )
            portable.save(folder / (name + ".gltf"))
        if name != "Guides":
            offset += shape[0]
    combined.save(arm / "groom.glb")
    manifest = {
        "schema": "bureau.groom/1",
        "geometry": "groom.glb",
        "units": "metres",
        "axis": "right-handed Y-up",
        "groups": summary,
        "renderStrands": offset,
        "renderSegments": sum(
            g["segments"] for k, g in summary.items() if k != "Guides"
        ),
        "guideCount": summary["Guides"]["strands"],
        "pointsPerGuide": summary["Guides"]["pointsPerStrand"],
        "head": {
            "dnaSHA256": config["dnaSHA256"],
            "mesh": "Head",
            "lod": 0,
            "triangleOrder": "native neutral Blender loop triangles",
            "trianglesSHA256": tri_hash,
            "binding": "p0 + e*(p1-p0) + f*(p2-p0) + n*unitNormal",
        },
        "guideInterpolation": config.get(
            "guideInterpolation",
            "three shortest root paths on the LOD0 surface graph, inverse distance squared",
        ),
        "lod": config["lod"],
        "simulation": config["simulation"],
        "collisionCapsules": config["collisionCapsules"],
        "fallbackMesh": "Hair",
        "fallbackIncluded": False,
        "encoding": "Bureau uint32 attribute profile. Core glTF exchange files live under rtxcr/.",
    }
    if "rootRadiusBoundsUm" in config:
        manifest["rootRadiusBoundsUm"] = config["rootRadiusBoundsUm"]
    if "physicalLayers" in config:
        manifest["physicalLayers"] = config["physicalLayers"]
    if portable_guides:
        manifest["rtxcrGuides"] = "rtxcr/Guides.gltf"
    json_file(arm / "groom.json", manifest)
    return manifest


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("rest", type=Path)
    cli.add_argument("arm", type=Path)
    cli.add_argument("config", type=Path)
    args = cli.parse_args()
    with np.load(args.rest) as rest:
        export(args.arm, rest, json.loads(args.config.read_text(encoding="utf8")))


if __name__ == "__main__":
    main()
