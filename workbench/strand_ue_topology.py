"""Compare UE native LOD0 position, polygon coverage and per-corner UVs with signed DNA."""

import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np


def read_topology(path):
    with Path(path).open("rb") as stream:
        count = int(np.fromfile(stream, "<i4", 1)[0])
        indices = np.fromfile(stream, "<i4", count).reshape(-1, 3)
        uv_count = int(np.fromfile(stream, "<i4", 1)[0])
        uvs = np.fromfile(stream, "<f4", uv_count * 2).reshape(-1, 3, 2)
        if count != uv_count or stream.read(1):
            raise ValueError("Native triangle/UV stream has inconsistent lengths")
    return indices, uvs


def compare(floor, target_dir):
    from .metahuman.runtime import Runtime

    floor, target_dir = map(Path, (floor, target_dir))
    config = json.loads((floor / "case.json").read_text())
    report = json.loads((target_dir / "target.json").read_text())
    rt = Runtime(config["bindings"], floor / config["dna_name"])
    d = rt.reader
    signed, ue_uv = read_topology(target_dir / "SignedHead.bin.topology")
    template, template_uv = read_topology(target_dir / "SKM_Face.bin.topology")
    positions = np.fromfile(target_dir / "SignedHead.bin", "<f4")[1:]
    oracle = np.fromfile(target_dir / "signed-target.f32", "<f4")
    native = {d.getMeshName(i).split("_lod")[0]: i for i in d.getMeshIndicesForLOD(0)}
    stream = {
        "signed_positions_bit_identical": bool(np.array_equal(positions, oracle)),
        "native_indices_bit_identical": bool(np.array_equal(template, signed)),
        "native_uv0_bit_identical": bool(np.array_equal(template_uv, ue_uv)),
        "native_triangle_count": len(signed),
        "sections": {},
    }
    offs = 0
    for name in report["mesh_order"]:
        i = native[name]
        width = d.getVertexPositionCount(i)
        layout = np.asarray(d.getVertexLayoutPositionIndices(i))
        tlayout = np.asarray(d.getVertexLayoutTextureCoordinateIndices(i))
        uv = np.array(
            [
                d.getVertexTextureCoordinate(i, k)
                for k in range(d.getVertexTextureCoordinateCount(i))
            ]
        )
        # UE unwraps each DNA polygon into triangles. The two diagonals of a quad
        # are equivalent; compare all boundaries, signed vertex identities and UV corners.
        lookup = defaultdict(list)
        face_sizes = []
        for f in range(d.getFaceCount(i)):
            loops = np.asarray(d.getFaceVertexLayoutIndices(i, f))
            face = layout[loops]
            face_sizes.append(len(face))
            for a, b, c in combinations(range(len(face)), 3):
                ids = np.array([a, b, c])
                corners = face[ids]
                order = np.argsort(corners)
                lookup[tuple(corners[order])].append(
                    (f, uv[tlayout[loops[ids[order]]]])
                )
        mask = (signed[:, 0] >= offs) & (signed[:, 0] < offs + width)
        tri = signed[mask] - offs
        seen = Counter()
        missing = 0
        differences = []
        raw_differences = []
        for ids, actual in zip(tri, ue_uv[mask]):
            order = np.argsort(ids)
            hit = lookup.get(tuple(ids[order]))
            if not hit:
                missing += 1
                continue

            # Mirroring V is UE's image UV convention. Determine ambiguity from
            # full UV agreement, including seams, if more than one polygon shares IDs.
            def compare_uv(item, actual=actual, order=order):
                src = item[1].copy()
                src[:, 1] = 1 - src[:, 1]
                return float(np.max(np.abs(src - actual[order])))

            chosen = min(hit, key=compare_uv)
            seen[chosen[0]] += 1
            differences.append(compare_uv(chosen))
            raw_differences.append(float(np.max(np.abs(chosen[1] - actual[order]))))
        stream["sections"][name] = {
            "vertex_count": width,
            "triangle_count": len(tri),
            "dna_polygons": len(face_sizes),
            "triangle_ids_missing_from_dna_polygons": missing,
            "polygon_triangulation_count_mismatches": sum(
                seen[j] != n - 2 for j, n in enumerate(face_sizes)
            ),
            "uv_max_error_flip_v": max(differences, default=None),
            "uv_max_error_native_v": max(raw_differences, default=None),
            "uv_mismatch_triangles_flip_v": sum(q > 1e-5 for q in differences),
        }
        offs += width
    stream["verified"] = all(
        stream[key]
        for key in (
            "signed_positions_bit_identical",
            "native_indices_bit_identical",
            "native_uv0_bit_identical",
        )
    ) and all(
        section["triangle_ids_missing_from_dna_polygons"]
        == section["polygon_triangulation_count_mismatches"]
        == section["uv_mismatch_triangles_flip_v"]
        == 0
        for section in stream["sections"].values()
    )
    (target_dir / "topology.json").write_text(json.dumps(stream, indent=2))
    if not stream["verified"]:
        raise ValueError("Signed topology certification failed; inspect topology.json")
    return stream
