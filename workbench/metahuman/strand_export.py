"""Write Phase 5 SurfaceBinding records and neutral LSS center/radius streams."""

import json
from pathlib import Path

import numpy as np


def surface_bindings(tri, bary, offsets, frames):
    dtype = np.dtype([("triangle", "<u4"), ("bary", "<f4", 2), ("offset", "<f4", 3)])
    records = np.empty(offsets.shape[:2], dtype=dtype)
    records["triangle"] = tri[:, None]
    records["bary"] = bary[:, None]
    records["offset"] = np.einsum("nij,nkj->nki", frames, offsets)
    return records


def verify_motion(bindings, dna, root):
    from .cage_groom import fiber_vertices
    from .calibration import NativePerformer
    from .groom import unit
    from .performance import COUNT, FPS, performance

    root = Path(root)
    p = NativePerformer(bindings, dna, root)
    speech = json.loads((root / "speech.json").read_text())
    archive = np.load(root / "appearance/attachment.npz")
    groom = np.load(root / "appearance/groom.npz")
    hosts = groom["hosts"]
    bary = groom["bary"]
    if not (
        np.array_equal(hosts, archive["vertices"])
        and np.array_equal(bary, archive["barycentric"])
    ):
        raise ValueError("Renderer and exported strands have different hosts")
    centers = archive["center_efn"]
    # Centroids of the three authored ring vertices are the rendered fiber axis.
    rings = groom["coeff"].reshape(len(hosts), 3, 3, 3).astype(float).mean(2)
    maximum = 0.0
    for index in range(COUNT):
        raw, neck = performance(index / FPS, FPS, speech)
        xyz = p.evaluate(raw, neck)[0]["head"]
        a, b, c = xyz[hosts].transpose(1, 0, 2)
        e, f = b - a, c - a
        cross = np.cross(e, f)
        if (np.linalg.norm(cross, axis=1) < 1e-12).any():
            raise ValueError(f"Collapsed follicle triangle at frame {index}")
        basis = np.stack([e, f, unit(cross)], axis=2)
        roots = a + bary[:, :1] * e + bary[:, 1:] * f
        expected = roots[:, None] + np.einsum("nij,nkj->nki", basis, centers)
        actual = fiber_vertices(xyz, hosts, bary, rings, affine=True)
        error = np.linalg.norm(actual - expected, axis=2).max()
        if not np.isfinite(error) or error > 1e-7:
            raise ValueError(
                f"Strand export differs from rendered geometry at frame {index}"
            )
        maximum = max(maximum, float(error))
    result = {
        "frames": COUNT,
        "strands": len(hosts),
        "largest_center_error_mm": maximum * 1000,
    }
    (root / "appearance/strand-motion.json").write_text(json.dumps(result, indent=2))
    return result


def export(bindings, dna, root):
    from .groom import unit
    from .runtime import Runtime, Surface
    from .smoke import _mesh

    root = Path(root)
    rt = Runtime(bindings, dna)
    head = next(
        i
        for i in rt.reader.getMeshIndicesForLOD(0)
        if rt.reader.getMeshName(i).startswith("head_")
    )
    mesh = _mesh(Surface(rt.reader, head), rt, root / "lookdev").data
    face = np.load(root / "rest.npz")
    mesh.vertices.foreach_set("co", face["xyz"].astype("f4").ravel())
    mesh.update()
    mesh.calc_loop_triangles()
    mesh.calc_tangents()
    triangles = np.asarray([t.vertices[:] for t in mesh.loop_triangles])
    if not np.array_equal(triangles, face["triangles"]):
        raise ValueError("Head primitive triangle order changed")
    folder = root / "appearance"
    data = np.load(folder / "attachment.npz")
    ids, bar = data["triangle"], data["barycentric"]
    bary = np.c_[1 - bar.sum(1), bar]
    vertices = triangles[ids]
    loops = np.array([t.loops[:] for t in mesh.loop_triangles])[ids]
    t = unit(
        np.einsum(
            "ni,nij->nj", bary, np.asarray([l.tangent[:] for l in mesh.loops])[loops]
        )
    )
    n = unit(
        np.einsum(
            "ni,nij->nj",
            bary,
            np.asarray([l.vector[:] for l in mesh.corner_normals])[loops],
        )
    )
    t = unit(t - n * (n * t).sum(1)[:, None])
    sign = np.sign(
        np.einsum(
            "ni,ni->n", bary, np.asarray([l.bitangent_sign for l in mesh.loops])[loops]
        )
    )
    frames = np.stack((t, np.cross(n, t) * sign[:, None], n), axis=1)
    xyz = face["xyz"][vertices]
    e, f = xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0]
    offsets = np.einsum(
        "nij,nki->nkj",
        np.stack((e, f, unit(np.cross(e, f))), axis=1),
        data["center_efn"],
    )
    records = surface_bindings(ids, bar, offsets, frames)
    error = np.linalg.norm(
        offsets - np.einsum("nki,nij->nkj", records["offset"], frames), axis=-1
    ).max()
    if not np.isfinite(error) or error > 1e-7:
        raise ValueError("Rest tangent frame does not reproduce the authored centers")
    centers = offsets + np.einsum("ni,nij->nj", bary, xyz)[:, None]
    records.tofile(folder / "surface-binding.bin")
    centers.astype("<f4").tofile(folder / "strand-centers.bin")
    data["radius_m"].astype("<f4").tofile(folder / "strand-radii.bin")
    # Each index names the first sphere of one segment. Skip each strand tip
    # so the implicit next sphere can never be the root of another whisker.
    starts = np.arange(records.size, dtype="<u4").reshape(records.shape)[:, :-1].copy()
    starts.tofile(folder / "strand-segment-starts.bin")
    import hashlib

    result = {
        "lss": {
            "primitive_format": "SUCCESSIVE_IMPLICIT",
            "endcap_mode": "NONE",
            "segments": int(starts.size),
            "positions": "strand-centers.bin",
            "radii": "strand-radii.bin",
            "indices": "strand-segment-starts.bin",
            "index_format": "R32_UINT",
        },
        "surface_bindings": "surface-binding.bin",
        "triangle_indices_sha256": hashlib.sha256(
            triangles.astype("<u4").tobytes()
        ).hexdigest(),
        "strands": len(records),
        "centers_per_strand": records.shape[1],
        "surface_binding_stride": records.itemsize,
        "position_stride": 12,
        "radius_stride": 4,
        "units": "metres",
        "root_frame": "interpolated Mikk tangent, signed bitangent, normal",
        "roundtrip_max_mm": float(error * 1000),
        "topology": "Blender neutral LOD0 loop-triangle order",
    }
    (folder / "strand-export.json").write_text(json.dumps(result, indent=2))
    return result
