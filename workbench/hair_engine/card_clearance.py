"""Audit the native card tessellation and feathered scalp cap under five DNA poses."""

import argparse
import json
from pathlib import Path

import numpy as np

from ..strand_binding import frame, unit
from ..strand_lss import json_file
from ..trials import fingerprint, run_native
from .layered_optics import LAYERS


def move_rails(points, host, bary, triangles, rest, posed):
    n, k, c = points.shape[:3]
    tri = triangles[host.ravel()]
    weights = bary.reshape(-1, 3)
    foot = lambda p: np.einsum("ij,ijk->ik", weights, p[tri])
    rotation = frame(rest[tri]).transpose(0, 2, 1) @ frame(posed[tri])
    rails = points.transpose(0, 2, 1, 3).reshape(n * c, k, 3)
    rails = foot(posed)[:, None] + (rails - foot(rest)[:, None]) @ rotation
    return rails.reshape(n, c, k, 3).transpose(0, 2, 1, 3)


def vertex_normals(verts, tri):
    p = verts[tri]
    crossed = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    normal = np.zeros_like(verts)
    for i in range(3):
        np.add.at(normal, tri[:, i], crossed)
    return unit(normal)


def inspect(root):
    import bpy
    from mathutils.bvhtree import BVHTree

    root = Path(root)
    cfg = json.loads((root / "case.json").read_text())
    floor = Path(cfg["floor"])
    tri = np.load(floor / "lookdev/surface.npz")["triangles"]
    rest = np.load(floor / "poses/neutral.npz")["head"]
    cap = np.load(root / "cap-binding.npz")
    idx, cap_faces = cap["source_vertex"], cap["faces"]
    with np.load(root / "ribbon-rig.npz") as rig:
        surface, host, bary, layer = (
            rig[k] for k in ("surface", "rail_host", "rail_bary", "layer")
        )

    def tree(points, faces):
        return BVHTree.FromPolygons(
            points.reshape(-1, 3).tolist(), faces.tolist(), all_triangles=True
        )

    cards = []
    for j, name in enumerate(LAYERS):
        mesh = bpy.data.objects[name + " · ribbon strips"].data
        verts = np.empty(len(mesh.vertices) * 3, "f4")
        mesh.vertices.foreach_get("co", verts)
        if not np.array_equal(verts, surface[layer == j].ravel()):
            raise ValueError("Native card vertices disagree with the authoring mesh")
        mesh.calc_loop_triangles()
        tris = np.empty(len(mesh.loop_triangles) * 3, "i4")
        mesh.loop_triangles.foreach_get("vertices", tris)
        cards.append(tris.reshape(-1, 3))
    poses = {
        "neutral": rest,
        "turn": np.load(floor / "poses/head-turn-35.npz")["head"],
        "tilt": np.load(root / "poses/tilt.npy"),
        "speech": np.load(floor / "poses/speech.npz")["head"],
        "blink": np.load(floor / "poses/blink.npz")["head"],
    }
    if (
        cfg["dna_sha256"]
        != json.loads((root / "poses/tilt.json").read_text())["dna_sha256"]
    ):
        raise ValueError("Tilt belongs to another actor")
    rows = {}
    for name, posed in poses.items():
        head = tree(posed, tri)
        moved = (
            surface
            if name == "neutral"
            else move_rails(surface, host, bary, tri, rest, posed)
        )
        cap_xyz = (
            cap["rest"]
            if name == "neutral"
            else posed[idx] + cap["offset_m"] * vertex_normals(posed, tri)[idx]
        )
        meshes = [
            (label, moved[layer == j], cards[j]) for j, label in enumerate(LAYERS)
        ]
        meshes.append(("RootCap", cap_xyz, cap_faces))
        rows[name] = {}
        for label, verts, faces in meshes:
            overlap = tree(verts, faces).overlap(head)
            rows[name][label] = {
                "triangles": len(faces),
                "intersection_pairs": len(overlap),
                "witness_pairs": overlap[:12],
            }
    result = {
        "scene_sha256": fingerprint(bpy.data.filepath),
        "rig_sha256": fingerprint(root / "ribbon-rig.npz"),
        "poses": rows,
        "passed": all(
            x["intersection_pairs"] == 0 for v in rows.values() for x in v.values()
        ),
    }
    json_file(root / "card-clearance.json", result)
    return result


def check(root):
    return run_native(
        root / "cards.blend",
        "from workbench.hair_engine.card_clearance import inspect;inspect(sys.argv[-1])",
        [root],
        timeout=180,
        threads=4,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    check(p.parse_args().root)
