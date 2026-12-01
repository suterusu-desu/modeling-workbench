"""Carry photographic follicle locations between homologous DNA heads and requalify the strands."""

import tempfile
from pathlib import Path

import numpy as np

from ..hair_author.projection import Mesh
from ..strand_binding import rooted, transport
from ..strand_clearance import Probe
from .photo_fibers import qualify_groups


def curved_shaft(lines, length_scale, samples=13):
    """Use a cubic Bezier with measured launch and exit directions."""
    start, end = lines[:, :1], lines[:, -1:]
    length = np.linalg.norm(np.diff(lines, axis=1), axis=2).sum(1)[:, None, None]

    def tangent(vector):
        return vector / np.maximum(1e-12, np.linalg.norm(vector, axis=2, keepdims=True))

    c1 = start + tangent(lines[:, 1:2] - start) * length / 3
    c2 = end - tangent(end - lines[:, -2:-1]) * length / 3
    t = np.linspace(0, 1, samples)[None, :, None]
    bezier = (
        (1 - t) ** 3 * start
        + 3 * t * (1 - t) ** 2 * c1
        + 3 * (1 - t) * t * t * c2
        + t**3 * end
    )
    return (start + length_scale * (bezier - start)).astype("f4")


def rebind(source, root):
    source, root = Path(source), Path(root)
    with (
        np.load(source / "lookdev/surface.npz") as a,
        np.load(root / "lookdev/surface.npz") as b,
    ):
        if (
            a["triangles"].shape != b["triangles"].shape
            or a["xyz"].shape != b["xyz"].shape
        ):
            raise ValueError(
                "Facial follicle transfer requires matching topology and UVs"
            )
        # A nonplanar quad can change its Blender tessellation diagonal when its
        # rest shape changes. Only identical indexed, UV-matched hosts can bind.
        compatible = (a["triangles"] == b["triangles"]).all(1) & np.isclose(
            a["uv"], b["uv"], atol=1e-6
        ).all((1, 2))
        rest = a["xyz"]
        mesh = Mesh(b["xyz"], b["triangles"])
    rng = np.random.default_rng(98722)
    groups = {}
    with np.load(source / "facial-hair/attachment.npz") as strands:
        for key in strands.files:
            if not key.endswith("_host"):
                continue
            name = key[:-5]
            kept = compatible[strands[key]]
            if not kept.any():
                raise ValueError(f"No matching native triangle hosts for {name}")
            host, bind = strands[key][kept], strands[name + "_bind"][kept]
            if np.any(abs(bind[:, 2]) > 1e-7):
                raise ValueError("Expected follicles on the skin surface")
            r = strands[name + "_radius"][kept]
            lines = transport(strands[name][kept], host, bind, rest, mesh.xyz, mesh.tri)
            if name in ("Moustache", "Goatee", "JawStubble"):
                from scipy.spatial import cKDTree

                # Sample equal surface area around the measured follicles. Sampling
                # once per existing hair would amplify clusters on the same triangle.
                adjacent = np.flatnonzero(np.isin(mesh.tri, mesh.tri[host]).any(1))
                triangles = mesh.xyz[mesh.tri[adjacent]]
                area = np.linalg.norm(
                    np.cross(
                        triangles[:, 1] - triangles[:, 0],
                        triangles[:, 2] - triangles[:, 0],
                    ),
                    axis=1,
                )
                proposed = rng.choice(adjacent, 16 * len(host), p=area / area.sum())
                bary = rng.dirichlet([1, 1, 1], size=len(proposed))
                new_bind = np.column_stack((bary[:, 1:], np.zeros(len(bary))))
                roots = rooted(mesh.xyz, mesh.tri, proposed, new_bind)
                distance, near = cKDTree(lines[:, 0]).query(roots, k=3)
                tree = cKDTree(roots)
                separation = 0.00027
                keep = (
                    (distance[:, 0] >= separation)
                    & (distance[:, 0] < 0.0016)
                    & (distance[:, -1] < 0.003)
                )
                for i in range(len(roots)):
                    if keep[i]:
                        neighbors = np.asarray(
                            tree.query_ball_point(roots[i], separation), int
                        )
                        keep[neighbors[neighbors > i]] = False
                ids = near[keep, 0]
                weights = 1 / np.maximum(distance[keep], separation) ** 2
                weights /= weights.sum(1, keepdims=True)
                offsets = lines[near[keep]] - lines[near[keep], :1]
                copied = roots[keep, None] + np.einsum(
                    "ij,ijkd->ikd", weights, offsets
                ) * rng.uniform(0.70, 1.0, (len(ids), 1, 1))
                lines = curved_shaft(np.concatenate([lines, copied]), 0.78)
                host = np.r_[host, proposed[keep]]
                bind = np.concatenate([bind, new_bind[keep]])
                radius = np.clip(np.r_[r[:, 0], r[ids, 0]] * 0.52, 0.000026, 0.000046)
                r = radius[:, None] * np.linspace(1, 0.025, lines.shape[1]) ** 0.78
            groups[name] = lines, r, host, bind[:, :2]
    qualify_groups(
        root,
        mesh,
        groups,
        Probe(Path(tempfile.gettempdir()) / "workbench-strand-probe"),
    )
