"""Editable two-level clump and tip taper modifiers on existing artist curves."""

from pathlib import Path

import numpy as np

from ..strand_binding import GROUPS
from ..strand_blender_nodes import GroomNodes, attribute, curve_object


def families(lines, seed, macro_size, fine_size):
    from scipy.spatial import cKDTree

    rng = np.random.default_rng(seed)
    feature = np.concatenate(
        (lines[:, 0], 0.62 * lines[:, len(lines[0]) // 2], 0.38 * lines[:, -1]), axis=1
    )
    indices = rng.permutation(len(lines))
    macro = indices[: max(1, len(lines) // macro_size)]
    m = macro[cKDTree(feature[macro]).query(feature)[1]]
    f = m.copy()
    for label in np.unique(m):
        ids = np.flatnonzero(m == label)
        seeds = rng.choice(ids, size=max(1, len(ids) // fine_size), replace=False)
        f[ids] = seeds[cKDTree(feature[seeds]).query(feature[ids])[1]]
    return m.astype("i4"), f.astype("i4")


def prepare(root):
    root = Path(root)
    dst = root / "artist"
    packet = {}
    with np.load(dst / "fitted.npz") as f:
        for i, k in enumerate(GROUPS[:-1]):
            a, b = families(f[k], 410 + i, 96 if i == 0 else 45, 13 if i == 0 else 7)
            packet[k + "_macro"] = a
            packet[k + "_fine"] = b
    np.savez(dst / "families.npz", **packet)


def modifier(obj):
    g = GroomNodes()
    g.tree.name = "Artist locks • two clump scales and tapered tips"
    geom = g.src
    position = g.node("GeometryNodeInputPosition", "Existing artist shafts").outputs[0]
    u = g.node("GeometryNodeSplineParameter", "Root to tip").outputs["Factor"]
    # Start at precisely zero. Relax at the last stations to keep staggered tips.
    ramp = g.math("MINIMUM", g.math("MULTIPLY", u, 4.5), 1.0)
    fall = g.math("SUBTRACT", 1.0, g.math("MULTIPLY", g.math("POWER", u, 5.0), 0.21))
    envelope = g.math("MULTIPLY", ramp, fall)
    for name, amount in [("Macro lock", 0.53), ("Fine lock", 0.39)]:
        g.section(name, 0 if name.startswith("Macro") else 900)
        idx = g.named(name, "INT")
        target = g.guide_point(u, idx)
        offset = g.vec(
            "SCALE",
            g.vec("SUBTRACT", target, position),
            g.math("MULTIPLY", envelope, amount),
        )
        geom = g.place(geom, offset)
    g.section("Tip taper", 1750)
    radius = g.node(
        "GeometryNodeSetCurveRadius", "Preserve shaft gauge and feather tips"
    )
    g.link(radius, "Curve", geom)
    g.link(
        radius,
        "Radius",
        g.math(
            "MULTIPLY",
            g.named("Artist radius", "FLOAT"),
            g.math("SUBTRACT", 1.0, g.math("MULTIPLY", g.math("POWER", u, 3.0), 0.38)),
        ),
    )
    output = g.node("NodeGroupOutput", "Finalist curves")
    g.link(output, 0, radius.outputs[0])
    g.layout()
    mod = obj.modifiers.new("Clump and feather", "NODES")
    mod.node_group = g.tree


def evaluate(root):
    import bpy

    from .finalist_studio import black_hair

    root = Path(root)
    dst = root / "artist"
    bpy.ops.wm.read_factory_settings(use_empty=True)
    mat = black_hair(True)
    result = {}
    with np.load(dst / "families.npz") as maps, np.load(dst / "fitted.npz") as disk:
        for k in GROUPS[:-1]:
            line, r = disk[k], disk[k + "_radius"]
            obj = curve_object(k, line, r, mat)
            obj.data.set_types(type="POLY")
            attribute(obj.data, "Artist radius", "POINT", "FLOAT", r)
            for suffix, label in [("_macro", "Macro lock"), ("_fine", "Fine lock")]:
                attribute(obj.data, label, "CURVE", "INT", maps[k + suffix])
            modifier(obj)
            bpy.context.view_layer.update()
            geo = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
            if len(geo.position_data) != line.shape[0] * line.shape[1]:
                raise ValueError("Node graph changed strand topology")
            pos = np.empty_like(line)
            radius = np.empty_like(r)
            geo.position_data.foreach_get("vector", pos.ravel())
            geo.attributes["radius"].data.foreach_get("value", radius.ravel())
            if (
                np.max(abs(pos[:, 0] - line[:, 0])) > 1e-6
                or np.mean(abs(pos - line)) < 1e-7
            ):
                raise ValueError("Clumping lost roots or failed to move shafts")
            result.update(
                {
                    k: pos,
                    k + "_radius": radius,
                    k + "_host": disk[k + "_host"],
                    k + "_bind": disk[k + "_bind"],
                }
            )
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(dst / "artist-locks.blend"), compress=True)
    np.savez(dst / "evaluated.npz", **result)
