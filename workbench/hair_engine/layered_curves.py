# SPDX-License-Identifier: MIT
"""Editable native Curves with pose-preserving macro → meso → fibre shape propagation."""

from pathlib import Path

import numpy as np

from ..strand_blender_nodes import GroomNodes, attribute, curve_object
from .layered_optics import LAYERS


def locations(obj, evaluated=False):
    import bpy

    if evaluated:
        obj = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    data = obj.data
    p = np.empty(len(data.points) * 3, "f4")
    data.position_data.foreach_get("vector", p)
    return p.reshape(len(data.curves), -1, 3)


def guide_deformer(target, guide, rows, knots, guide_knots, lanes=None, columns=5):
    # Each source exposes a saved point position in the same head-local frame.
    # Native position includes its own artist edits and its upstream modifier.
    attribute(target.data, "guide_local", "CURVE", "INT", rows)
    graph = GroomNodes()
    graph.tree.name = target.name + " · follow guide edits"
    graph.section("Native guide displacement", 0)
    source = graph.obj(guide)
    index = graph.node("GeometryNodeInputIndex", "Target knot").outputs[0]
    t = graph.math("DIVIDE", graph.math("MODULO", index, knots), knots - 1)
    sample = graph.math("MULTIPLY", t, guide_knots - 1)
    left = graph.math("FLOOR", sample)
    right = graph.math("MINIMUM", graph.math("ADD", left, 1), guide_knots - 1)
    first = graph.math("MULTIPLY", graph.named("guide_local", "INT"), guide_knots)
    if lanes is not None:
        attribute(target.data, "strip_lane", "CURVE", "FLOAT", np.asarray(lanes, "f4"))
        location = graph.math(
            "MULTIPLY",
            graph.math("ADD", graph.named("strip_lane", "FLOAT"), 1.0),
            (columns - 1) / 2,
        )
        col = graph.math("MINIMUM", graph.math("FLOOR", location), columns - 2)
        across = graph.math("SUBTRACT", location, col)

    def displacement(k):
        idx = graph.math("ADD", first, k)

        def delta(index):
            return graph.vec(
                "SUBTRACT",
                graph.sample(source, "position", "FLOAT_VECTOR", index),
                graph.sample(source, "author_rest", "FLOAT_VECTOR", index),
            )

        if lanes is None:
            return delta(idx)
        base = graph.math("ADD", graph.math("MULTIPLY", idx, columns), col)
        left_delta = delta(base)
        right_delta = delta(graph.math("ADD", base, 1))
        return graph.vec(
            "ADD",
            left_delta,
            graph.vec("SCALE", graph.vec("SUBTRACT", right_delta, left_delta), across),
        )

    lo, hi = displacement(left), displacement(right)
    blend = graph.math("SUBTRACT", sample, left)
    delta = graph.vec(
        "ADD", lo, graph.vec("SCALE", graph.vec("SUBTRACT", hi, lo), blend)
    )
    # A smooth compact ramp retains the exact follicle as an editor moves the guide.
    x = graph.math("MINIMUM", graph.math("MULTIPLY", t, 6.0), 1.0)
    ramp = graph.math(
        "MULTIPLY",
        graph.math("MULTIPLY", x, x),
        graph.math("SUBTRACT", 3.0, graph.math("MULTIPLY", 2.0, x)),
    )
    out = graph.place(graph.src, graph.vec("SCALE", delta, ramp))
    sink = graph.node("NodeGroupOutput", "Rooted curves")
    graph.tree.links.new(out, sink.inputs[0])
    graph.layout()
    mod = target.modifiers.new("Follow native guide edits", "NODES")
    mod.node_group = graph.tree


def install_curves(bound, guides, head, material, strips=None):
    import bpy

    def make(collection, name, p, r, kind, ids):
        ob = curve_object(name, p, r, material)
        bpy.context.scene.collection.objects.unlink(ob)
        collection.objects.link(ob)
        ob["scalp_role"] = kind
        ob.data.set_types(type="POLY")
        ob.data.surface = head
        ob.data.surface_uv_map = head.data.uv_layers.active.name
        attribute(ob.data, "source_row", "CURVE", "INT", ids)
        if kind != "fibres":
            ob.hide_render = True
            ob.hide_set(True)
            ob.show_in_front = True
        return ob

    def local(rows, source, n):
        lookup = np.full(n, -1, dtype="i4")
        lookup[source] = np.arange(len(source))
        idx = lookup[rows]
        if (idx < 0).any():
            raise ValueError(
                "A strand references a family in a different anatomical layer"
            )
        return idx

    def bindings(ob, g, sel):
        for suffix, field, typ in (
            ("_host", "host_triangle", "INT"),
            ("_bind", "root_binding", "FLOAT_VECTOR"),
            ("_lock", "lock_family", "INT"),
        ):
            attribute(ob.data, field, "CURVE", typ, bound[g + suffix][sel])
        uv = ob.data.attributes.get("surface_uv_coordinate") or ob.data.attributes.new(
            "surface_uv_coordinate", "FLOAT2", "CURVE"
        )
        uv.data.foreach_set("vector", bound[g + "_uv"][sel].astype("f4").ravel())

    meshes = {}
    for layer, g in enumerate(LAYERS):
        col = bpy.data.collections.new(g + " · scalp")
        bpy.context.scene.collection.children.link(col)
        mid = np.flatnonzero(guides["layer"] == layer)
        mac = np.flatnonzero(guides["macro_layer"] == layer)
        if not len(mid) or not len(mac):
            raise ValueError("Missing anatomical guide layer " + g)
        macro = guides["macro"][mac]
        meso = guides["meso"][mid]

        def author(tag, p, ids, collection=col, name=g):
            ob = make(
                collection,
                name + " · " + tag,
                p,
                np.full(p.shape[:2], 0.00010, "f4"),
                tag,
                ids,
            )
            attribute(ob.data, "author_rest", "POINT", "FLOAT_VECTOR", p)
            return ob

        broad = author("macro", macro, mac)
        guide = author("meso", meso, mid)
        attribute(guide.data, "macro_family", "CURVE", "INT", guides["parent"][mid])
        owners = local(guides["parent"][mid], mac, len(guides["macro"]))
        if strips is None:
            guide_deformer(guide, broad, owners, meso.shape[1], macro.shape[1])
        else:
            guide_deformer(
                broad,
                strips[g],
                np.arange(len(mac)),
                macro.shape[1],
                macro.shape[1],
                np.zeros(len(mac)),
            )
            guide_deformer(
                guide,
                strips[g],
                owners,
                meso.shape[1],
                macro.shape[1],
                guides["lane"][mid],
            )
        physical = make(
            col, g, bound[g], bound[g + "_radius"], "fibres", np.arange(len(bound[g]))
        )
        bindings(physical, g, slice(None))
        attribute(
            physical.data,
            "strand_id",
            "CURVE",
            "INT",
            bound[g + "_strand_id"]
            if g + "_strand_id" in bound
            else np.arange(len(bound[g])),
        )
        for j in range(3):
            attribute(
                physical.data,
                "guide_" + str(j),
                "CURVE",
                "INT",
                bound[g + "_ids"][:, j],
            )
        attribute(
            physical.data,
            "guide_weights",
            "CURVE",
            "FLOAT_VECTOR",
            bound[g + "_weights"],
        )
        guide_deformer(
            physical,
            guide,
            local(bound[g + "_lock"], mid, len(guides["meso"])),
            bound[g].shape[1],
            meso.shape[1],
        )
        runtime = np.flatnonzero(np.isin(bound["Guides_lock"], mid))
        if len(runtime):
            obj = make(
                col,
                g + " · simulation",
                bound["Guides"][runtime],
                bound["Guides_radius"][runtime],
                "simulation",
                runtime,
            )
            bindings(obj, "Guides", runtime)
            guide_deformer(
                obj,
                guide,
                local(bound["Guides_lock"][runtime], mid, len(guides["meso"])),
                bound["Guides"].shape[1],
                meso.shape[1],
            )
        meshes[g] = physical
    bpy.context.view_layer.update()
    return meshes


def verify_native(root):
    import bpy

    root = Path(root)
    owners = {}
    with (
        np.load(root / "bound.npz") as bound,
        np.load(root / "layer-guides.npz") as guides,
    ):
        for i, g in enumerate(LAYERS):
            physical = bpy.data.objects[g]
            if not np.array_equal(
                locations(physical, True), bound[g]
            ) or not np.array_equal(locations(physical), bound[g]):
                raise ValueError(
                    "Reopened evaluated physical curve differs from export in " + g
                )
            rad = np.empty(bound[g + "_radius"].size, "f4")
            physical.data.attributes["radius"].data.foreach_get("value", rad)
            if not np.array_equal(
                rad.reshape(bound[g].shape[:2]), bound[g + "_radius"]
            ):
                raise ValueError("Physical radius differs in " + g)
            for field, suffix, key, dtype in (
                ("host_triangle", "_host", "value", "i4"),
                ("root_binding", "_bind", "vector", "f4"),
                ("surface_uv_coordinate", "_uv", "vector", "f4"),
                ("lock_family", "_lock", "value", "i4"),
                ("guide_weights", "_weights", "vector", "f4"),
            ):
                expected = bound[g + suffix]
                actual = np.empty(expected.size, dtype)
                physical.data.attributes[field].data.foreach_get(key, actual)
                if not np.array_equal(actual.reshape(expected.shape), expected):
                    raise ValueError("Native attribute " + field + " differs in " + g)
            for key, spec in (("meso", "layer"), ("macro", "macro_layer")):
                ob = bpy.data.objects[g + " · " + key]
                if not np.array_equal(
                    locations(ob, True), guides[key][guides[spec] == i]
                ):
                    raise ValueError("Reopened author guide differs in " + g)
            owners[g] = len(physical.data.curves)
    return owners


def prove_live_edit(root):
    """Temporarily move three macro control points in a reopened scene and measure the evaluated family."""
    import bpy

    group = LAYERS[2]
    obj = bpy.data.objects[group]
    card = bpy.data.objects.get(group + " · ribbon strips")
    broad = bpy.data.objects[group + " · macro"]
    with (
        np.load(Path(root) / "layer-guides.npz") as guides,
        np.load(Path(root) / "bound.npz") as bound,
    ):
        life = guides["parent"][bound[group + "_lock"]]
        owner = int(np.argmax(np.bincount(life)))
        local = int(
            np.flatnonzero(np.flatnonzero(guides["macro_layer"] == 2) == owner)[0]
        )
    xyz = locations(broad)
    count = xyz.shape[1]
    points = [local * count + k for k in range(count // 2 - 2, count // 2 + 3)]
    if card:
        points = [5 * i + column for i in points for column in range(5)]
        data, coordinate = card.data.vertices, "co"
    else:
        data, coordinate = broad.data.position_data, "vector"
    source = card or broad
    saved = [getattr(data[i], coordinate).copy() for i in points]
    original = locations(obj, True)
    for i, p in zip(points, saved, strict=True):
        setattr(data[i], coordinate, (p.x, p.y, p.z + 0.002))
    source.data.update_tag()
    bpy.context.view_layer.update()
    moved = locations(obj, True)
    err = np.linalg.norm(moved - original, axis=-1)
    changed = err.max(axis=1) > 1e-7
    if (
        not np.all(changed == (life == owner))
        or np.any(err[:, 0])
        or err.max() < 0.0005
    ):
        raise ValueError(
            "Live geometry edit leaked, detached a root or failed to move its family"
        )
    for i, p in zip(points, saved, strict=True):
        setattr(data[i], coordinate, p)
    source.data.update_tag()
    bpy.context.view_layer.update()
    if not np.array_equal(original, locations(obj, True)):
        raise ValueError(
            "Restoring native guide points did not restore the physical shafts"
        )
    return {
        "layer": group,
        "edited_object": source.name,
        "macro": owner,
        "guide_edit_mm": 2.0,
        "max_fibre_motion_mm": float(err.max() * 1000),
        "affected_physical_fibres": int(changed.sum()),
        "affected_unowned_fibres": int(changed[life != owner].sum()),
        "root_motion_mm": float(err[:, 0].max() * 1000),
        "restored_positions_exact": True,
    }


def readback(root, output):
    import bpy

    root, output = Path(root), Path(output)
    if output.resolve() == (root / "layer-guides.npz").resolve():
        raise ValueError("Write edited guides to a new archive before requalification")
    with np.load(root / "layer-guides.npz") as archive:
        results = dict(archive)
    for i, g in enumerate(LAYERS):
        for name, spec in (("macro", "macro_layer"), ("meso", "layer")):
            rows = np.flatnonzero(results[spec] == i)
            edited = locations(bpy.data.objects[g + " · " + name], True)
            if edited.shape != results[name][rows].shape or not np.array_equal(
                edited[:, 0], results[name][rows, 0]
            ):
                raise ValueError(
                    "Author edits must preserve follicle roots and guide topology"
                )
            results[name][rows] = edited
    np.savez(output, **results)
