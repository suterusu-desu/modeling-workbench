"""Native Blender 5.2 Guide Interpolation and three-scale scalp clumping graph."""

from pathlib import Path
import json

import numpy as np

from ..strand_binding import GROUPS


def attribute(data, name, kind, domain, values):
    a = data.attributes.new(name, kind, domain)
    vector = kind == "FLOAT_VECTOR"
    a.data.foreach_set(
        "vector" if vector else "value",
        np.asarray(values, "i4" if kind == "INT" else "f4").ravel(),
    )


def graph(follicles, stations, corrector=None):
    import bpy

    tree = bpy.data.node_groups.new(
        "Photographic scalp | layered hair interpolation", "GeometryNodeTree"
    )
    for io in ("INPUT", "OUTPUT"):
        tree.interface.new_socket(
            name="Geometry", in_out=io, socket_type="NodeSocketGeometry"
        )
    count = 0

    def node(kind, label):
        nonlocal count
        n = tree.nodes.new(kind)
        n.label = label
        n.location = (220 * (count // 5), -180 * (count % 5))
        count += 1
        return n

    def feed(n, key, value):
        if isinstance(value, bpy.types.NodeSocket):
            tree.links.new(value, n.inputs[key])
        else:
            n.inputs[key].default_value = value

    def scalar(op, a, b):
        n = node("ShaderNodeMath", op.title())
        n.operation = op
        feed(n, 0, a)
        feed(n, 1, b)
        return n.outputs[0]

    def named(name, kind):
        n = node("GeometryNodeInputNamedAttribute", name)
        n.data_type = kind
        feed(n, "Name", name)
        return n.outputs["Attribute"]

    guide = node("NodeGroupInput", "Fitted photographic guides").outputs["Geometry"]
    reader = node("GeometryNodeObjectInfo", "Registered follicles")
    feed(reader, "Object", follicles)
    points = node("GeometryNodeMeshToPoints", "Use measured root locations")
    feed(points, "Mesh", reader.outputs["Geometry"])
    family = named("family", "INT")
    interp = node(
        "GeometryNodeInterpolateCurves", "Interpolate each fitted guide family"
    )
    for k, v in (
        ("Guide Curves", guide),
        ("Guide Group ID", family),
        ("Points", points.outputs["Points"]),
        ("Point Group ID", family),
        ("Max Neighbors", 1),
    ):
        feed(interp, k, v)
    geom = interp.outputs["Curves"]
    factor = node("GeometryNodeSplineParameter", "Normalized shaft length").outputs[
        "Factor"
    ]

    def offset(geometry, attr, weight, title):
        move = node("ShaderNodeVectorMath", title)
        move.operation = "SCALE"
        feed(move, 0, named(attr, "FLOAT_VECTOR"))
        feed(move, "Scale", weight)
        setpos = node("GeometryNodeSetPosition", title)
        feed(setpos, "Geometry", geometry)
        feed(setpos, "Offset", move.outputs["Vector"])
        return setpos.outputs["Geometry"]

    # Gradual convergence at three distances leaves broad, legible gaps between
    # primary locks while distributing individual staggered ends across each.
    for attr, exp, title in (
        ("macro_pull", 0.72, "Macro lock convergence"),
        ("medium_pull", 1.25, "Medium ribbon convergence"),
        ("micro_pull", 2.8, "Tapered micro clumps"),
        ("fly_offset", 1.75, "Loose escaping tips"),
    ):
        geom = offset(geom, attr, scalar("POWER", factor, exp), title)
    # Make room for an actual coarse shaft emerging from each measured follicle.
    bell = scalar(
        "MULTIPLY", factor, scalar("POWER", scalar("SUBTRACT", 1.0, factor), 8.0)
    )
    geom = offset(
        geom,
        "surface_normal",
        scalar("MULTIPLY", bell, 0.051),
        "Seat the shaft out of its follicle",
    )
    trim = node("GeometryNodeTrimCurve", "Individually feather the lock ends")
    feed(trim, "Curve", geom)
    feed(trim, "End", named("finish", "FLOAT"))
    resample = node("GeometryNodeResampleCurve", "Equal arc stations")
    feed(resample, "Curve", trim.outputs["Curve"])
    feed(resample, "Count", stations)
    radius = scalar(
        "MULTIPLY",
        named("root_radius", "FLOAT"),
        scalar(
            "SUBTRACT", 1.0, scalar("MULTIPLY", scalar("POWER", factor, 3.0), 0.967)
        ),
    )
    geometry = resample.outputs["Curve"]
    if corrector:
        reader = node("GeometryNodeObjectInfo", "Native pose clearance")
        feed(reader, "Object", corrector)
        point = node("GeometryNodeCurveOfPoint", "Native arc station")
        sample = node(
            "GeometryNodeSampleIndex", "Sample swept-radius clearance displacement"
        )
        sample.data_type = "FLOAT_VECTOR"
        sample.domain = "POINT"
        feed(sample, "Geometry", reader.outputs["Geometry"])
        feed(
            sample,
            "Value",
            node("GeometryNodeInputPosition", "Measured offset").outputs[0],
        )
        feed(
            sample,
            "Index",
            scalar(
                "ADD",
                scalar("MULTIPLY", named("follicle_id", "INT"), stations),
                point.outputs["Index in Curve"],
            ),
        )
        correction = node("GeometryNodeSetPosition", "Keep shafts clear of native skin")
        feed(correction, "Geometry", geometry)
        feed(correction, "Offset", sample.outputs["Value"])
        geometry = correction.outputs["Geometry"]
    setrad = node("GeometryNodeSetCurveRadius", "Physical root-to-tip radius")
    feed(setrad, "Curve", geometry)
    feed(setrad, "Radius", radius)
    sink = node("NodeGroupOutput", "Evaluated layered hair")
    feed(sink, "Geometry", setrad.outputs["Curve"])
    return tree


def synthesize(out, *, seat=False):
    import bpy

    out = Path(out)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    with np.load(out / "follicles.npz") as f:
        guides = f["guides"]
        roots = f["root"]
        mesh = bpy.data.meshes.new("Bound scalp follicles")
        mesh.vertices.add(len(roots))
        mesh.vertices.foreach_set("co", roots.astype("f4").ravel())
        mesh.update()
        follicle = bpy.data.objects.new(mesh.name, mesh)
        bpy.context.collection.objects.link(follicle)
        for key in (
            "family",
            "macro_pull",
            "medium_pull",
            "micro_pull",
            "fly_offset",
            "surface_normal",
            "root_radius",
            "finish",
        ):
            v = f[key]
            attribute(
                mesh,
                key,
                "INT"
                if key == "family"
                else "FLOAT_VECTOR"
                if v.ndim == 2
                else "FLOAT",
                "POINT",
                v,
            )
        attribute(mesh, "follicle_id", "INT", "POINT", np.arange(len(roots)))
        c = bpy.data.hair_curves.new("Photographic rooted guides")
        c.add_curves([guides.shape[1]] * len(guides))
        c.set_types(type="POLY")
        c.position_data.foreach_set("vector", guides.astype("f4").ravel())
        attribute(c, "family", "INT", "CURVE", np.arange(len(guides)))
        obj = bpy.data.objects.new("Scalp groom | editable", c)
        bpy.context.collection.objects.link(obj)
        corrector = None
        if seat:
            offsets = np.load(out / "shaft-correction.npy")
            if offsets.shape != (len(roots), guides.shape[1], 3) or np.any(
                offsets[:, 0] != 0
            ):
                raise ValueError("Invalid root-fixed shaft correction")
            field = bpy.data.meshes.new("Four-pose clearance offsets")
            field.vertices.add(len(roots) * guides.shape[1])
            field.vertices.foreach_set("co", offsets.ravel())
            field.update()
            corrector = bpy.data.objects.new(field.name, field)
            bpy.context.collection.objects.link(corrector)
        mod = obj.modifiers.new("Photographic layered groom", "NODES")
        mod.node_group = graph(follicle, guides.shape[1], corrector)
        bpy.context.view_layer.update()
        bpy.context.preferences.filepaths.save_version = 0
        bpy.ops.wm.save_as_mainfile(
            filepath=str(out / "layered-groom.blend"), compress=True
        )
        evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        # The dependency graph owns the output. Only its evaluated positions
        # and radii are accepted for the renderer and both runtime exports.
        geom = evaluated.evaluated_geometry()
        result = geom.curves
        if len(result.curves) != len(roots):
            raise ValueError(
                f"Native graph emitted {len(result.curves)} of {len(roots)} follicles"
            )
        ids = np.empty(len(roots), "i4")
        result.attributes["follicle_id"].data.foreach_get("value", ids)
        order = np.argsort(ids)
        if not np.array_equal(ids[order], np.arange(len(roots))):
            raise ValueError("Missing or repeated native follicle IDs")
        pts = np.empty((len(roots), guides.shape[1], 3), "f4")
        result.position_data.foreach_get("vector", pts.ravel())
        pts = pts[order]
        rad = np.empty(pts.shape[:2], "f4")
        result.attributes["radius"].data.foreach_get("value", rad.ravel())
        rad = rad[order]
        drift = np.linalg.norm(pts[:, 0] - roots, axis=1).max()
        if drift > 1e-6 or np.max(np.abs(rad[:, 0] - f["root_radius"])) > 1e-9:
            raise ValueError(
                f"Native root/radius readback differs (position {drift:g} m)"
            )
        with np.load(out / "fiber-metadata.npz") as meta:
            data = dict(meta)
        data["Guides"] = guides
        offset = 0
        for k in GROUPS[:-1]:
            num = len(data[k + "_host"])
            data[k] = pts[offset : offset + num]
            data[k + "_radius"] = rad[offset : offset + num]
            offset += num
        np.savez(out / "bound.npz", **data)
        (out / "native-synthesis.json").write_text(
            json.dumps(
                dict(
                    blender=bpy.app.version_string,
                    guides=len(guides),
                    evaluated_curves=len(roots),
                    points=int(np.prod(pts.shape[:2])),
                    maximum_root_error_m=float(drift),
                    graph_nodes=len(mod.node_group.nodes),
                ),
                indent=2,
            )
        )
