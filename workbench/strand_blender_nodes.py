"""Blender-native curve interpolation, editable clumping and measured scalp collision."""

import json
from pathlib import Path

import numpy as np


def attribute(geometry, name, domain, typ, data):
    storage = geometry.attributes.get(name)
    if storage is None:
        storage = geometry.attributes.new(name, typ, domain)
    key = "vector" if typ == "FLOAT_VECTOR" else "value"
    storage.data.foreach_set(
        key, np.asarray(data, "i4" if typ == "INT" else "f4").ravel()
    )


def curve_object(name, pos, radius, material):
    import bpy

    geom = bpy.data.hair_curves.new(name)
    geom.add_curves([pos.shape[1]] * len(pos))
    geom.position_data.foreach_set("vector", np.asarray(pos, "f4").ravel())
    attribute(geom, "radius", "POINT", "FLOAT", radius)
    geom.materials.append(material)
    o = bpy.data.objects.new(name, geom)
    bpy.context.scene.collection.objects.link(o)
    return o


def hair_material():
    import bpy

    m = bpy.data.materials.new("Charcoal fibres • dual-scattering eumelanin")
    m.use_nodes = True
    graph = m.node_tree
    graph.nodes.clear()
    output = graph.nodes.new("ShaderNodeOutputMaterial")
    hair = graph.nodes.new("ShaderNodeBsdfHairPrincipled")
    hair.model = "HUANG"
    hair.parametrization = "MELANIN"
    for key, val in (
        ("Melanin", 0.86),
        ("Melanin Redness", 0.18),
        ("Roughness", 0.34),
        ("IOR", 1.55),
        ("Random Roughness", 0.11),
    ):
        hair.inputs[key].default_value = val
    info = graph.nodes.new("ShaderNodeHairInfo")
    ramp = graph.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (0.70, 0.70, 0.70, 1)
    ramp.color_ramp.elements[1].position = 0.991
    ramp.color_ramp.elements[1].color = (0.93, 0.93, 0.93, 1)
    silver = ramp.color_ramp.elements.new(0.994)
    silver.color = (0.14, 0.14, 0.14, 1)
    graph.links.new(info.outputs["Random"], ramp.inputs[0])
    graph.links.new(ramp.outputs[0], hair.inputs["Melanin"])
    graph.links.new(hair.outputs[0], output.inputs[0])
    return m


class GroomNodes:
    """Small typed graph builder; every generated node remains editable in Blender."""

    def __init__(self):
        import bpy

        self.tree = bpy.data.node_groups.new(
            "Scalp • interpolate, clump and clear", "GeometryNodeTree"
        )
        i = self.tree.interface
        i.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
        i.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
        self.src = self.node("NodeGroupInput", "Authored guides").outputs[0]
        self.frame = None

    def node(self, typ, label):
        n = self.tree.nodes.new(typ)
        n.label = label
        if getattr(self, "frame", None):
            n.parent = self.frame
        return n

    def section(self, label, x):
        self.frame = None
        frame = self.node("NodeFrame", label)
        frame.location = (x, 0)
        self.frame = frame

    def link(self, n, key, value):
        if hasattr(value, "node"):
            self.tree.links.new(value, n.inputs[key])
        else:
            n.inputs[key].default_value = value

    def math(self, op, a, b=None):
        n = self.node("ShaderNodeMath", op.title())
        n.operation = op
        self.link(n, 0, a)
        if b is not None:
            self.link(n, 1, b)
        return n.outputs[0]

    def vec(self, op, a, b=None):
        n = self.node("ShaderNodeVectorMath", op.title())
        n.operation = op
        self.link(n, 0, a)
        if b is not None:
            self.link(n, "Scale" if op == "SCALE" else 1, b)
        return (
            n.outputs["Value"]
            if op in ("DOT_PRODUCT", "LENGTH", "DISTANCE")
            else n.outputs["Vector"]
        )

    def obj(self, o):
        n = self.node("GeometryNodeObjectInfo", o.name)
        n.transform_space = "RELATIVE"
        self.link(n, "Object", o)
        return n.outputs["Geometry"]

    def named(self, name, typ):
        n = self.node("GeometryNodeInputNamedAttribute", name)
        n.data_type = typ
        self.link(n, "Name", name)
        return n.outputs["Attribute"]

    def sample(self, roots, name, typ, idx):
        val = self.named(name, typ)
        n = self.node("GeometryNodeSampleIndex", name + " per follicle")
        n.data_type = typ
        n.domain = "POINT"
        self.link(n, "Geometry", roots)
        self.link(n, "Value", val)
        self.link(n, "Index", idx)
        return n.outputs["Value"]

    def guide_point(self, fac, idx):
        n = self.node("GeometryNodeSampleCurve", "Clump axis at strand length")
        n.use_all_curves = False
        self.link(n, "Curves", self.src)
        self.link(n, "Curve Index", idx)
        self.link(n, "Factor", fac)
        return n.outputs["Position"]

    def place(self, geom, offset, absolute=False):
        n = self.node("GeometryNodeSetPosition", "Advection")
        self.link(n, "Geometry", geom)
        self.link(n, "Position" if absolute else "Offset", offset)
        return n.outputs[0]

    def ramp(self, factor, low, high):
        n = self.node("ShaderNodeMapRange", "Smooth transition")
        n.interpolation_type = "SMOOTHSTEP"
        self.link(n, "Value", factor)
        self.link(n, "From Min", low)
        self.link(n, "From Max", high)
        return n.outputs["Result"]

    def lock_layers(self, geometry, roots, idx, factor, pos, large, small, skin):
        """Build independently editable shingling, clump, wave and flyaway fields."""
        self.section("Layered shingling and hierarchical lock cores", 1500)
        under = self.sample(roots, "underfill", "FLOAT", idx)
        power = self.sample(roots, "strength", "FLOAT", idx)
        grow = self.ramp(factor, 0.06, 0.25)
        release = self.math("MULTIPLY", 0.60, self.ramp(factor, 0.83, 1.0))
        weight = self.math(
            "MULTIPLY",
            power,
            self.math("MULTIPLY", grow, self.math("SUBTRACT", 1, release)),
        )
        macro = self.vec("SUBTRACT", self.guide_point(factor, large), pos)
        micro = self.vec("SUBTRACT", self.guide_point(factor, small), pos)
        geom = self.place(
            geometry,
            self.vec(
                "SCALE",
                self.vec(
                    "ADD",
                    self.vec("SCALE", macro, 0.67),
                    self.vec("SCALE", micro, 0.33),
                ),
                weight,
            ),
        )
        self.section("Shared lock waves and occasional loose tips", 3300)
        phase = self.sample(roots, "wave_phase", "FLOAT", idx)
        axis = self.sample(roots, "wave_axis", "FLOAT_VECTOR", idx)
        amp = self.sample(roots, "wave_amplitude", "FLOAT", idx)
        wave = self.math(
            "SINE", self.math("ADD", phase, self.math("MULTIPLY", factor, 9.4))
        )
        fly = self.sample(roots, "flyaway", "FLOAT", idx)
        loose = self.vec(
            "SINE",
            self.vec(
                "ADD",
                self.sample(roots, "phase", "FLOAT_VECTOR", idx),
                self.math("MULTIPLY", factor, 6.4),
            ),
        )
        variation = self.vec("SCALE", loose, self.math("MULTIPLY", fly, 0.003))
        geom = self.place(
            geom,
            self.vec(
                "SCALE",
                self.vec(
                    "ADD",
                    self.vec("SCALE", axis, self.math("MULTIPLY", wave, amp)),
                    variation,
                ),
                grow,
            ),
        )
        self.section("Oblique undercoat following the native scalp", 5000)
        near = self.node("GeometryNodeProximity", "Closest point on skin")
        self.link(near, "Geometry", self.obj(skin))
        self.link(near, "Sample Position", pos)
        follow = self.math(
            "SUBTRACT", 1, self.ramp(near.outputs["Distance"], 0.023, 0.050)
        )
        under = self.math(
            "MULTIPLY",
            self.math("MULTIPLY", under, 0.87),
            self.math("MULTIPLY", follow, grow),
        )
        return self.place(
            geom,
            self.vec(
                "SCALE", self.vec("SUBTRACT", near.outputs["Position"], pos), under
            ),
        )

    def layout(self):
        # Layout by data dependency within each section, so closely related
        # fields stay legible when the editor opens a graph with many sockets.
        for frame in [n for n in self.tree.nodes if n.type == "FRAME"]:
            nodes = [n for n in self.tree.nodes if n.parent == frame]
            seen = {}

            def depth(n, frame=frame, seen=seen):
                if n.name not in seen:
                    a = [
                        l.from_node
                        for s in n.inputs
                        for l in s.links
                        if l.from_node.parent == frame
                    ]
                    seen[n.name] = 1 + max((depth(x) for x in a), default=-1)
                return seen[n.name]

            rows = {}
            for n in nodes:
                x = depth(n)
                y = rows.get(x, 0)
                n.location = (210 * x, -275 * y)
                rows[x] = y + 1


def authored_modifier(guides, roots, skin, origin, k, *, layered=False):
    g = GroomNodes()
    g.section("01 • interpolate inside the authored part and macro locks", 0)
    root_geo = g.obj(roots)
    inter = g.node("GeometryNodeInterpolateCurves", "Neighbouring scalp guides")
    for key, val in (
        ("Guide Curves", g.src),
        ("Points", root_geo),
        ("Guide Up", (0, 0, 1)),
        ("Point Up", (0, 0, 1)),
        ("Guide Group ID", g.named("macro", "INT")),
        ("Point Group ID", g.named("macro", "INT")),
        ("Max Neighbors", 4),
    ):
        g.link(inter, key, val)
    input_pos = g.node("GeometryNodeInputPosition", "Centreline position").outputs[0]
    spline = g.node("GeometryNodeSplineParameter", "Root to tip").outputs["Factor"]
    curve = g.node("GeometryNodeCurveOfPoint", "Follicle index")
    g.link(
        curve, "Point Index", g.node("GeometryNodeInputIndex", "Point index").outputs[0]
    )
    index = curve.outputs["Curve Index"]
    large = g.sample(root_geo, "macro", "INT", index)
    small = g.sample(root_geo, "micro", "INT", index)
    if layered:
        shape = g.lock_layers(
            inter.outputs["Curves"],
            root_geo,
            index,
            spline,
            input_pos,
            large,
            small,
            skin,
        )
    else:
        shape = legacy_clumps(
            g, inter, root_geo, index, spline, input_pos, large, small, origin
        )
    if layered and roots.data.attributes.get("fringe_launch") is not None:
        g.section("Feather the first millimetres along the measured hairline", 5150)
        direction = g.sample(root_geo, "fringe_launch", "FLOAT_VECTOR", index)
        arc = g.node(
            "GeometryNodeSplineParameter", "Distance from the planted root"
        ).outputs["Length"]
        root = g.sample(root_geo, "position", "FLOAT_VECTOR", index)
        desired = g.vec("ADD", root, g.vec("SCALE", direction, arc))
        blend = g.math(
            "MULTIPLY",
            g.vec("DOT_PRODUCT", direction, direction),
            g.math("SUBTRACT", 1, g.ramp(arc, 0.004, 0.015)),
        )
        shape = g.place(
            shape, g.vec("SCALE", g.vec("SUBTRACT", desired, input_pos), blend)
        )
    finish_modifier(
        g, guides, skin, origin, k, shape, root_geo, index, spline, input_pos, layered
    )


def legacy_clumps(g, inter, root_geo, index, spline, input_pos, large, small, origin):
    g.section("02 • damp macro locks and finer sub-clumps", 1500)
    travel = g.math("POWER", spline, 0.70)
    power = g.sample(root_geo, "strength", "FLOAT", index)
    fw = g.math("MULTIPLY", travel, power)
    A = g.vec("SUBTRACT", g.guide_point(spline, large), input_pos)
    B = g.vec("SUBTRACT", g.guide_point(spline, small), input_pos)
    offsets = g.vec(
        "ADD",
        g.vec("SCALE", A, g.math("MULTIPLY", fw, 0.38)),
        g.vec("SCALE", B, g.math("MULTIPLY", fw, 0.42)),
    )
    shape = g.place(inter.outputs["Curves"], offsets)
    g.section("03 • loose flyaways, fibre variation and soft tapered tips", 3600)
    phase = g.sample(root_geo, "phase", "FLOAT_VECTOR", index)
    freq = g.math("MULTIPLY", spline, 8.1)
    wobble = g.vec("SINE", g.vec("ADD", phase, freq))
    fly = g.sample(root_geo, "flyaway", "FLOAT", index)
    envelope = g.math("SINE", g.math("MULTIPLY", spline, np.pi))
    strength = g.math(
        "MULTIPLY", g.math("ADD", 0.00145, g.math("MULTIPLY", fly, 0.0048)), spline
    )
    outward = g.vec("NORMALIZE", g.vec("SUBTRACT", input_pos, origin))
    rise = g.math("MULTIPLY", g.math("MULTIPLY", fly, 0.007), envelope)
    shape = g.place(
        shape,
        g.vec("ADD", g.vec("SCALE", wobble, strength), g.vec("SCALE", outward, rise)),
    )
    return shape


def finish_modifier(
    g, guides, skin, origin, k, shape, root_geo, index, spline, input_pos, layered
):
    # Stagger the physical endpoint and control spacing per follicle. Uniform
    # knot locations across hundreds of fibres create a single straight glint.
    smooth = g.node("GeometryNodeCurveSplineType", "Smooth fibre bending")
    smooth.spline_type = "CATMULL_ROM"
    g.link(smooth, "Curve", shape)
    trim = g.node("GeometryNodeTrimCurve", "Independent fibre lengths")
    trim.mode = "FACTOR"
    g.link(trim, "Curve", smooth.outputs[0])
    # Trim's End is evaluated on the curve domain, where the field index is the follicle.
    curve_id = g.node("GeometryNodeInputIndex", "Follicle").outputs[0]
    g.link(trim, "End", g.sample(root_geo, "length", "FLOAT", curve_id))
    res = g.node("GeometryNodeResampleCurve", "Rest control spacing")
    g.link(res, "Curve", trim.outputs[0])
    g.link(res, "Count", k)
    shape = res.outputs[0]
    g.section("04 • anatomical root and ear clearance", 5700)
    delta = g.vec("SUBTRACT", input_pos, origin)
    separate = g.node("ShaderNodeSeparateXYZ", "Height above cervical section")
    g.link(separate, 0, input_pos)
    radial_z = g.math(
        "MINIMUM",
        1.0,
        g.math(
            "MAXIMUM",
            0.0,
            g.math(
                "DIVIDE",
                g.math("SUBTRACT", separate.outputs["Z"], origin[2] - 0.002),
                0.045,
            ),
        ),
    )
    components = g.node(
        "ShaderNodeCombineXYZ", "Horizontal nape and radial crown envelope"
    )
    for axis in ("X", "Y"):
        g.link(components, axis, 1.0)
    g.link(components, "Z", radial_z)
    ray = g.vec("NORMALIZE", g.vec("MULTIPLY", delta, components.outputs[0]))
    surface = g.node("GeometryNodeRaycast", "Cast against actual LOD0 scalp and ears")
    for key, val in (
        ("Target Geometry", g.obj(skin)),
        ("Source Position", g.vec("ADD", input_pos, g.vec("SCALE", ray, 0.32))),
        ("Ray Direction", g.vec("SCALE", ray, -1)),
        ("Ray Length", 0.38),
    ):
        g.link(surface, key, val)
    distance = g.vec(
        "DOT_PRODUCT",
        g.vec("SUBTRACT", surface.outputs["Hit Position"], input_pos),
        ray,
    )
    pad = g.math(
        "MULTIPLY", 0.00170, g.math("MINIMUM", g.math("MULTIPLY", spline, 24), 1.0)
    )
    delta = g.math(
        "MULTIPLY",
        surface.outputs["Is Hit"],
        g.math("MAXIMUM", 0, g.math("ADD", distance, pad)),
    )
    if layered:
        delta = g.math("MULTIPLY", delta, g.ramp(spline, 0, 0.035))
    shape = g.place(shape, g.vec("SCALE", ray, delta))
    g.section("05 • physical strand radius in metres", 7850)
    base = g.sample(root_geo, "root_radius", "FLOAT", index)
    taper = g.math(
        "SUBTRACT", 1.0, g.math("MULTIPLY", 0.92, g.math("POWER", spline, 1.75))
    )
    n = g.node("GeometryNodeSetCurveRadius", "Micrometre-scale taper")
    g.link(n, "Curve", shape)
    if layered:
        tip = g.sample(root_geo, "tip_radius", "FLOAT", index)
        radius = g.math(
            "ADD",
            base,
            g.math("MULTIPLY", g.math("SUBTRACT", tip, base), g.ramp(spline, 0, 1)),
        )
    else:
        radius = g.math("MULTIPLY", base, taper)
    g.link(n, "Radius", radius)
    end = g.node("NodeGroupOutput", "Evaluated HairMain")
    g.link(end, 0, n.outputs[0])
    g.layout()
    modifier = guides.modifiers.new("Live scalp hair", "NODES")
    modifier.node_group = g.tree


def author(case_path):
    import bpy

    case_path = Path(case_path)
    spec = json.loads(case_path.read_text())
    out = case_path.parent
    data = np.load(out / "follicles.npz")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    mat = hair_material()
    h = (
        np.load(spec["rest"])["xyz"]
        if "underfill" in data
        else np.load(spec["neutral"])["head"]
    )
    tri = np.load(spec["rest"])["triangles"]
    layered = "underfill" in data
    if not layered:
        tri = tri[np.min(h[tri, 2], axis=1) > spec["cervical_plane"]]
    mesh = bpy.data.meshes.new("Neutral LOD0 • collision")
    mesh.from_pydata(h.tolist(), [], tri.tolist())
    mesh.update()
    skull = bpy.data.objects.new("Scalp target • LOD0", mesh)
    bpy.context.scene.collection.objects.link(skull)
    skull.hide_render = True
    skull.display_type = "WIRE"
    coord = data["guides"]
    k = coord.shape[1]
    t = np.linspace(0, 1, k)
    short_radius = lambda a, r: (
        np.broadcast_to(r * (1 - 0.94 * t**1.6), (len(a), k)).astype("f4").copy()
    )
    guide = curve_object(
        "Guides • sculpt these on the LOD0 scalp",
        coord,
        short_radius(coord, 0.000042),
        mat,
    )
    attribute(guide.data, "macro", "CURVE", "INT", data["group"])
    guide.data.surface = skull
    roots_m = bpy.data.meshes.new("Scalp follicles by clump")
    roots_m.from_pydata(data["roots"].tolist(), [], [])
    roots_m.update()
    if layered:
        for key in (
            "underfill",
            "wave_phase",
            "wave_amplitude",
            "tip_radius",
            "wave_axis",
        ):
            attribute(
                roots_m,
                key,
                "POINT",
                "FLOAT_VECTOR" if key == "wave_axis" else "FLOAT",
                data[key],
            )
    if "fringe_launch" in data:
        attribute(roots_m,"fringe_launch","POINT","FLOAT_VECTOR",data["fringe_launch"])
    roots = bpy.data.objects.new("HairMain • scalp follicles", roots_m)
    bpy.context.scene.collection.objects.link(roots)
    roots.hide_render = True
    roots.display_type = "WIRE"
    for name, key, typ in (
        ("macro", "child_group", "INT"),
        ("micro", "micro", "INT"),
        ("root_radius", "radius", "FLOAT"),
        ("phase", "phase", "FLOAT_VECTOR"),
        ("flyaway", "flyaway", "FLOAT"),
        ("strength", "strength", "FLOAT"),
        ("length", "length", "FLOAT"),
    ):
        attribute(roots_m, name, "POINT", typ, data[key])
    main = guide.copy()
    main.data = guide.data
    main.name = "HairMain • 3D interpolated strands"
    bpy.context.scene.collection.objects.link(main)
    guide.hide_render = True
    authored_modifier(main, roots, skull, spec["radial_origin"], k, layered=layered)
    bundle = {"Guides": coord}
    for name in () if layered else ("BabyHairFront", "BabyHairBack"):
        xyz = data[name]
        r = short_radius(xyz, 0.000032 if name.endswith("Front") else 0.000034)
        o = curve_object(name, xyz, r, mat)
        o.data.surface = skull
        bundle[name] = xyz
        bundle[name + "_radius"] = r
    bpy.context.view_layer.update()
    ev = main.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    total = len(ev.curves)
    if total != len(data["roots"]) or len(ev.points) != total * k:
        raise ValueError(
            f"GN evaluated {total} strands / {len(ev.points)} points instead of the planted follicles"
        )
    p = np.empty(total * k * 3, "f4")
    ev.position_data.foreach_get("vector", p)
    p = p.reshape(total, k, 3)
    r = np.empty(total * k, "f4")
    ev.attributes["radius"].data.foreach_get("value", r)
    gap = np.linalg.norm(p[:, 0] - data["roots"], axis=1)
    if np.max(gap) > 0.00008:
        raise ValueError(
            f"GN roots moved {gap.max() * 1000:.4f} mm from their planted locations"
        )
    if not np.isfinite(p).all() or r.min() <= 0:
        raise ValueError("Invalid centreline/radius in native evaluated curves")
    radii = r.reshape(total, k)
    if layered:
        for i, name in enumerate(("HairMain", "BabyHairFront", "BabyHairBack")):
            take = data["render_group"] == i
            bundle[name], bundle[name + "_radius"] = p[take], radii[take]
        bundle["HairMain_layer"] = data["underfill"][data["render_group"] == 0].astype(
            "u4"
        )
    else:
        bundle["HairMain"] = p
        bundle["HairMain_radius"] = radii
    np.savez_compressed(out / "groups.npz", **bundle)
    guide.hide_set(True)
    roots.hide_set(True)
    skull.hide_set(True)
    bpy.context.view_layer.objects.active = main
    main.select_set(True)
    bpy.ops.wm.save_as_mainfile(
        filepath=str(out / "editable-strands.blend"), compress=True
    )
    info = {
        "blender": bpy.app.version_string,
        "volume": spec.get("volume"),
        "volume_part": spec.get("volume_part"),
        "root_gap_max_mm": float(np.max(gap) * 1000),
        "groups": {
            name: list(bundle[name].shape)
            for name in ("Guides", "HairMain", "BabyHairFront", "BabyHairBack")
        },
        "method": "Editable GN Interpolate Curves + macro and micro sample-curve attractors; radial LOD0 collision, true Hair Curves and Huang fibre BSDF",
        "references": [v["image"] for v in spec.get("flow_photos", [])]
        + spec.get("extra_visual_targets", []),
        "photo_lock_families": sum(
            len(view["locks"]) for view in spec.get("trace_views", [])
        ),
        "evaluated_flyaways": int(np.count_nonzero(data["flyaway"])),
        "root_spread_m": list(map(float, np.ptp(data["roots"], axis=0))),
        "source_geometry_rendered": False,
    }
    if layered:
        info["underfill"] = int(data["underfill"].sum())
        info["method"] = (
            "Live layered interpolation with macro and sub-clump attraction, shared lock waves, scalp underfill and feathered babies"
        )
    (out / "authoring.json").write_text(json.dumps(info, indent=2))


def retain_bound(folder, *, radius_ranges=None, filename="editable-strands.blend"):
    """Keep authored GN editable and show the exact clearance-qualified native output."""
    import bpy

    from .strand_studio import add_groom, digest

    folder = Path(folder)
    archive = folder / "bound.npz"
    if not archive.is_file():
        raise FileNotFoundError(archive)
    scene = bpy.context.scene
    retained = bpy.data.collections.get("Qualified LSS centres")
    if retained:
        for obj in list(retained.objects):
            bpy.data.objects.remove(obj, do_unlink=True)
        bpy.data.collections.remove(retained)
    retained = bpy.data.collections.new("Qualified LSS centres")
    scene.collection.children.link(retained)
    authored = bpy.data.collections.get("Editable procedural groom")
    if authored is None:
        authored = bpy.data.collections.new("Editable procedural groom")
        scene.collection.children.link(authored)
        for obj in list(scene.collection.objects):
            authored.objects.link(obj)
            scene.collection.objects.unlink(obj)
    authored.hide_render = True
    for obj in authored.all_objects:
        obj.hide_set(True)
    with np.load(archive) as data:
        objects = add_groom(data, root_radius_ranges=radius_ranges)
        for name, obj in objects.items():
            retained.objects.link(obj)
            for coll in list(obj.users_collection):
                if coll != retained:
                    coll.objects.unlink(obj)
            obj["lss_strand_group"] = name
    scene["retained_bound_sha256"] = digest(archive)
    scene["live_groom_collection"] = authored.name
    # Native Curves and the live graph are in this file. The portability check
    # compares re-opened bytes with the same array that supplies both LSS exports.
    bpy.ops.wm.save_as_mainfile(filepath=str(folder / filename), compress=True)


def verify_retained(folder):
    import bpy

    from .strand_studio import digest

    folder = Path(folder)
    ref = folder / "bound.npz"
    scene = bpy.context.scene
    if scene.get("retained_bound_sha256") != digest(ref):
        raise ValueError("The reopened groom was retained from another binding")
    live = bpy.data.collections[scene["live_groom_collection"]]
    if not any(
        m.type == "NODES"
        and any(
            n.bl_idname == "GeometryNodeInterpolateCurves" for n in m.node_group.nodes
        )
        for o in live.all_objects
        for m in o.modifiers
    ):
        raise ValueError("Missing editable native interpolation graph")
    result = {}
    with np.load(ref) as data:
        for o in bpy.data.collections["Qualified LSS centres"].objects:
            name = o["lss_strand_group"]
            p = data[name]
            r = data[name + "_radius"]
            pos = np.empty(p.size, "f4")
            rad = np.empty(r.size, "f4")
            o.data.position_data.foreach_get("vector", pos)
            o.data.attributes["radius"].data.foreach_get("value", rad)
            pigments = np.empty(len(p), "i4")
            o.data.attributes["material_index"].data.foreach_get("value", pigments)
            if not (
                np.array_equal(pos, p.ravel())
                and np.array_equal(rad, r.ravel())
                and np.array_equal(pigments, data[name + "_silver"].astype("i4"))
            ):
                raise ValueError("Reopened native groom differs in " + name)
            result[name] = list(p.shape)
    if len(result) != 4:
        raise ValueError("Expected four native groups in retained collection")
    report = {
        "blender": bpy.app.version_string,
        "groups": result,
        "compared": ["centre", "radius", "pigment"],
        "bound_sha256": digest(ref),
        "editable_graph": True,
    }
    (folder / "editable-reopen.json").write_text(
        json.dumps(report, indent=2), encoding="utf8"
    )
