"""Qualify and export the evaluated Geometry Nodes curves, retaining native follicle IDs."""

from pathlib import Path
import tempfile
import numpy as np
from ..strand_binding import GROUPS, rooted, transport


def release(folder):
    from scipy.spatial import cKDTree
    from ..likeness_audit.audit import read, save
    from ..strand_clearance import Probe, check, qualify
    from .synthesis import sha, LAYERS
    from .photo_fair import angle
    from .export import export

    folder = Path(folder)
    spec = read(folder / "case.json")
    look = read(folder / "appearance-calibration.json")
    probe = Probe(Path(tempfile.gettempdir()) / "workbench-strand-probe")
    with np.load(folder / "geometry.npz") as geo:
        rest = dict(geo)
    xyz, tri = rest["xyz"], rest["triangles"]
    with np.load(spec["native_poses"]) as p:
        poses = {"neutral": xyz, **{k[:-5]: p[k] for k in p.files}}
    with np.load(folder / "bound.npz") as bundle:
        data = dict(bundle)
    before = {}
    selected = {}
    roots = {}
    admission = []
    appearance_mask = np.load(folder / "photo-admission.npy")
    offset = 0
    for name in GROUPS:
        pts, host, bind, r = (data[name + s] for s in ("", "_host", "_bind", "_radius"))
        keep = np.ones(len(pts), bool)
        before[name] = {}
        roots[name] = {}
        for label, posed in poses.items():
            line = (
                transport(pts, host, bind, xyz, posed, tri)
                if label != "neutral"
                else pts
            )
            bad, stats = check(probe, line, r, host, posed, tri)
            keep &= ~bad.any(1)
            before[name][label] = stats
            err = np.linalg.norm(line[:, 0] - rooted(posed, tri, host, bind), axis=1)
            roots[name][label] = float(err.max() * 1000)
            if err.max() > 1e-6:
                raise ValueError(f"Detached {name} in {label}")
        if keep.mean() < 0.70:
            raise ValueError(
                f"{name} retains only {keep.mean():.2%} after contact test"
            )
        if name != "Guides":
            keep &= appearance_mask[offset : offset + len(pts)]
            offset += len(pts)
        turn = angle(pts)
        keep &= turn <= 60
        before[name]["retained_max_turn_deg"] = float(turn[keep].max())
        selected[name] = np.flatnonzero(keep)
        if name != "Guides":
            admission.append(keep)
        for key in list(data):
            if key == name or key.startswith(name + "_"):
                data[key] = data[key][keep]
    np.savez(
        folder / "native-admission.npz", mask=np.concatenate(admission), **selected
    )
    np.savez(folder / "bound.npz", **data)
    clearance = qualify(folder, rest, poses)
    if not clearance["passed"]:
        raise ValueError("Retained curves fail swept-radius clearance")
    save(
        folder / "motion-roots.json",
        dict(
            root_max_mm=roots,
            pre_thinning_contacts=before,
            retained={k: len(s) for k, s in selected.items()},
        ),
    )

    def descriptors(q):
        return np.column_stack(
            (
                q[:, 0],
                0.32 * (q[:, q.shape[1] // 2] - q[:, 0]),
                0.50 * (q[:, -1] - q[:, 0]),
            )
        )

    guide = {}
    for g in GROUPS[:-1]:
        maps = np.zeros((len(data[g]), 3), "u4")
        weights = np.zeros_like(maps, "f4")
        for layer in np.unique(data[g + "_layer"]):
            candidates = np.flatnonzero(data["Guides_layer"] == layer)
            take = np.flatnonzero(data[g + "_layer"] == layer)
            if len(candidates) < 3:
                raise ValueError("Three motion guides per physical layer are required")
            dist, which = cKDTree(descriptors(data["Guides"][candidates])).query(
                descriptors(data[g][take]), k=3
            )
            maps[take] = candidates[which]
            w = 1 / np.maximum(dist, 1e-8) ** 2
            weights[take] = w / w.sum(axis=1, keepdims=True)
        guide[g + "_guides"] = maps
        guide[g + "_guide_weights"] = weights
    np.savez(folder / "guide-bindings.npz", **guide)
    count = np.bincount(
        np.concatenate([data[k + "_layer"] for k in GROUPS[:-1]]), minlength=4
    )
    files = (
        "photo-guides.npz",
        "native-synthesis.json",
        "native-admission.npz",
        "follicles.npz",
        "geometry.npz",
        "appearance-calibration.json",
    )
    save(
        folder / "synthesis.json",
        dict(
            sources={k: sha(folder / k) for k in files},
            layers=dict(zip(LAYERS, map(int, count))),
            guide_interpolation="Three nearest registered guides in the same physical layer in root, midshaft and tip coordinates; inverse squared metric distance.",
            bound_sha256=sha(folder / "bound.npz"),
            guide_bindings_sha256=sha(folder / "guide-bindings.npz"),
            clearance_sha256=sha(folder / "clearance.json"),
            native_poses_sha256=sha(spec["native_poses"]),
            dna_sha256=sha(spec["dna"]),
            root_radius_um=look["root_radius_um"],
        ),
    )
    return export(folder)


def reopen(folder, *, materials=False):
    """Install the qualified follicle selector and independently compare evaluated metres."""
    import bpy
    import hashlib
    import json
    from .photo_nodes import attribute

    folder = Path(folder)
    blend = folder / "layered-groom.blend"
    bpy.ops.wm.open_mainfile(filepath=str(blend))
    bpy.context.preferences.filepaths.save_version = 0
    follicle = bpy.data.objects["Bound scalp follicles"]
    with np.load(folder / "native-admission.npz") as f:
        admitted = f["mask"]
    obj = bpy.data.objects["Scalp groom | editable"]
    tree = obj.modifiers[0].node_group
    if not follicle.data.attributes.get("qualified"):
        attribute(follicle.data, "qualified", "INT", "POINT", admitted.astype("i4"))
        a = tree.nodes.new("GeometryNodeInputNamedAttribute")
        a.data_type = "INT"
        a.inputs["Name"].default_value = "qualified"
        pts = next(n for n in tree.nodes if n.bl_idname == "GeometryNodeMeshToPoints")
        tree.links.new(a.outputs["Attribute"], pts.inputs["Selection"])
    else:
        follicle.data.attributes["qualified"].data.foreach_set(
            "value", admitted.astype("i4")
        )
    optical = {}
    if materials:
        from .photography import calibrated_materials

        mats = calibrated_materials(
            json.loads((folder / "appearance-calibration.json").read_text())
        )
        with np.load(folder / "bound.npz") as data:
            for key in ("roughness", "pigment", "silver"):
                vals = np.concatenate([data[k + "_" + key] for k in GROUPS[:-1]])
                source = np.zeros(len(admitted), "f4")
                source[admitted] = vals
                name = "strand_" + key
                existing = follicle.data.attributes.get(name)
                if existing:
                    existing.data.foreach_set("value", source)
                else:
                    attribute(follicle.data, name, "FLOAT", "POINT", source)
                optical[name] = vals
        sink = next(n for n in tree.nodes if n.bl_idname == "NodeGroupOutput")
        prev = sink.inputs["Geometry"].links[0].from_socket
        if prev.node.bl_idname != "GeometryNodeSetMaterial":
            for i, material in enumerate(mats):
                setter = tree.nodes.new("GeometryNodeSetMaterial")
                setter.inputs["Material"].default_value = material
                tree.links.new(prev, setter.inputs["Geometry"])
                if i:
                    silver = tree.nodes.new("GeometryNodeInputNamedAttribute")
                    silver.data_type = "FLOAT"
                    silver.inputs["Name"].default_value = "strand_silver"
                    tree.links.new(
                        silver.outputs["Attribute"], setter.inputs["Selection"]
                    )
                prev = setter.outputs["Geometry"]
            tree.links.new(prev, sink.inputs["Geometry"])
        else:
            silver = prev.node
            dark = silver.inputs["Geometry"].links[0].from_node
            if dark.bl_idname != "GeometryNodeSetMaterial":
                raise ValueError(
                    "The admitted groom is missing its dark-fibre material"
                )
            for node, material in zip((dark, silver), mats, strict=True):
                previous = node.inputs["Material"].default_value
                node.inputs["Material"].default_value = material
                if previous and previous.users == 0:
                    bpy.data.materials.remove(previous)
    bpy.context.view_layer.update()
    bpy.ops.wm.save_as_mainfile(filepath=str(blend), compress=True)
    bpy.ops.wm.open_mainfile(filepath=str(blend))
    obj = bpy.data.objects["Scalp groom | editable"]
    ev = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    geom = ev.evaluated_geometry()
    line = geom.curves
    n = len(line.curves)
    ids = np.empty(n, "i4")
    line.attributes["follicle_id"].data.foreach_get("value", ids)
    order = np.argsort(ids)
    if not np.array_equal(ids[order], np.flatnonzero(admitted)):
        raise ValueError("Reopened follicle mask differs")
    for name, reference in optical.items():
        values = np.empty(n, "f4")
        line.attributes[name].data.foreach_get("value", values)
        if not np.array_equal(values[order], reference):
            raise ValueError("Reopened optical field differs: " + name)
    with np.load(folder / "bound.npz") as data:
        expected = np.concatenate([data[k] for k in GROUPS[:-1]])
        expected_radius = np.concatenate([data[k + "_radius"] for k in GROUPS[:-1]])
    radius = np.empty_like(expected_radius)
    line.attributes["radius"].data.foreach_get("value", radius.ravel())
    radius_error = float(np.max(np.abs(radius[order] - expected_radius)))
    if radius_error > 0:
        raise ValueError(f"Reopened graph lost the physical taper by {radius_error} m")
    observed = np.empty_like(expected)
    line.position_data.foreach_get("vector", observed.ravel())
    err = np.max(np.abs(observed[order] - expected))
    if err > 1e-7:
        raise ValueError(f"Reopened graph differs by {err} m")
    with blend.open("rb") as src:
        checksum = hashlib.file_digest(src, "sha256").hexdigest()
    (folder / "blender-roundtrip.json").write_text(
        json.dumps(
            dict(
                blender=bpy.app.version_string,
                render_fibers=n,
                max_error_m=float(err),
                max_radius_error_m=radius_error,
                matched_optical_attributes=list(optical),
                blend_sha256=checksum,
            ),
            indent=2,
        )
    )
