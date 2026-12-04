"""Package an existing ARKit-52 hero GLB into a Bureau bureau.face/1 runtime GLB."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial.transform import Rotation

from .hair_import.card_check import array
from .hero_model import skin4, write_glb
from .shape_rig import read_glb
from .trials import fingerprint, run_native

ARKIT_52 = (
    "browDownLeft",
    "browDownRight",
    "browInnerUp",
    "browOuterUpLeft",
    "browOuterUpRight",
    "cheekPuff",
    "cheekSquintLeft",
    "cheekSquintRight",
    "eyeBlinkLeft",
    "eyeBlinkRight",
    "eyeLookDownLeft",
    "eyeLookDownRight",
    "eyeLookInLeft",
    "eyeLookInRight",
    "eyeLookOutLeft",
    "eyeLookOutRight",
    "eyeLookUpLeft",
    "eyeLookUpRight",
    "eyeSquintLeft",
    "eyeSquintRight",
    "eyeWideLeft",
    "eyeWideRight",
    "jawForward",
    "jawLeft",
    "jawOpen",
    "jawRight",
    "mouthClose",
    "mouthDimpleLeft",
    "mouthDimpleRight",
    "mouthFrownLeft",
    "mouthFrownRight",
    "mouthFunnel",
    "mouthLeft",
    "mouthLowerDownLeft",
    "mouthLowerDownRight",
    "mouthPressLeft",
    "mouthPressRight",
    "mouthPucker",
    "mouthRight",
    "mouthRollLower",
    "mouthRollUpper",
    "mouthShrugLower",
    "mouthShrugUpper",
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthStretchLeft",
    "mouthStretchRight",
    "mouthUpperUpLeft",
    "mouthUpperUpRight",
    "noseSneerLeft",
    "noseSneerRight",
    "tongueOut",
)

VALID_RESPONSES = frozenset(
    {"skin", "eye_sclera", "eye_iris", "cornea", "strands", "cloth", "standard"}
)
NEEDS_TANGENTS = frozenset({"Body", "Head", "Mouth", "Hair", "Lashes", "Brows", "FacialHair"})
EXPRESSION_PARTS = frozenset({"Head", "Mouth"})
PART_ORDER = ("Body", "Head", "Mouth", "Eye.L", "Eye.R", "Cornea.L", "Cornea.R", "Hair")


def classify_part(name, overrides=None):
    if overrides and name in overrides:
        return overrides[name]
    if name in ("Body", "Head", "Mouth", "Eye.L", "Eye.R", "Cornea.L", "Cornea.R", "Hair"):
        return name
    if name.startswith("Garment."):
        return name
    if name.startswith("Body /"):
        return "Body"
    if name in ("Wrapped skin",) or name.startswith("Lid waterline"):
        return "Head"
    if name.startswith("Mouth cavity"):
        return "Mouth"
    if name == "Globe.L":
        return "Eye.L"
    if name == "Globe.R":
        return "Eye.R"
    if name.startswith("Hair "):
        return "Hair"
    return None


def classify_response(part, material_name, overrides=None):
    if overrides and material_name in overrides:
        response = overrides[material_name]
    elif part.startswith("Cornea."):
        response = "cornea"
    elif part.startswith("Eye."):
        low = material_name.lower()
        response = "eye_iris" if ("iris" in low or "pupil" in low) else "eye_sclera"
    elif part == "Hair":
        response = "strands"
    elif part == "Head":
        response = "skin"
    elif part == "Mouth":
        response = "standard"
    elif part.startswith("Garment."):
        response = "cloth"
    else:
        low = material_name.lower()
        response = "skin" if "skin" in low else "cloth"
    if response not in VALID_RESPONSES:
        raise ValueError(f"Unsupported Bureau lighting response {response!r}")
    return response


_COMP_DTYPE = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}
_TYPE_WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def _read_accessor(doc, blob, acc_idx):
    """Read a glTF accessor, supporting sparse and zero-initialized accessors."""
    acc = doc["accessors"][acc_idx]
    dtype = np.dtype(_COMP_DTYPE[acc["componentType"]]).newbyteorder("<")
    width = _TYPE_WIDTH[acc["type"]]
    count = acc["count"]
    shape = (count,) if width == 1 else (count, width)
    if "bufferView" in acc:
        base = np.array(array(doc, blob, acc_idx), dtype=dtype, copy=True).reshape(shape)
    else:
        base = np.zeros(shape, dtype=dtype)
    sparse = acc.get("sparse")
    if sparse:
        scount = sparse["count"]
        idx_info = sparse["indices"]
        idx_view = doc["bufferViews"][idx_info["bufferView"]]
        idx_dtype = np.dtype(_COMP_DTYPE[idx_info["componentType"]]).newbyteorder("<")
        idx_off = idx_view.get("byteOffset", 0) + idx_info.get("byteOffset", 0)
        idx_stride = idx_view.get("byteStride", idx_dtype.itemsize)
        indices = np.ndarray(
            (scount,), dtype=idx_dtype, buffer=blob, offset=idx_off, strides=(idx_stride,)
        )
        val_info = sparse["values"]
        val_view = doc["bufferViews"][val_info["bufferView"]]
        val_off = val_view.get("byteOffset", 0) + val_info.get("byteOffset", 0)
        row_bytes = width * dtype.itemsize
        val_stride = val_view.get("byteStride", row_bytes)
        val_shape = (scount,) if width == 1 else (scount, width)
        val_strides = (val_stride,) if width == 1 else (val_stride, dtype.itemsize)
        values = np.ndarray(
            val_shape, dtype=dtype, buffer=blob, offset=val_off, strides=val_strides
        )
        base[indices] = values
    return base


def _node_matrix(node):
    if "matrix" in node:
        return np.array(node["matrix"], dtype=float).reshape(4, 4).T
    mat = np.eye(4, dtype=float)
    r = node.get("rotation", [0.0, 0.0, 0.0, 1.0])
    s = np.array(node.get("scale", [1.0, 1.0, 1.0]), dtype=float)
    mat[:3, :3] = Rotation.from_quat(r).as_matrix() * s[None, :]
    mat[:3, 3] = node.get("translation", [0.0, 0.0, 0.0])
    return mat


def _orthonormal_rotation(mat3):
    u, _, vt = np.linalg.svd(mat3)
    rot = u @ vt
    if np.linalg.det(rot) < 0:
        u[:, -1] *= -1.0
        rot = u @ vt
    return rot


def _orthogonal_tangents(normals):
    n = normals.astype(np.float64, copy=True)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    ref = np.where(
        np.abs(n[:, 1:2]) < 0.9,
        np.array([0.0, 1.0, 0.0]),
        np.array([1.0, 0.0, 0.0]),
    )
    t = np.cross(ref, n)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
    return np.column_stack((t, np.ones(len(t)))).astype("<f4")


class _Builder:
    def __init__(self):
        self.doc = {
            "asset": {"version": "2.0", "generator": "modeling-workbench hero_arkit"},
            "scene": 0,
            "scenes": [],
            "nodes": [],
            "meshes": [],
            "skins": [],
            "materials": [],
            "textures": [],
            "images": [],
            "samplers": [],
            "accessors": [],
            "bufferViews": [],
            "buffers": [],
        }
        self.bin = bytearray()

    def view(self, data):
        self.bin.extend(b"\0" * (-len(self.bin) % 4))
        views = self.doc["bufferViews"]
        views.append(
            {"buffer": 0, "byteOffset": len(self.bin), "byteLength": len(data)}
        )
        self.bin.extend(data)
        return len(views) - 1

    def attribute(self, value, kind, *, bounds=False):
        a = np.ascontiguousarray(value)
        component = {"<u2": 5123, "<u4": 5125, "<f4": 5126}[a.dtype.str]
        acc = {
            "bufferView": self.view(a.tobytes()),
            "componentType": component,
            "count": len(a),
            "type": kind,
        }
        if bounds:
            acc.update(min=a.min(0).tolist(), max=a.max(0).tolist())
        self.doc["accessors"].append(acc)
        return len(self.doc["accessors"]) - 1


def _copy_materials(src_doc, src_blob, dst, used_materials):
    image_map = {}
    texture_map = {}
    sampler_map = {}
    mat_map = {}

    def copy_sampler(idx):
        if idx in sampler_map:
            return sampler_map[idx]
        sampler_map[idx] = len(dst.doc["samplers"])
        dst.doc["samplers"].append(dict(src_doc["samplers"][idx]))
        return sampler_map[idx]

    def copy_image(idx):
        if idx in image_map:
            return image_map[idx]
        im = dict(src_doc["images"][idx])
        bv = src_doc["bufferViews"][im["bufferView"]]
        offset = bv.get("byteOffset", 0)
        raw = src_blob[offset : offset + bv["byteLength"]]
        new_im = {"bufferView": dst.view(raw), "mimeType": im["mimeType"]}
        if "name" in im:
            new_im["name"] = im["name"]
        image_map[idx] = len(dst.doc["images"])
        dst.doc["images"].append(new_im)
        return image_map[idx]

    def copy_texture(idx):
        if idx in texture_map:
            return texture_map[idx]
        tex = dict(src_doc["textures"][idx])
        new_tex = {}
        if "source" in tex:
            new_tex["source"] = copy_image(tex["source"])
        if "sampler" in tex:
            new_tex["sampler"] = copy_sampler(tex["sampler"])
        if "name" in tex:
            new_tex["name"] = tex["name"]
        texture_map[idx] = len(dst.doc["textures"])
        dst.doc["textures"].append(new_tex)
        return texture_map[idx]

    def remap_tex_ref(ref):
        out = dict(ref)
        out["index"] = copy_texture(ref["index"])
        return out

    for mat_idx, response in used_materials:
        key = (mat_idx, response)
        if key in mat_map:
            continue
        mat = json_clone(src_doc["materials"][mat_idx])
        pbr = mat.get("pbrMetallicRoughness")
        if isinstance(pbr, dict):
            for k in ("baseColorTexture", "metallicRoughnessTexture"):
                if k in pbr:
                    pbr[k] = remap_tex_ref(pbr[k])
        for k in ("normalTexture", "occlusionTexture", "emissiveTexture"):
            if k in mat:
                mat[k] = remap_tex_ref(mat[k])
        mat.setdefault("extras", {}).setdefault("bureau", {})["response"] = response
        mat_map[key] = len(dst.doc["materials"])
        dst.doc["materials"].append(mat)
    return mat_map


def json_clone(value):
    import json

    return json.loads(json.dumps(value))


def package(
    source,
    out,
    *,
    scene,
    skin,
    hair_joint="mixamorig:Head",
    part_map=None,
    material_responses=None,
    scale_override=None,
    threads=2,
):
    """Repackage an ARKit-52 hero GLB into a Bureau-compliant Y-up metre GLB."""
    source = Path(source).resolve(strict=True)
    doc, blob = read_glb(source)
    scenes = doc.get("scenes", [])
    if not scenes:
        raise ValueError("Source GLB has no scene")
    if len(doc.get("skins", [])) != 1:
        raise ValueError("Expected exactly one skin in the source ARKit GLB")
    src_skin = doc["skins"][0]
    src_joints = list(src_skin["joints"])
    joint_names = [doc["nodes"][j].get("name", "") for j in src_joints]
    if hair_joint not in joint_names:
        raise ValueError(f"Hair joint {hair_joint!r} not found in source skin")
    hair_joint_idx = joint_names.index(hair_joint)

    parents = {}
    for idx, node in enumerate(doc["nodes"]):
        for child in node.get("children", []):
            parents[child] = idx
    root_nodes = set(scenes[doc.get("scene", 0)]["nodes"])

    def armature_matrix(idx):
        chain = []
        at = idx
        while at is not None and at not in root_nodes:
            chain.append(at)
            at = parents.get(at)
        mat = np.eye(4, dtype=float)
        for k in reversed(chain):
            mat = mat @ _node_matrix(doc["nodes"][k])
        return mat

    grouped = {}
    for idx, node in enumerate(doc["nodes"]):
        if "mesh" not in node:
            continue
        part = classify_part(node.get("name", ""), part_map)
        if part is None:
            raise ValueError(
                f"Unmapped mesh node {node.get('name')!r}; add it to part_map"
            )
        grouped.setdefault(part, []).append((idx, node))

    for required in ("Body", "Head", "Mouth", "Eye.L", "Eye.R"):
        if required not in grouped:
            raise ValueError(f"Source GLB missing required part {required!r}")

    def extract_primitive(node_idx, node, prim, part):
        mesh = doc["meshes"][node["mesh"]]
        attrs = prim["attributes"]
        pos = _read_accessor(doc, blob, attrs["POSITION"]).astype(np.float64, copy=True)
        nrm = _read_accessor(doc, blob, attrs["NORMAL"]).astype(np.float64, copy=True)
        if "indices" in prim:
            idx_arr = _read_accessor(doc, blob, prim["indices"]).ravel().astype("<u4")
        else:
            idx_arr = np.arange(len(pos), dtype="<u4")
        if len(idx_arr) % 3:
            raise ValueError(f"Non-triangle index count on {node.get('name')}")
        if node.get("skin") is None:
            m = armature_matrix(node_idx)
            pos = pos @ m[:3, :3].T + m[:3, 3]
            nrm_m = np.linalg.inv(m[:3, :3]).T
            nrm = nrm @ nrm_m.T
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
        uv = (
            _read_accessor(doc, blob, attrs["TEXCOORD_0"]).astype("<f4", copy=True)
            if "TEXCOORD_0" in attrs
            else None
        )
        if node.get("skin") is not None:
            j0 = _read_accessor(doc, blob, attrs["JOINTS_0"]).astype("<u2", copy=True)
            w0 = _read_accessor(doc, blob, attrs["WEIGHTS_0"]).astype("<f4", copy=True)
            if "JOINTS_1" in attrs and "WEIGHTS_1" in attrs:
                j1 = _read_accessor(doc, blob, attrs["JOINTS_1"]).astype("<u2", copy=True)
                w1 = _read_accessor(doc, blob, attrs["WEIGHTS_1"]).astype("<f4", copy=True)
                verts = np.repeat(np.arange(len(pos)), 8)
                joints = np.hstack((j0, j1)).ravel()
                weights = np.hstack((w0, w1)).ravel()
                mask = weights > 0
                j0, w0, _ = skin4(len(pos), verts[mask], joints[mask], weights[mask])
            else:
                sums = w0.sum(axis=1, keepdims=True)
                if np.any(sums <= 0):
                    raise ValueError(f"Unweighted vertex on {node.get('name')}")
                w0 = (w0 / sums).astype("<f4")
        else:
            j0 = np.zeros((len(pos), 4), dtype="<u2")
            j0[:, 0] = hair_joint_idx
            w0 = np.zeros((len(pos), 4), dtype="<f4")
            w0[:, 0] = 1.0
        targets = []
        if part in EXPRESSION_PARTS:
            tnames = mesh.get("extras", {}).get("targetNames", [])
            src_targets = prim.get("targets", [])
            if len(tnames) != len(src_targets):
                raise ValueError(
                    f"{node.get('name')} has mismatched targetNames and targets"
                )
            by_name = {name: i for i, name in enumerate(tnames)}
            missing = [a for a in ARKIT_52 if a not in by_name]
            if missing:
                raise ValueError(f"{node.get('name')} missing ARKit targets: {missing[:5]}")
            for name in ARKIT_52:
                t = src_targets[by_name[name]]
                dp = _read_accessor(doc, blob, t["POSITION"]).astype(np.float64, copy=True)
                dn = (
                    _read_accessor(doc, blob, t["NORMAL"]).astype("<f4", copy=True)
                    if "NORMAL" in t
                    else None
                )
                targets.append((dp, dn))
        mat_idx = prim["material"]
        mat_name = doc["materials"][mat_idx].get("name", f"mat_{mat_idx}")
        response = classify_response(part, mat_name, material_responses)
        return {
            "part": part,
            "pos": pos,
            "nrm": nrm,
            "uv": uv,
            "idx": idx_arr,
            "joints": j0,
            "weights": w0,
            "targets": targets,
            "mat_idx": mat_idx,
            "response": response,
        }

    extracted = {}
    for part, entries in grouped.items():
        prims = []
        for node_idx, node in entries:
            for prim in doc["meshes"][node["mesh"]]["primitives"]:
                prims.append(extract_primitive(node_idx, node, prim, part))
        extracted[part] = prims

    def span_of(part):
        pts = np.vstack([p["pos"] for p in extracted[part]])
        return float((pts.max(0) - pts.min(0)).max())

    diam_l = span_of("Eye.L")
    diam_r = span_of("Eye.R")
    if scale_override is not None:
        scale = float(scale_override)
    else:
        scale = 0.024 / (0.5 * (diam_l + diam_r))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Scale must be finite and positive")

    body_y_min = min(float(p["pos"][:, 1].min()) for p in extracted["Body"])
    floor_y = body_y_min * scale

    for prims in extracted.values():
        for p in prims:
            p["pos"] = p["pos"] * scale
            p["pos"][:, 1] -= floor_y
            p["targets"] = [(dp * scale, dn) for dp, dn in p["targets"]]

    eye_l_pts = np.vstack([p["pos"] for p in extracted["Eye.L"]])
    eye_r_pts = np.vstack([p["pos"] for p in extracted["Eye.R"]])
    globe_l_mm = float((eye_l_pts.max(0) - eye_l_pts.min(0)).max() * 1000.0)
    globe_r_mm = float((eye_r_pts.max(0) - eye_r_pts.min(0)).max() * 1000.0)
    if not (23.0 <= globe_l_mm <= 25.0 and 23.0 <= globe_r_mm <= 25.0):
        raise ValueError(
            f"Scaled eye globes ({globe_l_mm:.2f} mm, {globe_r_mm:.2f} mm) fall outside 24 +/- 1 mm"
        )

    # Compute MikkTSpace tangents in headless CPU Blender for textured tangent-bearing parts.
    mikk_targets = []
    for part, prims in extracted.items():
        if not (part in NEEDS_TANGENTS or part.startswith("Garment.")):
            continue
        for p in prims:
            if p["uv"] is not None:
                mikk_targets.append(p)
            else:
                p["tangent"] = _orthogonal_tangents(p["nrm"])

    if mikk_targets:
        with TemporaryDirectory(prefix="workbench-mikkt-") as td:
            td = Path(td)
            src_npz = td / "in.npz"
            dst_npz = td / "out.npz"
            payload = {"count": len(mikk_targets)}
            for i, p in enumerate(mikk_targets):
                payload[f"pos_{i}"] = p["pos"].astype("<f4")
                payload[f"nrm_{i}"] = p["nrm"].astype("<f4")
                payload[f"uv_{i}"] = p["uv"].astype("<f4")
                payload[f"idx_{i}"] = p["idx"].astype("<u4")
            np.savez(src_npz, **payload)
            run_native(
                None,
                "from workbench.hero_native import mikkt_tangents; mikkt_tangents(sys.argv[-2], sys.argv[-1])",
                [src_npz, dst_npz],
                threads=threads,
                timeout=300,
            )
            with np.load(dst_npz, allow_pickle=False) as result:
                for i, p in enumerate(mikk_targets):
                    loops = result[f"loops_{i}"].astype(np.int64)
                    tang = result[f"tangent_{i}"].astype("<f4")
                    # Quantize tangent minimally only for split deduplication; keep exact values.
                    q = np.round(tang * 1e4).astype(np.int64)
                    key = np.column_stack((loops, q))
                    _, first, inverse = np.unique(
                        key, axis=0, return_index=True, return_inverse=True
                    )
                    src_v = loops[first]
                    p["pos"] = p["pos"][src_v]
                    p["nrm"] = p["nrm"][src_v]
                    p["uv"] = p["uv"][src_v]
                    p["joints"] = p["joints"][src_v]
                    p["weights"] = p["weights"][src_v]
                    p["tangent"] = tang[first]
                    p["targets"] = [
                        (dp[src_v], None if dn is None else dn[src_v])
                        for dp, dn in p["targets"]
                    ]
                    p["idx"] = inverse.astype("<u4")

    # Build clean output GLB.
    dst = _Builder()
    used_materials = [
        (p["mat_idx"], p["response"])
        for prims in extracted.values()
        for p in prims
    ]
    mat_map = _copy_materials(doc, blob, dst, used_materials)

    ordered_parts = [p for p in PART_ORDER if p in extracted] + sorted(
        p for p in extracted if p not in PART_ORDER
    )
    mesh_node_ids = []
    part_tris = {}
    for part in ordered_parts:
        out_prims = []
        tri_sum = 0
        for p in extracted[part]:
            attrs = {
                "POSITION": dst.attribute(p["pos"].astype("<f4"), "VEC3", bounds=True),
                "NORMAL": dst.attribute(p["nrm"].astype("<f4"), "VEC3"),
                "JOINTS_0": dst.attribute(p["joints"].astype("<u2"), "VEC4"),
                "WEIGHTS_0": dst.attribute(p["weights"].astype("<f4"), "VEC4"),
            }
            if p["uv"] is not None:
                attrs["TEXCOORD_0"] = dst.attribute(p["uv"].astype("<f4"), "VEC2")
            if "tangent" in p:
                attrs["TANGENT"] = dst.attribute(p["tangent"].astype("<f4"), "VEC4")
            prim_doc = {
                "attributes": attrs,
                "indices": dst.attribute(p["idx"].astype("<u4"), "SCALAR"),
                "material": mat_map[(p["mat_idx"], p["response"])],
                "mode": 4,
            }
            if p["targets"]:
                prim_targets = []
                for dp, dn in p["targets"]:
                    tdoc = {
                        "POSITION": dst.attribute(dp.astype("<f4"), "VEC3", bounds=True)
                    }
                    if dn is not None:
                        tdoc["NORMAL"] = dst.attribute(dn.astype("<f4"), "VEC3")
                    prim_targets.append(tdoc)
                prim_doc["targets"] = prim_targets
            out_prims.append(prim_doc)
            tri_sum += len(p["idx"]) // 3
        part_tris[part] = tri_sum
        mesh_doc = {"name": part, "primitives": out_prims}
        if part in EXPRESSION_PARTS:
            mesh_doc["extras"] = {"targetNames": list(ARKIT_52)}
        dst.doc["meshes"].append(mesh_doc)
        mesh_node_ids.append(len(dst.doc["nodes"]))
        dst.doc["nodes"].append(
            {"name": part, "mesh": len(dst.doc["meshes"]) - 1, "skin": 0}
        )

    hair_tris = part_tris.get("Hair", 0)
    total_tris = sum(part_tris.values())
    if hair_tris > 40000 or total_tris > 150000:
        raise ValueError(
            f"GLB triangle budget exceeded: {total_tris} total, {hair_tris} hair"
        )

    # Rebuild scaled bind skeleton with unit scales and exact IBMs.
    src_joint_set = set(src_joints)
    joint_globals = {}
    for j in src_joints:
        m = armature_matrix(j)
        g = np.eye(4, dtype=float)
        g[:3, :3] = _orthonormal_rotation(m[:3, :3])
        g[:3, 3] = m[:3, 3] * scale
        g[1, 3] -= floor_y
        joint_globals[j] = g

    src_to_dst = {}
    for j in src_joints:
        src_to_dst[j] = len(dst.doc["nodes"])
        dst.doc["nodes"].append({"name": doc["nodes"][j].get("name", "")})

    skeleton_roots = []
    ibms = []
    for j in src_joints:
        parent = parents.get(j)
        while parent is not None and parent not in src_joint_set:
            parent = parents.get(parent)
        if parent is None:
            local = joint_globals[j]
            skeleton_roots.append(src_to_dst[j])
        else:
            local = np.linalg.solve(joint_globals[parent], joint_globals[j])
            dst.doc["nodes"][src_to_dst[parent]].setdefault("children", []).append(
                src_to_dst[j]
            )
        node = dst.doc["nodes"][src_to_dst[j]]
        node["translation"] = local[:3, 3].tolist()
        node["rotation"] = Rotation.from_matrix(local[:3, :3]).as_quat().tolist()
        ibms.append(np.linalg.inv(joint_globals[j]))

    if len(skeleton_roots) != 1:
        raise ValueError(f"Expected one skeleton root, found {len(skeleton_roots)}")

    ibm_arr = np.array(ibms, dtype=np.float64).transpose(0, 2, 1).reshape(-1, 16).astype("<f4")
    dst.doc["skins"].append(
        {
            "name": skin,
            "skeleton": skeleton_roots[0],
            "joints": [src_to_dst[j] for j in src_joints],
            "inverseBindMatrices": dst.attribute(ibm_arr, "MAT4"),
        }
    )
    if not dst.doc["samplers"]:
        del dst.doc["samplers"]
    if not dst.doc["textures"]:
        del dst.doc["textures"]
    if not dst.doc["images"]:
        del dst.doc["images"]

    root_id = len(dst.doc["nodes"])
    dst.doc["nodes"].append(
        {"name": "HeroRoot", "children": [*mesh_node_ids, *skeleton_roots]}
    )
    dst.doc["scenes"] = [{"name": scene, "nodes": [root_id]}]
    write_glb(out, dst.doc, dst.bin)

    all_y_max = max(
        float(p["pos"][:, 1].max())
        for part in ("Body", "Head", "Hair")
        if part in extracted
        for p in extracted[part]
    )
    eye_height = float(0.5 * (eye_l_pts[:, 1].mean() + eye_r_pts[:, 1].mean()))
    return {
        "parts": part_tris,
        "hair_triangles": hair_tris,
        "body_triangles": part_tris["Body"],
        "total_triangles": total_tris,
        "body_joints": len(src_joints),
        "height": all_y_max,
        "eye_height": eye_height,
        "uniform_scale": scale,
        "globe_diameters_mm": {"Eye.L": globe_l_mm, "Eye.R": globe_r_mm},
        "floor_y_m": 0.0,
        "materials": [m["extras"]["bureau"]["response"] for m in dst.doc["materials"]],
        "source_sha256": fingerprint(source),
        "model_sha256": fingerprint(out),
    }
