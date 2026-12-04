"""Write a skinned Y-up GLB from a native body and an imported, registered card asset."""

import json
import struct
from pathlib import Path

import numpy as np

from .hair_import.card_check import array
from .shape_rig import read_glb


def write_glb(path, doc, blob):
    blob = bytes(blob)
    doc["buffers"] = [{"byteLength": len(blob)}]
    data = json.dumps(doc, allow_nan=False, separators=(",", ":")).encode()
    data += b" " * (-len(data) % 4)
    blob += b"\0" * (-len(blob) % 4)
    with Path(path).open("wb") as stream:
        stream.write(
            struct.pack(
                "<4sIIII", b"glTF", 2, 28 + len(data) + len(blob), len(data), 0x4E4F534A
            )
        )
        stream.write(data)
        stream.write(struct.pack("<II", len(blob), 0x004E4942))
        stream.write(blob)


def skin4(count, vertices, joints, weights):
    """Keep the four greatest distinct positive influences at each source vertex."""
    if (
        not np.isfinite(weights).all()
        or np.any(weights < 0)
        or np.any(joints < 0)
        or np.any(joints > 65535)
    ):
        raise ValueError("Invalid native skin weights")
    from scipy.sparse import coo_matrix

    csr = coo_matrix(
        (weights, (vertices, joints)), shape=(count, int(np.max(joints)) + 1)
    ).tocsr()
    result = np.zeros((count, 4), "<u2")
    values = np.zeros((count, 4), "<f4")
    for i in range(count):
        start, end = csr.indptr[i : i + 2]
        data = csr.data[start:end]
        ids = csr.indices[start:end]
        keep = np.argsort(-data, kind="stable")[:4]
        result[i, : len(keep)] = ids[keep]
        values[i, : len(keep)] = data[keep]
    sums = values.sum(1)
    if np.any(sums <= 0):
        raise ValueError("Body contains an unweighted vertex")
    return result, values / sums[:, None], float(np.max(1 - sums))


def clean_morph(positions, normals=None, tangents=None, floor=1e-6):
    """Bureau's component-wise floor applies jointly to every supplied delta at one vertex."""
    layers = [np.asarray(d) for d in (positions, normals, tangents) if d is not None]
    if not 0 <= floor <= 1e-4 or any(
        d.shape != layers[0].shape
        or d.ndim != 2
        or d.shape[1] != 3
        or not np.isfinite(d).all()
        for d in layers
    ):
        raise ValueError("Invalid morph delta or floor")
    active = np.any(np.abs(layers[0]) > floor, axis=1)
    for delta in layers[1:]:
        active |= np.any(delta != 0, axis=1)
    return active


class Model:
    def __init__(self, source):
        self.doc, blob = read_glb(source)
        self.bin = bytearray(blob)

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

    def texture(self, path):
        image = self.view(Path(path).read_bytes())
        self.doc["images"].append(
            {"bufferView": image, "mimeType": "image/png", "name": Path(path).stem}
        )
        self.doc["textures"].append({"source": len(self.doc["images"]) - 1})
        return {"index": len(self.doc["textures"]) - 1}

    def transform_geometry(self, rot, offset, *, directions=True):
        used = set()
        for mesh in self.doc["meshes"]:
            for prim in mesh["primitives"]:
                attrs = prim["attributes"]
                for key in (
                    ("POSITION", "NORMAL", "TANGENT") if directions else ("POSITION",)
                ):
                    if key not in attrs or (key, attrs[key]) in used:
                        continue
                    used.add((key, attrs[key]))
                    acc = self.doc["accessors"][attrs[key]]
                    values = array(self.doc, self.bin, attrs[key])
                    values[:, :3] = values[:, :3] @ rot + (
                        offset if key == "POSITION" else 0
                    )
                    if key == "POSITION" or "min" in acc:
                        acc.update(
                            min=values.min(0).tolist(), max=values.max(0).tolist()
                        )
                    del values


def assemble(source, capture, registered, body_maps, out, *, scene, skin):
    from scipy.spatial.transform import Rotation

    native = np.load(capture, allow_pickle=False)
    with np.load(registered) as reg:
        if not np.allclose(native["frames"], reg["body_frames"], atol=5e-5, rtol=0):
            raise ValueError("Runtime body bind frames differ from the registered body")
        if not np.array_equal(native["joint_names"], reg["body_joints"]):
            raise ValueError("Registered body joint order differs")
        # Blender artist frame (anterior, left, superior) was already converted to
        # glTF Y-up in the approved card deliverable. Undo only that basis change.
        to_portrait = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])
        rot = to_portrait @ reg["portrait_to_dna_rotation"]
        offset = reg["portrait_to_dna_translation"].copy()
        native_seam = float(
            np.max(
                np.linalg.norm(
                    reg["head_cm"][reg["head_border"]]
                    - reg["body_cm"][reg["body_correspondence"]],
                    axis=1,
                )
            )
            * 10
        )
        head_height = float(reg["head_cm"][:, 1].max() * 0.01)
    floor = float(native["positions"][:, 1].min())
    offset[1] -= floor
    model = Model(source)
    doc = model.doc
    if (
        len(doc["nodes"]) != 1
        or doc["nodes"][0].get("name") != "Hair"
        or any(
            k in doc["nodes"][0]
            for k in ("matrix", "rotation", "translation", "scale", "children")
        )
    ):
        raise ValueError("Supply the signed, baked Hair card delivery")
    model.transform_geometry(rot, offset)
    head_index = native["joint_names"].tolist().index("head")
    hair_faces = 0
    for prim in doc["meshes"][0]["primitives"]:
        if prim.get("mode", 4) != 4 or prim.get("targets"):
            raise ValueError("Expected triangle cards without targets")
        attrs = prim["attributes"]
        required = {"POSITION", "NORMAL", "TANGENT", "TEXCOORD_0"}
        if not required <= attrs.keys():
            raise ValueError("Card tangent frame or UVs missing")
        n = doc["accessors"][attrs["POSITION"]]["count"]
        ids = np.zeros((n, 4), "<u2")
        ids[:, 0] = head_index
        weight = np.zeros((n, 4), "<f4")
        weight[:, 0] = 1
        attrs["JOINTS_0"] = model.attribute(ids, "VEC4")
        attrs["WEIGHTS_0"] = model.attribute(weight, "VEC4")
        hair_faces += doc["accessors"][prim["indices"]]["count"] // 3
        doc["materials"][prim["material"]].setdefault("extras", {}).setdefault(
            "bureau", {}
        )["response"] = "strands"
    doc["nodes"][0]["skin"] = 0
    xyz = native["positions"].copy()
    xyz[:, 1] -= floor
    joints, weights, dropped = skin4(
        len(xyz), native["skin_vertices"], native["skin_joints"], native["skin_weights"]
    )
    # Preserve UV seams and Mikk tangent sign while indexing identical corners.
    loops = native["loops"]
    key = np.column_stack((loops, native["uv"], native["normal"], native["tangent"]))
    _, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
    src = loops[first]
    attrs = {}
    for semantic, a, kind in (
        ("POSITION", xyz[src].astype("<f4"), "VEC3"),
        ("NORMAL", native["normal"][first], "VEC3"),
        ("TANGENT", native["tangent"][first], "VEC4"),
        ("TEXCOORD_0", native["uv"][first], "VEC2"),
        ("JOINTS_0", joints[src], "VEC4"),
        ("WEIGHTS_0", weights[src], "VEC4"),
    ):
        attrs[semantic] = model.attribute(a, kind, bounds=semantic == "POSITION")
    tri = inverse[native["triangles"]].astype("<u4")
    if hair_faces > 40000 or hair_faces + len(tri) > 150000:
        raise ValueError("GLB triangle budget exceeded")
    pbr = {
        "baseColorTexture": model.texture(body_maps["albedo"]),
        "metallicFactor": 0,
        "roughnessFactor": 0.62,
    }
    doc["materials"].append(
        {
            "name": "Body skin",
            "pbrMetallicRoughness": pbr,
            "normalTexture": model.texture(body_maps["normal"]),
            "extras": {"bureau": {"response": "skin"}},
        }
    )
    prim = {
        "attributes": attrs,
        "indices": model.attribute(tri.ravel(), "SCALAR"),
        "material": len(doc["materials"]) - 1,
        "mode": 4,
    }
    doc["meshes"].append({"name": "Body", "primitives": [prim]})
    doc["nodes"].append({"name": "Body", "mesh": len(doc["meshes"]) - 1, "skin": 0})
    frames = native["frames"].copy()
    frames[:, :3, 3] *= 0.01
    frames[:, 1, 3] -= floor
    parents = native["parents"]
    joint_ids = np.arange(len(frames)) + len(doc["nodes"])
    roots = []
    for i, (name, parent) in enumerate(
        zip(native["joint_names"], parents, strict=True)
    ):
        if parent == i:
            local = frames[i]
            roots.append(int(joint_ids[i]))
        else:
            if not 0 <= parent < i:
                raise ValueError("Parent must precede its child")
            local = np.linalg.solve(frames[parent], frames[i])
            doc["nodes"][joint_ids[parent]].setdefault("children", []).append(
                int(joint_ids[i])
            )
        node = {
            "name": str(name),
            "translation": local[:3, 3].tolist(),
            "rotation": Rotation.from_matrix(local[:3, :3]).as_quat().tolist(),
        }
        doc["nodes"].append(node)
    if len(roots) != 1:
        raise ValueError("Expected a single body skeleton")
    ibm = np.linalg.inv(frames).transpose(0, 2, 1).reshape(-1, 16).astype("<f4")
    doc["skins"] = [
        {
            "name": skin,
            "skeleton": roots[0],
            "joints": joint_ids.tolist(),
            "inverseBindMatrices": model.attribute(ibm, "MAT4"),
        }
    ]
    doc["nodes"].append({"name": "HeroRoot", "children": [0, 1, *roots]})
    doc["scenes"] = [{"name": scene, "nodes": [len(doc["nodes"]) - 1]}]
    write_glb(out, doc, model.bin)
    return {
        "hair_triangles": hair_faces,
        "body_triangles": len(tri),
        "total_triangles": len(tri) + hair_faces,
        "native_neck_border_max_mm": native_seam,
        "body_joints": len(frames),
        "height": head_height - floor,
        "eye_height": float(native["eyes"][:, 1].mean() - floor),
        "native_eye_extents_mm": native["native_eye_extents_mm"].tolist(),
        "top_four_max_discarded_weight": dropped,
        "portrait_glb_to_bind_rotation": rot.tolist(),
        "portrait_glb_to_bind_translation_m": offset.tolist(),
    }


def inspect_model(path, *, require_hair=True):
    """Read back geometry, binding and material data independently of the writer."""
    import hashlib

    doc, blob = read_glb(path)
    roots = doc["scenes"][doc.get("scene", 0)]["nodes"]
    for i in roots:
        n = doc["nodes"][i]
        if not (
            np.allclose(
                n.get("matrix", np.eye(4).ravel()), np.eye(4).ravel(), atol=1e-6, rtol=0
            )
            and np.allclose(n.get("translation", [0] * 3), 0, atol=1e-6, rtol=0)
            and np.allclose(
                n.get("rotation", [0, 0, 0, 1]), [0, 0, 0, 1], atol=1e-6, rtol=0
            )
            and np.allclose(n.get("scale", [1] * 3), 1, atol=1e-6, rtol=0)
        ):
            raise ValueError("The scene root must be an identity transform")
    parts = {}
    max_error = 0
    hair = hashlib.sha256()
    floor = None
    for n in doc["nodes"]:
        if "mesh" not in n:
            continue
        part = n["name"]
        parts[part] = 0
        for prim in doc["meshes"][n["mesh"]]["primitives"]:
            attrs = prim["attributes"]
            required = {
                "POSITION",
                "NORMAL",
                "TANGENT",
                "TEXCOORD_0",
                "JOINTS_0",
                "WEIGHTS_0",
            }
            if (
                not required <= attrs.keys()
                or "WEIGHTS_1" in attrs
                or "JOINTS_1" in attrs
                or prim.get("targets")
            ):
                raise ValueError(
                    f"Invalid DNA body primitive attributes or morph targets on {part}"
                )
            if prim.get("mode", 4) != 4:
                raise ValueError("Expected indexed triangles")
            vs = {k: array(doc, blob, v) for k, v in attrs.items()}
            w = vs["WEIGHTS_0"]
            if (
                not all(np.isfinite(a).all() for a in vs.values())
                or w.min() < 0
                or w.max() > 1
            ):
                raise ValueError(f"Invalid vertex data on {part}")
            err = float(np.max(np.abs(w.sum(axis=1) - 1)))
            if err > 0.001:
                raise ValueError("Skin weights do not sum to one")
            max_error = max(max_error, err)
            if not np.allclose(
                np.linalg.norm(vs["NORMAL"], axis=1), 1, atol=0.001
            ) or not np.allclose(
                np.linalg.norm(vs["TANGENT"][:, :3], axis=1), 1, atol=0.001
            ):
                raise ValueError(f"Invalid normals or tangents on {part}")
            idx = array(doc, blob, prim["indices"]).ravel()
            if idx.max() >= len(w) or len(idx) % 3:
                raise ValueError("Invalid triangle indices")
            parts[part] += len(idx) // 3
            if part == "Body":
                y = float(vs["POSITION"][:, 1].min())
                floor = y if floor is None else min(y, floor)
            if part == "Hair":
                for k in sorted(required):
                    hair.update(vs[k].tobytes())
                hair.update(idx.astype("<u4").tobytes())
                mat = doc["materials"][prim["material"]]
                for ref in (
                    mat["pbrMetallicRoughness"]["baseColorTexture"],
                    mat["normalTexture"],
                ):
                    image = doc["images"][doc["textures"][ref["index"]]["source"]]
                    view = doc["bufferViews"][image["bufferView"]]
                    i = view.get("byteOffset", 0)
                    hair.update(blob[i : i + view["byteLength"]])
    if "Body" not in parts or (require_hair and "Hair" not in parts) or floor is None or abs(floor) > 0.001:
        raise ValueError("Headless body and cards must stand on the metre floor")
    return {
        "parts": parts,
        "weight_sum_max_error": max_error,
        "card_payload_sha256": hair.hexdigest() if "Hair" in parts else None,
        "floor_y_m": floor,
        "glb_morph_targets": 0,
        "materials": [m["extras"]["bureau"]["response"] for m in doc["materials"]],
    }


def dressed_model(source, base, baseline, *, garment_parts=None):
    """Accept the wardrobe team's completed headless GLB on the existing bind skeleton."""
    import shutil

    from .shape_rig import read_glb

    has_hair = "Hair" in baseline["parts"]
    delivered = inspect_model(source, require_hair=has_hair)
    garments = sorted(p for p in delivered["parts"] if p.startswith("Garment."))
    if garment_parts is not None:
        required = set(garment_parts)
        if not required <= set(garments):
            raise ValueError(
                f"Dressed model missing required garment parts: {sorted(required - set(garments))}"
            )
    elif not garments:
        raise ValueError("Dressed model needs at least one Garment.* mesh")
    if has_hair and delivered["card_payload_sha256"] != baseline["card_payload_sha256"]:
        raise ValueError("Dressed model modified the signed hair cards")

    def bind(path):
        doc, buf = read_glb(path)
        (skin,) = doc["skins"]
        nodes = doc["nodes"]
        acc = doc["accessors"][skin["inverseBindMatrices"]]
        view = doc["bufferViews"][acc["bufferView"]]
        ids = skin["joints"]
        if (
            acc["type"] != "MAT4"
            or acc["componentType"] != 5126
            or acc["count"] != len(ids)
        ):
            raise ValueError("Invalid inverse bind matrices")
        matrices = np.ndarray(
            (len(ids), 16),
            dtype="<f4",
            buffer=buf,
            offset=view.get("byteOffset", 0) + acc.get("byteOffset", 0),
            strides=(view.get("byteStride", 64), 4),
        )
        return [nodes[i]["name"] for i in ids], matrices

    names, matrices = bind(source)
    old_names, old_matrices = bind(base)
    if names != old_names or not np.allclose(matrices, old_matrices, rtol=0, atol=1e-5):
        raise ValueError("Wardrobe skeleton differs from the native bind")
    if sum(delivered["parts"].values()) > 150000:
        raise ValueError("Dressed model exceeds 150,000 triangles")
    shutil.copyfile(source, base)
    return delivered
