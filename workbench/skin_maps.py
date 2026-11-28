"""Inspect image dimensions for each glTF primitive's assigned PBR material."""

from io import BytesIO

from PIL import Image, UnidentifiedImageError

from .shape_rig import read_glb


def inspect(path):
    doc, payload = read_glb(path)
    sizes = {}

    def texture(ref):
        if ref is None:
            return None
        tex = doc["textures"][ref["index"]]
        source = tex.get("source")
        if source is None or "bufferView" not in doc["images"][source]:
            return {"verified": False}
        if source not in sizes:
            view = doc["bufferViews"][doc["images"][source]["bufferView"]]
            start = view.get("byteOffset", 0)
            try:
                with Image.open(
                    BytesIO(payload[start : start + view["byteLength"]])
                ) as im:
                    sizes[source] = dict(
                        image=source, width=im.width, height=im.height, format=im.format
                    )
            except (UnidentifiedImageError, OSError):
                sizes[source] = {"image": source, "verified": False}
        return sizes[source]

    result = []
    for node in doc.get("nodes", []):
        if "mesh" not in node:
            continue
        mesh = doc["meshes"][node["mesh"]]
        for index, primitive in enumerate(mesh["primitives"]):
            material = (
                doc["materials"][primitive["material"]]
                if "material" in primitive
                else {}
            )
            base = texture(
                material.get("pbrMetallicRoughness", {}).get("baseColorTexture")
            )
            normal = texture(material.get("normalTexture"))
            sufficient = bool(
                base
                and normal
                and (base.get("width"), base.get("height")) == (4096, 4096)
                and min(normal.get("width", 0), normal.get("height", 0)) >= 2048
            )
            result.append(
                dict(
                    node=node.get("name"),
                    mesh_index=node["mesh"],
                    primitive=index,
                    material=material.get("name"),
                    base_color=base,
                    normal=normal,
                    meets_face_dimensions=sufficient,
                )
            )
    return result
