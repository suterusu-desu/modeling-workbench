"""Small original skinned GLB with an offset floor, two named slots and distinct faces."""

import json
import struct

import pytest


@pytest.fixture
def asset(tmp_path):
    data = bytearray()
    views, accessors = [], []

    def accessor(rows, fmt, kind, component, **extra):
        data.extend(bytes(-len(data) % 4))
        start = len(data)
        for row in rows:
            data.extend(struct.pack("<" + fmt, *row))
        views.append(dict(buffer=0, byteOffset=start, byteLength=len(data) - start))
        accessors.append(
            dict(
                bufferView=len(views) - 1,
                componentType=component,
                count=len(rows),
                type=kind,
                **extra,
            )
        )
        return len(accessors) - 1

    positions = [(-0.6, 0.3, 0.2), (0.7, 0.3, 0.2), (0.2, 0.3, -0.6), (0.12, 2, 0.08)]
    pos = accessor(positions, "3f", "VEC3", 5126, min=[-0.6, 0.3, -0.6], max=[0.7, 2, 0.2])
    attrs = dict(
        POSITION=pos,
        TEXCOORD_0=accessor([(0, 0), (1, 0), (0.5, 1), (0.5, 0.6)], "2f", "VEC2", 5126),
        JOINTS_0=accessor([(0, 0, 0, 0)] * 4, "4B", "VEC4", 5121),
        WEIGHTS_0=accessor([(1, 0, 0, 0)] * 4, "4f", "VEC4", 5126),
    )
    primitives = []
    for i, indices in enumerate(([0, 1, 3, 1, 2, 3], [2, 0, 3, 0, 2, 1])):
        idx = accessor([(n,) for n in indices], "H", "SCALAR", 5123)
        primitives.append(dict(attributes=attrs, indices=idx, material=i))
    palette = [("Copper", [0.8, 0.22, 0.07, 1]), ("Jade", [0.08, 0.55, 0.35, 1])]
    doc = dict(
        asset={"version": "2.0"},
        scene=0,
        scenes=[dict(nodes=[0, 1])],
        nodes=[dict(name="Pivot"), dict(name="Shard", mesh=0, skin=0)],
        skins=[dict(joints=[0], skeleton=0)],
        meshes=[dict(name="Shard", primitives=primitives)],
        materials=[
            dict(
                name=n,
                doubleSided=True,
                pbrMetallicRoughness=dict(baseColorFactor=c, metallicFactor=0),
            )
            for n, c in palette
        ],
        accessors=accessors,
        bufferViews=views,
        buffers=[dict(byteLength=len(data))],
    )
    chunk = json.dumps(doc).encode()
    chunk += b" " * (-len(chunk) % 4)
    data.extend(bytes(-len(data) % 4))
    path = tmp_path / "sample.glb"
    path.write_bytes(
        struct.pack("<4sII", b"glTF", 2, 28 + len(chunk) + len(data))
        + struct.pack("<I4s", len(chunk), b"JSON")
        + chunk
        + struct.pack("<I4s", len(data), b"BIN\0")
        + data
    )
    return path
