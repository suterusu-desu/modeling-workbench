import struct

import pytest

from workbench import shape_rig as face_rig


def test_canonical_shapes():
    assert len(set(face_rig.SHAPES)) == 52
    for name in (
        "tongueOut",
        "mouthClose",
        "jawOpen",
        "eyeLookInLeft",
        "mouthShrugLower",
    ):
        assert name in face_rig.SHAPES


def test_morph_payload_rejects_empty_and_invalid_sparse_data():
    doc = {
        "bufferViews": [
            {"buffer": 0, "byteLength": 1},
            {"buffer": 0, "byteOffset": 1, "byteLength": 12},
        ]
    }
    accessor = {
        "count": 2,
        "sparse": {
            "count": 1,
            "indices": {"bufferView": 0, "componentType": 5121},
            "values": {"bufferView": 1},
        },
    }
    assert not face_rig.displaced(doc, bytes(13), accessor)
    assert face_rig.displaced(
        doc, bytes([1]) + struct.pack("<3f", 0.03, 0, 0), accessor
    )
    with pytest.raises(ValueError, match="sparse morph indices"):
        face_rig.displaced(doc, bytes([2]) + bytes(12), accessor)
