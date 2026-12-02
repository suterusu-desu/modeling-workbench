import json
import struct

import numpy as np
import pytest
from PIL import Image

from workbench.hair_import.adapt_fit import damp_offset, influence, streams
from workbench.hair_import.cards import read_card, unpack_atlas
from workbench.hair_import.interchange import bind_points
from workbench.hair_import.mattes import registered_inputs
from workbench.hair_import.pigment import card_srgb
from workbench.hair_import.studio import VIEWS


def test_review_requires_same_registered_photographs_and_masks(tmp_path):
    photos, mattes = tmp_path / "photos", tmp_path / "masks"
    photos.mkdir()
    mattes.mkdir()
    for view in VIEWS:
        Image.new("RGB", (8, 8)).save(photos / f"{view}.png")
        Image.new("L", (8, 8), 255).save(mattes / f"{view}.png")
    inputs = (tmp_path, photos, mattes, "{view}.png")
    registered_inputs(*inputs)
    registered_inputs(*inputs, verify_only=True)
    Image.new("RGB", (8, 8), "red").save(photos / "front.png")
    with pytest.raises(ValueError, match="changed after fitting"):
        registered_inputs(*inputs, verify_only=True)
    Image.new("L", (8, 8), 10).save(mattes / "back.png")
    with pytest.raises(ValueError, match="disagree for back"):
        registered_inputs(*inputs, verify_only=True)


def test_native_card_rejects_invalid_index_and_truncation(tmp_path):
    path = tmp_path / "card.bin"

    def encode(indices):
        fields = (
            np.eye(3, dtype="<f4"),
            np.eye(3, dtype="<f4"),
            np.eye(3, dtype="<f4"),
            np.ones(3, "<f4"),
            np.zeros((3, 2), "<f4"),
            np.array(indices, "<i4"),
        )
        return b"CRD1" + b"".join(
            struct.pack("<i", len(v)) + v.tobytes() for v in fields
        )

    path.write_bytes(encode([0, 1, 2]))
    assert read_card(path)[-1].tolist() == [[0, 1, 2]]
    for bad in (
        encode([0, 1, 3]),
        encode([0, 1, 2])[:-1],
        encode([0, 1, 2]) + b"trash",
    ):
        path.write_bytes(bad)
        with pytest.raises(ValueError):
            read_card(path)


def test_compact_atlas_preserves_linear_packed_channels(tmp_path):
    paths = ["axis.png", "attributes.png"]
    rng = np.random.default_rng(72)
    a = rng.integers(0, 256, (7, 9, 4), dtype=np.uint8)
    b = rng.integers(0, 256, (11, 8, 4), dtype=np.uint8)
    for path, pixels in zip(paths, (a, b), strict=True):
        Image.fromarray(pixels).save(tmp_path / path)
    doc = [{"layout": 2, "textures": [{"file": p} for p in paths] + [None]}]
    (tmp_path / "card-assets.json").write_text(json.dumps(doc))
    out = tmp_path / unpack_atlas(tmp_path)[0]["folder"]
    for name, expected in (
        ("root", a[..., 3]),
        ("alpha", b[..., 0]),
        ("depth", b[..., 1]),
        ("id", b[..., 2]),
        ("tangent", a[..., :3]),
    ):
        assert np.array_equal(np.array(Image.open(out / (name + ".png"))), expected)
    rgba = np.array(Image.open(out / "colour-coverage.png"))
    assert np.array_equal(rgba[..., 3], b[..., 0])
    assert (rgba[..., :3] == card_srgb()).all()


def test_bind_keeps_signed_offsets_and_edge_overhang():
    class Triangle:
        def find_nearest(self, _):
            return (None, None, 0, 0)

    v = np.eye(3)
    p = np.array([[0.55, 0.43, 0.05], [1.2, -0.1, 0.06]])
    ids, coords, error = bind_points(Triangle(), v, np.array([[0, 1, 2]]), p)
    assert ids.tolist() == [0, 0] and error < 1e-6
    assert coords[1, 0] < 0


def test_irregular_artist_curves_keep_roots_and_capillary_bound(tmp_path):
    p = tmp_path / "UE.bin"
    counts = np.array([3, 4], "<u2")
    coords = np.array(
        [[0, 0, 0], [0, 0, 1], [0, 0, 6], [5, 0, 0], [5, 0, 0.5], [5, 0, 2], [5, 0, 6]],
        "<f4",
    )
    arrays = (
        counts,
        coords,
        np.ones(7, "<f4") * 0.004,
        np.zeros((2, 2), "<f4"),
        np.empty((0, 3), "<i4"),
    )
    p.write_bytes(
        b"GUR1" + b"".join(struct.pack("<i", len(a)) + a.tobytes() for a in arrays)
    )
    counts, starts, x, arc, frac, _ = streams(
        p, {"linear": 100 * np.eye(3), "shift": np.zeros(3)}
    )
    assert starts.tolist() == [0, 3] and np.allclose(
        arc, [0, 0.01, 0.06, 0, 0.005, 0.02, 0.06]
    )
    assert (influence(arc, frac)[arc <= 0.012] == 0).all()
    guides = np.zeros((2, 33, 3))
    guides[:, :, 2] = np.linspace(0, 0.06, 33)
    guides[:, :, 0] = np.array([0.002, 0.051])[:, None]
    offset = damp_offset(x, starts, counts, arc, frac, guides)
    assert (offset[arc <= 0.012] == 0).all()
    assert 0 < np.linalg.norm(offset, axis=1).max() <= 0.0008001
