"""Physical scalp trial regressions at the representation boundaries."""

import numpy as np
from PIL import Image

from workbench.hair_author.cage_artist import deform
from workbench.hair_author.cage_cards import atlas, volume_carrier


def test_lattice_pins_follicles_and_preserves_an_identity_envelope():
    hair = np.array([[[0.04, 0, 0], [0.04, 0, 0.025], [0.04, 0, 0.05]]], "f4")
    cage = np.tile([-0.05, 0.08, 0.04, 0.04, 0.04], (8, 1))
    center = np.zeros(3)
    np.testing.assert_array_equal(deform(hair, center, cage, cage), hair)
    bigger = cage.copy()
    bigger[:, 2:] += 0.007
    moved = deform(hair, center, cage, bigger)
    np.testing.assert_array_equal(moved[:, 0], hair[:, 0])
    np.testing.assert_allclose(moved[0, -1], hair[0, -1] + [0.007, 0, 0], atol=1.0e-8)


def test_volume_carrier_discards_unsupported_forehead_and_feathers_open_edges():
    grid = np.indices((11, 11)).reshape(2, -1).T
    patch = np.c_[grid * 0.002, np.zeros(len(grid))]
    index = np.arange(len(grid)).reshape(11, 11)
    a, b, c, d = [
        s.ravel()
        for s in (index[:-1, :-1], index[1:, :-1], index[:-1, 1:], index[1:, 1:])
    ]
    tri = np.concatenate([np.c_[a, b, c], np.c_[b, d, c]])
    points, faces, weight = volume_carrier(
        np.vstack([patch, patch + [0.1, 0, 0]]),
        np.vstack([tri, tri + len(patch)]),
        patch,
        voxel=0.001,
        inset=0,
    )
    assert len(faces) == len(tri)
    assert points[faces, 0].max() < 0.025
    assert np.min(weight[faces]) == 0 and np.max(weight[faces]) == 1


def test_atlas_has_open_background_and_tapered_fibres(tmp_path):
    path = tmp_path / "atlas.png"
    atlas(path, size=512, lanes=2)
    rgba = np.asarray(Image.open(path))
    assert rgba.shape == (512, 512, 4)
    alpha = rgba[:, :, 3]
    assert np.all(alpha[-1] == 0)
    assert np.count_nonzero(alpha[160]) > np.count_nonzero(alpha[480]) > 0
