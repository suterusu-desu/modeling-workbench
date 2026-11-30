"""Proportion comparisons preserve width and measure the same standing height."""

import numpy as np
import pytest
from PIL import Image, ImageDraw

from workbench.tripo_workflow.concepts import body_observations, proportion_strip


def test_equal_height_proportion_board(tmp_path):
    records = []
    align_height = 150
    pigment = (22, 49, 74)
    for scale in (1, 2):
        source = tmp_path / f"source-{scale}.png"
        image = Image.new("RGB", (100, 220), (200, 200, 200))
        # Two photographed mannequins are exact scaled copies.
        y, half_width = 12, 7 * scale
        ImageDraw.Draw(image).rectangle(
            (50 - half_width, y, 50 + half_width - 1, y + 90 * scale - 1), fill=pigment
        )
        image.save(source)
        observations = body_observations(
            source,
            (8, 92),
            {
                "chin_y": y + 12 * scale,
                "neck_to_trap_y": y + 14 * scale,
                "inseam_y": y + 48 * scale,
                "stations": {"waist": [50, y + 40 * scale]},
            },
        )
        assert observations["standing_px"] == 90 * scale
        assert observations["heads"] == 7.5
        assert observations["widths"]["waist"]["width_px"] == 14 * scale
        assert observations["inseam_fraction"] == pytest.approx(42 / 90, abs=1e-6)
        records.append((str(scale), observations))
    board = tmp_path / "strip.png"
    receipt = proportion_strip(board, records, align_height, title="Silhouette study")
    assert receipt["standing_height_px"] == align_height
    with Image.open(board) as image:
        matches = np.all(np.asarray(image) == pigment, axis=2)
        counts = np.sum(matches, axis=0)
        assert set(counts[counts > 0]) == {align_height}
        assert np.count_nonzero(counts) == 2 * round(14 * align_height / 90)
