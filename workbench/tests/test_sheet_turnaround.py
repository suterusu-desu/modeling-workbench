import numpy as np
from workbench.tripo_workflow.sheet_turnaround import VIEWS, frame_cells


def test_shared_frame_preserves_shapes_and_registers_only_visible_anchors():
    points = {}
    for i, v in enumerate(VIEWS):
        scale = 1 + 0.012 * i
        pts = {
            k: [64, scale * y + i]
            for k, y in (
                ("pupils", 52),
                ("chin", 100),
                ("crown", 8),
                ("ear_top", 47),
                ("ear_bottom", 70),
                ("neck_cut", 119),
            )
        }
        if v == "back":
            del pts["pupils"], pts["chin"]
        points[v] = pts
    size, boxes = frame_cells(points, dict.fromkeys(VIEWS, 64), 128)
    for v, (x0, y0, x1, y1) in boxes.items():
        assert min(x0, y0) >= -1e-8 and max(x1, y1) <= 128.000001
        assert np.isclose(x1 - x0, y1 - y0)
        if v != "back":
            assert np.isclose(
                (points[v]["chin"][1] - points[v]["pupils"][1]) * size / (y1 - y0), 48
            )
        else:
            center = (points[v]["ear_top"][1] + points[v]["ear_bottom"][1]) / 2
            assert np.isclose((center - points[v]["crown"][1]) * size / (y1 - y0), 50.5)
