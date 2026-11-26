import unittest

import numpy as np

from workbench.fitting.guide_synthesis import front_depth, stationary_offset, pose_change, fit_depth_field, evaluate_depth_field, change_band

WINDOW, CELL = (0., 1., 0., 1.), .02

def chart():
    a = (np.arange(50) + .5) * CELL
    return np.meshgrid(a, a)

def dome(A, B, centre=(.5, .5), radius=.3, height=.1):
    r2 = ((A - centre[0]) ** 2 + (B - centre[1]) ** 2) / radius ** 2
    return -height * np.clip(1 - r2, 0, None)

def square(depth, size=2.):
    positions = np.array([[-size, depth, -size], [size, depth, -size], [size, depth, size], [-size, depth, size]], float)
    return positions, np.array([[0, 1, 2], [0, 2, 3]])

class FrontDepthTests(unittest.TestCase):
    def test_keeps_the_nearest_surface_and_its_triangle(self):
        back, tb = square(.5)
        front = np.array([[.2, .2, .2], [.8, .2, .2], [.2, .2, .8]])          # a smaller triangle nearer the viewer
        positions = np.r_[back, front]; triangles = np.r_[tb, [[4, 5, 6]]]
        result = front_depth(positions, triangles, window=WINDOW, cell=CELL)
        A, B = chart(); inside = (A > .2) & (B > .2) & (A + B < 1.)
        np.testing.assert_allclose(result['depth'][inside], .2)
        np.testing.assert_allclose(result['depth'][~inside & (A + B > 1.02)], .5)
        self.assertTrue(np.all(result['triangle_index'][inside] == 2))
        self.assertEqual(result['public_metrics']['covered_share'], 1.)
        farthest = front_depth(positions, triangles, window=WINDOW, cell=CELL, front='max')
        np.testing.assert_allclose(farthest['depth'], .5)

    def test_interpolates_depth_across_a_tilted_triangle_and_leaves_empty_cells(self):
        positions = np.array([[0., 0., 0.], [1., .5, 0.], [0., 0., 1.]]); triangles = np.array([[0, 1, 2]])
        result = front_depth(positions, triangles, window=WINDOW, cell=CELL)
        A, B = chart(); inside = A + B < .98
        np.testing.assert_allclose(result['depth'][inside], .5 * A[inside], atol=1e-12)
        self.assertTrue(np.isnan(result['depth'][A + B > 1.02]).all())

    def test_refuses_bad_triangles_and_axes(self):
        positions, triangles = square(.5)
        with self.assertRaisesRegex(ValueError, 'index the supplied'):
            front_depth(positions, triangles + 4, window=WINDOW, cell=CELL)
        with self.assertRaisesRegex(ValueError, 'distinct axes'):
            front_depth(positions, triangles, window=WINDOW, cell=CELL, depth_axis=0)

class StationaryOffsetTests(unittest.TestCase):
    def test_recovers_a_smooth_offset_on_the_still_support_only(self):
        A, B = chart(); target = dome(A, B)
        smooth = .01 + .02 * A - .01 * B ** 2
        moving = -.03 * np.exp(-((A - .5) ** 2 + (B - .5) ** 2) / .01)                  # a part that moves: not support
        source = target - smooth + moving
        support = ((A - .5) ** 2 + (B - .5) ** 2) > .12
        result = stationary_offset(target, source, support, window=WINDOW, cell=CELL, stride=2, smoothing=0.)
        np.testing.assert_allclose(result['offset'][support], smooth[support], atol=1e-3)
        self.assertLess(result['public_metrics']['support_mad_after'], .1 * result['public_metrics']['support_mad_before'])
        with self.assertRaisesRegex(ValueError, 'Fewer than 10'):
            stationary_offset(target, source, np.zeros_like(support), window=WINDOW, cell=CELL)

    def test_trimming_drops_support_that_moved(self):
        A, B = chart(); target = dome(A, B)
        smooth = .01 + .02 * A - .01 * B ** 2
        moved = .015 * np.exp(-((A - .2) ** 2 + (B - .8) ** 2) / .004)                   # declared still, but it moved
        source = target - smooth + moved
        support = ((A - .5) ** 2 + (B - .5) ** 2) > .12
        # a smoothed fit (an interpolating one absorbs the moved part and leaves nothing to trim)
        plain = stationary_offset(target, source, support, window=WINDOW, cell=CELL, stride=2, smoothing=1e-3)
        trimmed = stationary_offset(target, source, support, window=WINDOW, cell=CELL, stride=2, smoothing=1e-3, trim=3.,
                                    trim_floor=2e-4)
        clean = support & (moved < 1e-4)
        err = lambda r: np.abs(r['offset'] - smooth)[clean].max()
        self.assertLess(err(trimmed), 1e-3)
        self.assertLess(err(trimmed), .5 * err(plain))
        self.assertFalse(trimmed['support_used'][support & (moved > .005)].any())
        self.assertGreater(trimmed['public_metrics']['support_kept_share'], .8)
        self.assertNotIn('support_kept_share', plain['public_metrics'])
        self.assertTrue(np.array_equal(plain['support_used'], support & np.isfinite(target) & np.isfinite(source)))
        with self.assertRaisesRegex(ValueError, 'trim'):
            stationary_offset(target, source, support, window=WINDOW, cell=CELL, trim=-1.)
        with self.assertRaisesRegex(ValueError, 'trim'):
            stationary_offset(target, source, support, window=WINDOW, cell=CELL, trim=3., trim_rounds=0)

class PoseChangeTests(unittest.TestCase):
    def test_recovers_the_common_change_and_reports_the_disagreement(self):
        A, B = chart(); neutral = dome(A, B); rng = np.random.default_rng(3)
        change = -.02 * np.exp(-((A - .5) ** 2 + (B - .6) ** 2) / .02)                  # a lid coming forward
        support = ((A - .5) ** 2 + (B - .55) ** 2) > .16
        style = .004 * np.sin(6 * A) * np.cos(5 * B)                                     # the generator's own detail
        noise = lambda: rng.normal(0, .0005, A.shape)
        rest = np.stack([neutral + style + k * .003 + .002 * A * k + noise() for k in range(4)])
        pose = np.stack([neutral + style + change - k * .002 + .001 * B * k + noise() for k in range(4)])
        result = pose_change(rest, pose, support, window=WINDOW, cell=CELL, reference=neutral, stride=2, smoothing=1e-8)
        np.testing.assert_allclose(result['change'], change, atol=2.5e-3)
        self.assertLess(np.median(np.abs(result['change'] - change)), 1e-3)
        self.assertLess(result['public_metrics']['spread_median'], 2e-3)
        # the rest consensus is aligned to the reference up to the generator's own style
        self.assertLess(np.median(np.abs(result['rest_consensus'] - neutral - style)), 1.5e-3)

    def test_holes_are_screened_after_alignment(self):
        A, B = chart(); neutral = dome(A, B); support = ((A - .5) ** 2 + (B - .5) ** 2) > .16
        hole = (np.abs(A - .5) < .06) & (np.abs(B - .5) < .04)
        rest = np.stack([neutral + .03 + .01 * k for k in range(3)])               # far behind before alignment
        cut = rest.copy(); cut[1][hole] += .05                                     # one variant is cut through
        result = pose_change(cut, rest, support, window=WINDOW, cell=CELL, reference=neutral, stride=2, smoothing=1e-8,
                             behind=.01)
        np.testing.assert_allclose(result['rest_consensus'][hole], neutral[hole], atol=1e-4)
        self.assertTrue(np.all(result['rest_count'][hole] == 2))
        self.assertTrue(np.all(result['rest_count'][~hole] == 3))
        with self.assertRaisesRegex(ValueError, 'hole screen'):
            pose_change(rest, rest, support, window=WINDOW, cell=CELL, behind=0.)

    def test_a_misplaced_feature_shows_as_spread(self):
        A, B = chart(); neutral = dome(A, B); support = ((A - .5) ** 2 + (B - .5) ** 2) > .16
        rest = np.stack([neutral] * 3)
        pose = np.stack([neutral - .02 * np.exp(-((A - .5 - s) ** 2 + (B - .5) ** 2) / .005) for s in (-.06, 0., .06)])
        result = pose_change(rest, pose, support, window=WINDOW, cell=CELL, stride=2, smoothing=1e-8)
        near = (np.abs(A - .5) < .12) & (np.abs(B - .5) < .06)
        self.assertGreater(np.nanmedian(result['spread'][near]), 3e-3)

class DepthFieldTests(unittest.TestCase):
    def test_fits_a_smooth_field_ignores_outliers_and_honours_pins(self):
        rng = np.random.default_rng(1); points = rng.uniform(0, 1, (1500, 2))
        truth = lambda p: .01 * np.sin(3 * p[:, 0]) * np.cos(2 * p[:, 1])
        values = truth(points); spikes = rng.choice(len(points), 60, replace=False); values[spikes] -= .02
        pins = np.array([[.3, .7]])
        result = fit_depth_field(points, values, knots=.1, bending=1e-4, robust=.002, pins=pins, pin_values=[.004],
                                 box=(0, 1, 0, 1), evaluate_at=np.array([[.5, .5], [.3, .7]]))
        clean = np.setdiff1d(np.arange(len(points)), spikes)
        self.assertLess(np.median(np.abs(result['fitted'][clean] - truth(points[clean]))), 6e-4)
        self.assertLess(result['public_metrics']['pin_max_abs_error'], 5e-4)
        self.assertGreaterEqual(result['public_metrics']['downweighted_samples'], 50)
        again = evaluate_depth_field(result['coefficients'], result['box'], result['knots'], np.array([[.5, .5], [.3, .7]]))
        np.testing.assert_allclose(again['values'], result['evaluated'])

    def test_zero_anchors_hold_the_field_where_nothing_should_move(self):
        rng = np.random.default_rng(2); points = rng.uniform(.3, .7, (400, 2)); values = np.full(len(points), .01)
        ring = np.array([[np.cos(t) * .45 + .5, np.sin(t) * .45 + .5] for t in np.linspace(0, 2 * np.pi, 80, endpoint=False)])
        result = fit_depth_field(points, values, knots=.08, bending=1e-3, anchors=ring, anchor_weight=5., box=(0, 1, 0, 1),
                                 evaluate_at=ring)
        self.assertLess(np.abs(result['evaluated']).max(), 2e-3)
        self.assertLess(np.median(np.abs(result['fitted'] - .01)), 1.5e-3)

    def test_refuses_bad_input(self):
        with self.assertRaisesRegex(ValueError, 'inside the box'):
            fit_depth_field(np.array([[2., 2.]]), np.array([0.]), knots=.1, bending=0., box=(0, 1, 0, 1))
        with self.assertRaisesRegex(ValueError, 'Positive knot'):
            fit_depth_field(np.array([[.5, .5]]), np.array([0.]), knots=0., bending=0.)
