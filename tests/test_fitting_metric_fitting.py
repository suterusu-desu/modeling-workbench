from pathlib import Path

import hashlib

import json

import tempfile

import unittest

import numpy as np

from scipy.sparse import coo_matrix, diags

from workbench.fitting.metric_fitting import planar_fem_metric, surface_fem_metric, rigid_deform, conform_to_surface

from workbench.fitting.geometry import closest_points

class PlanarMetricTests(unittest.TestCase):
    def setUp(self):
        # Nonuniform interior station: an index average does not reproduce planes.
        self.points = np.array([[0., 0], [2, 0], [2, 1], [0, 1], [.37, .29]])
        self.triangles = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]])
        self.parameters = {'units': 'm', 'frame': 'recorded orthonormal chart', 'relative_area_tolerance': 1e-12}

    def metric(self, points=None, triangles=None):
        return planar_fem_metric(self.points if points is None else points,
            self.triangles if triangles is None else triangles, **self.parameters)

    def matrix(self, result):
        return coo_matrix((result['stiffness_values'], (result['stiffness_rows'],
                          result['stiffness_columns'])), shape=result['stiffness_shape']).tocsr()

    def test_nonuniform_chart_reproduces_affine_interior_and_keeps_boundary_flux(self):
        result = self.metric(); k = self.matrix(result)
        self.assertGreater(np.linalg.norm(self.points[4]-self.points[:4].mean(0)), .5)
        np.testing.assert_allclose(k @ np.ones(5), 0, atol=2e-15)
        np.testing.assert_allclose((k @ self.points)[4], 0, atol=2e-15)
        self.assertGreater(np.linalg.norm((k @ self.points)[:4]), 1)
        np.testing.assert_array_equal(result['interior_vertices'], [4])
        np.testing.assert_array_equal(result['boundary_vertices'], [0, 1, 2, 3])

    def test_affine_energy_matches_integral_and_mass_matches_area(self):
        result = self.metric(); k = self.matrix(result)
        field = 2*self.points[:, 0]-3*self.points[:, 1]+7
        self.assertAlmostEqual(float(field @ k @ field), 2*(2**2+3**2), places=12)
        self.assertAlmostEqual(result['lumped_mass'].sum(), 2)
        np.testing.assert_allclose(k.toarray(), k.toarray().T, atol=1e-15)
        self.assertGreaterEqual(np.linalg.eigvalsh(k.toarray()).min(), -1e-14)

    def test_changing_length_units_preserves_stiffness_and_scales_mass_and_bending(self):
        first, second = self.metric(), self.metric(points=self.points*1000)
        a, b = self.matrix(first), self.matrix(second)
        np.testing.assert_allclose(a.toarray(), b.toarray(), rtol=2e-14, atol=1e-14)
        np.testing.assert_allclose(second['lumped_mass'], first['lumped_mass']*1e6)
        qa = a.T @ diags(1/first['lumped_mass']) @ a
        qb = b.T @ diags(1/second['lumped_mass']) @ b
        np.testing.assert_allclose(qb.toarray(), qa.toarray()/1e6, rtol=3e-14, atol=1e-18)

    def test_rigid_chart_transform_and_triangle_winding_do_not_change_metric(self):
        reference = self.matrix(self.metric()).toarray()
        rotation = np.array([[.6, -.8], [.8, .6]])
        triangles = self.triangles.copy(); triangles[1] = triangles[1, ::-1]
        result = self.metric(points=self.points @ rotation.T+[20, -50], triangles=triangles)
        np.testing.assert_allclose(self.matrix(result).toarray(), reference, rtol=2e-13, atol=2e-13)
        self.assertEqual(result['public_metrics']['orientation_counts'], [3, 1])

    def test_dirichlet_affine_field_is_recovered_without_invented_offset(self):
        result = self.metric(); k = self.matrix(result).toarray()
        field = .7*self.points[:, 0]-.4*self.points[:, 1]+3
        value = -k[4, :4] @ field[:4]/k[4, 4]
        self.assertAlmostEqual(value, field[4], places=13)

    def test_no_interior_reports_unknown_affine_check_not_a_pass(self):
        result = self.metric(points=self.points[:3], triangles=[[0, 1, 2]])
        self.assertIsNone(result['public_metrics']['affine_interior_defect'])
        self.assertEqual(result['interior_affine_load'].shape, (0, 2))

    def test_obtuse_elements_keep_signed_weights_and_valid_energy(self):
        result = self.metric(points=[[0., 0], [2., 0], [.1, .1]], triangles=[[0, 1, 2]])
        self.assertGreater(result['public_metrics']['positive_offdiagonal_entries'], 0)
        self.assertGreaterEqual(np.linalg.eigvalsh(self.matrix(result).toarray()).min(), -1e-13)

    def test_invalid_local_domains_refuse_without_inventing_adjacency(self):
        cases = [
            (self.points, np.vstack([self.triangles, self.triangles[0, ::-1]]), 'Duplicate'),
            (np.vstack([self.points, [9, 9]]), self.triangles, 'positive mass'),
            ([[0, 0], [1, 0], [2, 0]], [[0, 1, 2]], 'Degenerate'),
            ([[0, 0], [1, 0], [0, 1], [1, 1]], [[0, 1, 2], [1, 0, 3]], 'overlap'),
            ([[0, 0], [1, 0], [0, 1], [0, -1], [1, 2]], [[0, 1, 2], [1, 0, 3], [0, 1, 4]], 'Nonmanifold')]
        for points, triangles, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                self.metric(points=points, triangles=triangles)

    def test_units_frame_and_scale_free_condition_limit_are_explicit(self):
        for changed in ({'units': ''}, {'frame': ''}, {'relative_area_tolerance': 0},
                        {'relative_area_tolerance': float('nan')}):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                planar_fem_metric(self.points, self.triangles, **{**self.parameters, **changed})
        thin = [[0., 0], [1., 0], [.5, 1e-14]]
        for scale in (1e-3, 1., 1e3):
            with self.assertRaisesRegex(ValueError, 'ill-conditioned'):
                self.metric(points=np.asarray(thin)*scale, triangles=[[0, 1, 2]])

class SurfaceMetricTests(unittest.TestCase):
    parameters = {'units': 'm', 'frame': 'recorded world frame', 'relative_area_tolerance': 1e-12}

    def matrix(self, result):
        return coo_matrix((result['stiffness_values'], (result['stiffness_rows'],
                          result['stiffness_columns'])), shape=result['stiffness_shape']).toarray()

    @staticmethod
    def grid(nx=5, ny=4, spacing=(.3, .25), jitter=(.03, -.02)):
        # Nonuniform station offsets keep this from being an index-regular lattice.
        x, y = np.meshgrid(np.arange(nx) * spacing[0], np.arange(ny) * spacing[1], indexing='ij')
        points = np.c_[x.ravel(), y.ravel()]
        points[(np.arange(len(points)) % 3) == 1] += jitter
        index = np.arange(nx * ny).reshape(nx, ny); triangles = []
        for i in range(nx - 1):
            for j in range(ny - 1):
                a, b, c, d = index[i, j], index[i + 1, j], index[i + 1, j + 1], index[i, j + 1]
                triangles += [[a, b, c], [a, c, d]]
        return points, np.array(triangles), index

    def test_flat_patch_in_space_matches_the_planar_metric(self):
        chart, triangles, _ = self.grid()
        rotation = np.linalg.qr(np.array([[.3, -.8, .5], [.9, .2, -.1], [.1, .6, .8]]))[0]
        positions = np.c_[chart, np.zeros(len(chart))] @ rotation.T + [5., -2., 9.]
        planar, surface = planar_fem_metric(chart, triangles, **self.parameters), surface_fem_metric(positions, triangles, **self.parameters)
        np.testing.assert_allclose(self.matrix(surface), self.matrix(planar), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(surface['lumped_mass'], planar['lumped_mass'], rtol=1e-12)
        self.assertLess(surface['public_metrics']['interior_mean_curvature_max'], 1e-9)
        np.testing.assert_array_equal(surface['interior_vertices'], planar['interior_vertices'])

    def test_isometric_fold_keeps_the_intrinsic_metric_while_a_projection_distorts(self):
        chart, triangles, index = self.grid(jitter=(0., -.02))   # straight columns: the crease follows grid edges
        flat = np.c_[chart, np.zeros(len(chart))]
        folded = flat.copy(); crease = chart[index[2, 0], 0]
        side = chart[:, 0] > crease + 1e-12; angle = np.radians(70)
        dx = chart[side, 0] - crease
        folded[side, 0] = crease + dx * np.cos(angle); folded[side, 2] = dx * np.sin(angle)
        # The crease runs along grid edges, so no triangle straddles it: the fold is isometric.
        self.assertTrue(np.all((chart[triangles, 0] <= crease + 1e-12).all(1) | (chart[triangles, 0] >= crease - 1e-12).all(1)))
        before, after = surface_fem_metric(flat, triangles, **self.parameters), surface_fem_metric(folded, triangles, **self.parameters)
        np.testing.assert_allclose(self.matrix(after), self.matrix(before), rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(after['lumped_mass'], before['lumped_mass'], rtol=1e-12)
        projected = planar_fem_metric(folded[:, :2], triangles, **self.parameters)
        self.assertGreater(np.abs(self.matrix(projected) - self.matrix(before)).max(), .1)
        self.assertLess(projected['lumped_mass'].sum(), before['lumped_mass'].sum() * .8)

    def test_sphere_patch_reports_curvature_instead_of_a_reproduction_error(self):
        chart, triangles, _ = self.grid(9, 9, (.05, .05))
        radius = 2.; chart = chart - chart.mean(0)
        direction = np.c_[chart, np.full(len(chart), radius)]
        positions = radius * direction / np.linalg.norm(direction, axis=1, keepdims=True)
        result = surface_fem_metric(positions, triangles, **self.parameters)
        curvature = result['public_metrics']['interior_mean_curvature_max']
        self.assertAlmostEqual(curvature, 1 / radius, delta=.15 / radius)
        np.testing.assert_allclose(self.matrix(result) @ np.ones(len(positions)), 0, atol=1e-12)
        self.assertGreaterEqual(np.linalg.eigvalsh(self.matrix(result)).min(), -1e-12)

    def test_mixed_winding_is_reported_not_refused(self):
        chart, triangles, _ = self.grid()
        positions = np.c_[chart, .1 * chart[:, 0] ** 2]
        flipped = triangles.copy(); flipped[3] = flipped[3, ::-1]
        a, b = surface_fem_metric(positions, triangles, **self.parameters), surface_fem_metric(positions, flipped, **self.parameters)
        np.testing.assert_allclose(self.matrix(b), self.matrix(a), rtol=1e-12, atol=1e-13)
        self.assertEqual(a['public_metrics']['inconsistently_wound_edges'], 0)
        self.assertGreater(b['public_metrics']['inconsistently_wound_edges'], 0)

    def test_invalid_surfaces_refuse(self):
        chart, triangles, _ = self.grid()
        positions = np.c_[chart, np.zeros(len(chart))]
        cases = [(chart, triangles, 'Finite 3D'),
                 (positions, np.vstack([triangles, triangles[0, ::-1]]), 'Duplicate'),
                 ([[0., 0, 0], [1, 0, 0], [2, 0, 0]], [[0, 1, 2]], 'Degenerate'),
                 ([[0., 0, 0], [1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1]], [[0, 1, 2], [1, 0, 3], [0, 1, 4]], 'Nonmanifold')]
        for points, tri, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                surface_fem_metric(points, tri, **self.parameters)
        with self.assertRaises(ValueError):
            surface_fem_metric(positions, triangles, **{**self.parameters, 'units': ''})

class RelaxDisplacementTests(unittest.TestCase):
    parameters = {'units': 'm', 'frame': 'recorded world frame', 'relative_area_tolerance': 1e-12}

    def patch(self, n=9, curved=True):
        chart, triangles, index = SurfaceMetricTests.grid(n, n, (.1, .1), jitter=(.012, -.008))
        rest = np.c_[chart, .15 * chart[:, 0] ** 2 if curved else np.zeros(len(chart))]   # gently curved sheet
        rings = np.zeros(len(rest), bool)
        rings[index[:2].ravel()] = rings[index[-2:].ravel()] = rings[index[:, :2].ravel()] = rings[index[:, -2:].ravel()] = True
        return rest, triangles, index, rings

class RigidDeformTests(unittest.TestCase):
    parameters = RelaxDisplacementTests.parameters

    def folded_sheet(self, degrees):
        """A flat sheet whose held boundary is folded along x = median by the given angle (a closing lid)."""
        rest, triangles, index, held = RelaxDisplacementTests().patch(n=13, curved=False)
        middle = np.median(rest[:, 0]); angle = np.radians(degrees)
        folded = rest.copy(); right = rest[:, 0] > middle; lever = rest[right, 0] - middle
        folded[right, 0] = middle + lever * np.cos(angle); folded[right, 2] = lever * np.sin(angle)
        initial = rest.copy(); initial[held] = folded[held]
        return rest, triangles, held, initial

    def test_rigid_motion_of_all_handles_is_followed_exactly(self):
        rest, triangles, _, held = RelaxDisplacementTests().patch()
        rotation = np.linalg.qr(np.array([[.3, -.8, .5], [.9, .2, -.1], [.1, .6, .8]]))[0]
        moved = rest @ rotation.T + [.2, -.1, .05]
        initial = rest.copy(); initial[held] = moved[held]
        result = rigid_deform(rest, initial, triangles, held, iterations=400, **self.parameters)
        np.testing.assert_allclose(result['deformed'], moved, atol=1e-6)
        np.testing.assert_array_equal(result['deformed'][held], initial[held])
        self.assertLess(result['public_metrics']['energy_last'], 1e-10)

    def test_soft_targets_pull_free_vertices_and_zero_weight_changes_nothing(self):
        rest, triangles, held, initial = self.folded_sheet(90)
        plain = rigid_deform(rest, initial, triangles, held, iterations=40, **self.parameters)['deformed']
        zero = rigid_deform(rest, initial, triangles, held, iterations=40, targets=rest, target_weights=np.zeros(len(rest)),
                            **self.parameters)['deformed']
        np.testing.assert_allclose(zero, plain, atol=1e-12)
        goal = rest + [0, 0, .05]
        pulled = rigid_deform(rest, initial, triangles, held, iterations=60, targets=goal, target_weights=np.full(len(rest), 1e6),
                              **self.parameters)
        free = ~held
        np.testing.assert_allclose(pulled['deformed'][free], goal[free], atol=1e-4)
        np.testing.assert_array_equal(pulled['deformed'][held], initial[held])
        self.assertEqual(pulled['public_metrics']['soft_target_vertices'], int(free.sum()))
        with self.assertRaisesRegex(ValueError, 'both targets'):
            rigid_deform(rest, initial, triangles, held, targets=goal, **self.parameters)
        with self.assertRaisesRegex(ValueError, 'nonnegative weight'):
            rigid_deform(rest, initial, triangles, held, targets=goal, target_weights=-np.ones(len(rest)), **self.parameters)

    def test_intervals_keep_free_vertices_inside_and_loose_intervals_change_nothing(self):
        rest, triangles, held, initial = self.folded_sheet(90)
        free, n = ~held, len(rest)
        plain = rigid_deform(rest, initial, triangles, held, iterations=60, **self.parameters)
        loose = rigid_deform(rest, initial, triangles, held, iterations=60, interval_axis=2, lower=plain['deformed'][:, 2] - 1,
                             upper=np.full(n, np.nan), **self.parameters)
        np.testing.assert_allclose(loose['deformed'], plain['deformed'], atol=1e-12)
        self.assertEqual(loose['public_metrics']['interval_active'], 0)
        ceiling = .02
        self.assertGreater(plain['deformed'][free, 2].max(), ceiling + .01)
        capped = rigid_deform(rest, initial, triangles, held, iterations=200, interval_axis=2, lower=np.full(n, -np.inf),
                              upper=np.full(n, ceiling), **self.parameters)
        metrics = capped['public_metrics']
        self.assertLessEqual(capped['deformed'][free, 2].max(), ceiling)
        np.testing.assert_array_equal(capped['deformed'][held], initial[held])
        self.assertGreater(metrics['interval_active'], 0); self.assertEqual(metrics['interval_outside_after'], 0)
        self.assertEqual(metrics['interval_vertices'], int(free.sum()))
        self.assertLess(metrics['interval_penalty_residual'], 1e-3)
        # Only the bounded coordinate is pulled: the free material still follows the fold sideways.
        self.assertGreater(np.abs(capped['deformed'][free, 0] - rest[free, 0]).max(), .05)
        # A soft band without projection pulls toward it but the shape term keeps the material smooth.
        soft = rigid_deform(rest, initial, triangles, held, iterations=200, interval_axis=2, lower=np.full(n, -np.inf),
                            upper=np.full(n, ceiling), interval_weight=.5, project_active=False, **self.parameters)
        top = soft['deformed'][free, 2].max()
        self.assertLess(top, plain['deformed'][free, 2].max()); self.assertGreater(top, ceiling)
        self.assertFalse(soft['public_metrics']['interval_projected'])
        self.assertGreater(soft['public_metrics']['interval_outside_after'], 0)

    def test_interval_arguments_are_checked(self):
        rest, triangles, held, initial = self.folded_sheet(30)
        n = len(rest); bounds = dict(lower=np.zeros(n), upper=np.ones(n))
        with self.assertRaisesRegex(ValueError, 'interval_axis'):
            rigid_deform(rest, initial, triangles, held, interval_axis=3, **bounds, **self.parameters)
        with self.assertRaisesRegex(ValueError, 'interval_axis'):
            rigid_deform(rest, initial, triangles, held, lower=np.zeros(n), **self.parameters)
        with self.assertRaisesRegex(ValueError, 'interval_axis'):
            rigid_deform(rest, initial, triangles, held, interval_axis=1, lower=np.zeros(n - 1), upper=np.ones(n - 1), **self.parameters)
        with self.assertRaisesRegex(ValueError, 'lower <= upper'):
            rigid_deform(rest, initial, triangles, held, interval_axis=1, lower=np.ones(n), upper=np.zeros(n), **self.parameters)
        with self.assertRaisesRegex(ValueError, 'interval_weight'):
            rigid_deform(rest, initial, triangles, held, interval_axis=1, interval_weight=0., **bounds, **self.parameters)
        with self.assertRaisesRegex(ValueError, 'project_active'):
            rigid_deform(rest, initial, triangles, held, interval_axis=1, project_active=1, **bounds, **self.parameters)

    def test_region_of_a_larger_mesh_and_invalid_inputs(self):
        rest, triangles, index, held = RelaxDisplacementTests().patch()
        extra = np.array([[5., 5, 5], [6, 5, 5], [5, 6, 5]])
        full_rest, full_initial = np.vstack([rest, extra]), np.vstack([rest, extra + .3])
        result = rigid_deform(full_rest, full_initial, triangles, np.r_[held, np.zeros(3, bool)], **self.parameters)
        np.testing.assert_array_equal(result['deformed'][-3:], full_initial[-3:])
        loose = held.copy(); loose[index[0, 4]] = False
        with self.assertRaisesRegex(ValueError, 'interior'):
            rigid_deform(rest, rest, triangles, loose, **self.parameters)
        with self.assertRaisesRegex(ValueError, 'held flag'):
            rigid_deform(rest, rest, triangles, held[:-1], **self.parameters)
        with self.assertRaisesRegex(ValueError, 'iterations'):
            rigid_deform(rest, rest, triangles, held, iterations=0, **self.parameters)

def grid_triangles(columns, rows):
    index = np.arange(columns * rows).reshape(rows, columns)
    a, b, c, d = index[:-1, :-1].ravel(), index[:-1, 1:].ravel(), index[1:, 1:].ravel(), index[1:, :-1].ravel()
    return np.r_[np.c_[a, b, c], np.c_[a, c, d]]

def plane(x0, x1, y0, y1, z=0., columns=9, rows=9):
    """A flat support facing +z (counter-clockwise seen from +z)."""
    x, y = np.meshgrid(np.linspace(x0, x1, columns), np.linspace(y0, y1, rows))
    return np.c_[x.ravel(), y.ravel(), np.full(x.size, float(z))], grid_triangles(columns, rows)

class ClosestPointTests(unittest.TestCase):
    def test_zero_distance_vertex_query_survives_centroid_bound_roundoff(self):
        from unittest.mock import patch
        from scipy.spatial import cKDTree
        class RoundedTree:
            def __init__(self, positions): self.tree = cKDTree(positions)
            def query(self, points): return self.tree.query(points)
            def query_ball_point(self, points, radius):
                # Reproduce a few ulps of cross-platform radius disagreement.
                return self.tree.query_ball_point(points, np.asarray(radius)*(1-8*np.finfo(float).eps))
        source = np.array([[0., 0, 0], [1, 0, 0], [.2, .2, 0], [0, 1, .3]])
        tri = np.array([[0, 1, 2], [0, 2, 3]])
        for scale, shift in ((1., 0.), (.001, 0.), (1., 1000.)):
            co = source*scale+shift
            with patch('scipy.spatial.cKDTree', RoundedTree):
                result = closest_points(co, co, tri)
            np.testing.assert_allclose(result['points'], co, atol=1e-12, rtol=0)
            np.testing.assert_allclose(result['distances'], 0, atol=1e-12, rtol=0)

    def test_a_large_nearby_triangle_with_a_distant_centroid_is_found(self):
        # A long sliver passes 0.05 below the query; its centroid is 30 away. Small triangles near the query are 0.2 away.
        co = np.array([[-1, -.05, 0], [60, -.05, 0], [60, -.06, 0],        # sliver
                       [-.2, .2, 0], [.2, .2, 0], [0, .5, 0]], float)      # small triangle, centroid close to the query
        tri = np.array([[0, 1, 2], [3, 4, 5]])
        result = closest_points([[0., 0., 0.]], co, tri)
        self.assertEqual(int(result['triangles'][0]), 0)
        self.assertAlmostEqual(float(result['distances'][0]), .05, places=12)

    def test_no_queries_give_empty_results(self):
        co, tri = plane(-1, 1, -1, 1, columns=3, rows=3)
        result = closest_points(np.zeros((0, 3)), co, tri)
        self.assertEqual(result['points'].shape, (0, 3)); self.assertEqual(result['barycentric'].shape, (0, 3))
        self.assertEqual(result['distances'].shape, (0,)); self.assertEqual(result['triangles'].shape, (0,))

    def test_barycentric_weights_reconstruct_the_point_on_a_degenerate_triangle(self):
        co = np.array([[0., 0, 0], [1, 0, 0], [2, 0, 0]]); tri = np.array([[0, 1, 2]])
        result = closest_points([[1., 1, 0], [3., 0, 0], [.25, -2, 0]], co, tri)
        np.testing.assert_allclose(result['points'], [[1, 0, 0], [2, 0, 0], [.25, 0, 0]], atol=1e-12)
        np.testing.assert_allclose(result['barycentric'] @ co, result['points'], atol=1e-12)
        np.testing.assert_allclose(result['barycentric'].sum(axis=1), 1)

class ConformToSurfaceTests(unittest.TestCase):
    parameters = {'units': 'synthetic length', 'frame': 'synthetic orthonormal', 'relative_area_tolerance': 1e-9}

    def sheet(self, columns=11, rows=11, z=0., size=1.):
        rest, tri = plane(-size, size, -size, size, z=z, columns=columns, rows=rows)
        held = (np.abs(rest[:, 0]) == size) | (np.abs(rest[:, 1]) == size)
        return rest, tri, held

    def cylinder_case(self):
        """A sheet 1.1 times wider than an arc of a unit cylinder about z that turns 80 degrees away from the view axis
        (-y) on each side, laid over the arc with its boundary on it and seeded with pleats along the surface normal."""
        angles = np.radians(np.linspace(-88, 88, 89)); heights = np.linspace(-.6, .6, 25)
        a, h = np.meshgrid(angles, heights)
        support = np.c_[np.sin(a).ravel(), -np.cos(a).ravel(), h.ravel()]
        support_tri = grid_triangles(len(angles), len(heights))
        u, v = np.meshgrid(np.linspace(-1, 1, 41), np.linspace(-.4, .4, 17)); u, v = u.ravel(), v.ravel()
        turn = np.radians(80) * u
        rest = np.c_[1.1 * np.radians(80) * u, np.zeros_like(u), v]
        pleat = .06 * np.sin(3 * np.pi * u) ** 2 * np.cos(np.pi * v / .8)
        initial = np.c_[(1 + pleat) * np.sin(turn), -(1 + pleat) * np.cos(turn), v]
        held = (np.abs(u) == 1) | (np.abs(v) == .4)
        return rest, initial, grid_triangles(41, 17), held, support, support_tri, turn

    def test_the_sheet_stays_on_a_support_that_turns_away_where_a_view_axis_band_does_not(self):
        rest, initial, tri, held, support, support_tri, turn = self.cylinder_case()
        free = ~held; steep = free & (np.abs(turn) > np.radians(55))
        result = conform_to_surface(rest, initial, tri, held, support, support_tri, iterations=100, **self.parameters)
        # The same shape term with a band on the view axis only (the cylinder's depth at each vertex's column).
        depth = -np.cos(turn)
        banded = rigid_deform(rest, initial, tri, held, iterations=100, interval_axis=1, lower=depth, upper=depth,
                              **self.parameters)

        def off_cylinder(x):
            return np.abs(np.hypot(x[:, 0], x[:, 1]) - 1)
        chord = 1 - np.cos(np.radians(1))                  # facets of the support lie inside the cylinder by at most this
        metrics = result['public_metrics']
        self.assertTrue(metrics['converged'])
        self.assertLess(off_cylinder(result['deformed'])[free].max(), chord + 1e-9)
        self.assertEqual(metrics['band_outside_after'], 0); self.assertLess(metrics['band_max_after'], 1e-9)
        self.assertEqual(metrics['unsupported_after'], 0); self.assertEqual(metrics['supported_after'], int(free.sum()))
        self.assertEqual(metrics['support_facing_after'][1], 0)
        self.assertEqual(metrics['local_reversals_after'], 0)
        # The view-axis band only bounds the depth component of the pleat, which vanishes where the support turns away.
        self.assertGreater(off_cylinder(banded['deformed'])[steep].max(), 10 * chord)
        # The surplus is compressed along the surface and reported, not removed.
        self.assertLess(metrics['smallest_stretch_q01_after'], .95)
        np.testing.assert_array_equal(result['deformed'][held], initial[held])

    def test_all_zero_weights_reproduce_rigid_deform_exactly(self):
        rest, initial, tri, held, support, support_tri, _ = self.cylinder_case()
        plain = rigid_deform(rest, initial, tri, held, iterations=30, **self.parameters)
        zero = conform_to_surface(rest, initial, tri, held, support, support_tri, support_weights=0., iterations=30,
                                  **self.parameters)
        np.testing.assert_array_equal(zero['deformed'], plain['deformed'])
        self.assertEqual(zero['energies'], plain['energies'])
        self.assertEqual(zero['public_metrics']['support_vertices'], 0)

    def test_zero_weight_vertices_are_not_constrained_but_follow_their_neighbours(self):
        rest, initial, tri, held, support, support_tri, turn = self.cylinder_case()
        weight = (turn < 0).astype(float)                  # one half on the support, the other half free of it
        result = conform_to_surface(rest, initial, tri, held, support, support_tri, support_weights=weight,
                                    iterations=100, **self.parameters)
        metrics, free = result['public_metrics'], ~held
        self.assertEqual(metrics['support_vertices'], int((free & (weight > 0)).sum()))
        self.assertEqual(metrics['unconstrained_free_vertices'], int((free & (weight == 0)).sum()))
        self.assertEqual(metrics['band_outside_after'], 0)
        self.assertTrue(np.isnan(result['support_offset'][free & (weight == 0)]).all())
        # Facing is only measured where all three corners are weighted, and the report says how much that covers.
        measured = metrics['support_facing_measured_triangles']
        self.assertLess(measured, metrics['patch_triangles']); self.assertEqual(sum(metrics['support_facing_after']), measured)
        self.assertTrue(any('facing measured on' in text for text in result['warnings']))
        # Coupled through the shape term, the unweighted half is not the plain solve's result.
        plain = rigid_deform(rest, initial, tri, held, iterations=100, **self.parameters)['deformed']
        self.assertGreater(np.abs(result['deformed'] - plain)[free & (weight == 0)].max(), 1e-6)

    def test_offset_band_is_measured_along_the_support_normal_on_its_winding_side(self):
        support, support_tri = plane(-2, 2, -2, 2)
        rest, tri, held = self.sheet(z=.15)
        inside = conform_to_surface(rest, rest, tri, held, support, support_tri, lower=.1, upper=.2, **self.parameters)
        np.testing.assert_allclose(inside['deformed'], rest, atol=1e-12)  # already inside the band: nothing moves
        self.assertEqual(inside['public_metrics']['band_active'], 0)
        np.testing.assert_allclose(inside['support_offset'], .15, atol=1e-12)
        lifted = conform_to_surface(rest, rest, tri, held, support, support_tri, lower=.25, upper=.4, **self.parameters)
        height = lifted['deformed'][~held, 2]
        # Inside the band material is free (the held ring bows the sheet up); the active ones finish on the bound.
        self.assertTrue(((height > .25 - 1e-12) & (height < .4 + 1e-12)).all())
        self.assertGreater(int(np.count_nonzero(np.abs(height - .25) < 1e-12)), 0)
        self.assertGreater(height.max(), .26)
        self.assertEqual(lifted['public_metrics']['band_outside_after'], 0)
        self.assertEqual(lifted['public_metrics']['held_conflicts'], int(held.sum()))   # held rows stay at .15
        np.testing.assert_array_equal(lifted['deformed'][held], rest[held])
        flipped = conform_to_surface(rest, rest, tri, held, support, support_tri[:, ::-1], lower=-.2, upper=-.1,
                                     **self.parameters)
        np.testing.assert_allclose(flipped['support_offset'], -.15, atol=1e-12)
        self.assertEqual(flipped['public_metrics']['band_active'], 0)

    def test_held_vertices_keep_their_bytes_and_their_conflict_is_reported(self):
        support, support_tri = plane(-2, 2, -2, 2)
        rest, tri, held = self.sheet()
        initial = rest.copy(); initial[held, 2] = .05                      # the held ring sits off the zero band
        initial[~held, 2] = .3
        result = conform_to_surface(rest, initial, tri, held, support, support_tri, **self.parameters)
        np.testing.assert_array_equal(result['deformed'][held], initial[held])
        metrics = result['public_metrics']
        self.assertEqual(metrics['held_conflicts'], int(held.sum())); self.assertAlmostEqual(metrics['held_conflict_max'], .05)
        self.assertEqual(metrics['band_outside_after'], 0)
        self.assertTrue(any('Held vertices' in text for text in result['warnings']))
        unweighted = np.where(held, 0., 1.)
        quiet = conform_to_surface(rest, initial, tri, held, support, support_tri, support_weights=unweighted, **self.parameters)
        self.assertEqual(quiet['public_metrics']['held_conflicts'], 0)

    def test_material_pushed_past_an_open_support_boundary_is_not_counted_as_supported(self):
        support, support_tri = plane(-2, .3, -2, 2)                      # ends at x = .3 under the sheet
        rest, tri, held = self.sheet()
        initial = rest.copy(); initial[~held, 2] = .2
        result = conform_to_surface(rest, initial, tri, held, support, support_tri, **self.parameters)
        metrics = result['public_metrics']
        beyond = ~held & (rest[:, 0] > .3 + 1e-9)
        # The normal pull lands them level with the support: zero normal residual, yet off its edge.
        self.assertLess(np.abs(result['band_residual'][beyond]).max(), 1e-9)
        self.assertEqual(metrics['beyond_boundary_after'], int(beyond.sum()))
        self.assertEqual(metrics['unsupported_after'], int(beyond.sum()))
        self.assertEqual(metrics['supported_after'], int((~held).sum() - beyond.sum()))
        np.testing.assert_allclose(result['beyond_boundary'][beyond], rest[beyond, 0] - .3, atol=1e-6)
        self.assertTrue(any('open boundary' in text for text in result['warnings']))

    def test_moving_between_disconnected_support_parts_is_reported(self):
        left, left_tri = plane(-1.5, 1.2, -2, 2)
        right, right_tri = plane(1.3, 4, -2, 2)
        support = np.r_[left, right]; support_tri = np.r_[left_tri, right_tri + len(left)]
        rest, tri, held = self.sheet(size=.5)
        initial = rest.copy(); initial[held, 0] += 1.5                       # the held ring moves over the right part
        result = conform_to_surface(rest, initial, tri, held, support, support_tri, iterations=100, **self.parameters)
        metrics = result['public_metrics']
        self.assertEqual(metrics['support_components'], 2)
        self.assertGreater(metrics['component_switches'], 0)
        self.assertTrue(any('disconnected' in text for text in result['warnings']))
        np.testing.assert_allclose(result['deformed'], rest + [1.5, 0, 0], atol=1e-6)

    def test_convergence_needs_the_positions_to_settle(self):
        rest, initial, tri, held, support, support_tri, _ = self.cylinder_case()
        settled = conform_to_surface(rest, initial, tri, held, support, support_tri, iterations=100, **self.parameters)
        metrics = settled['public_metrics']
        self.assertTrue(metrics['converged'])
        self.assertLessEqual(metrics['last_step_max_move'], metrics['position_tolerance'])
        strict = conform_to_surface(rest, initial, tri, held, support, support_tri, iterations=100, position_tolerance=0.,
                                    **self.parameters)
        self.assertFalse(strict['public_metrics']['converged'])
        self.assertEqual(strict['public_metrics']['iterations'], 100)
        self.assertTrue(any('Iteration limit' in text for text in strict['warnings']))
        # Solve convergence and support of the result are separate: the result is still on the support.
        self.assertEqual(strict['public_metrics']['band_outside_after'], 0)

    def test_the_final_projection_reports_moves_between_support_parts(self):
        # One free vertex beyond the edge of an upper part; a weak band leaves it there, the projection drops it level
        # with that part, where a lower part is nearer, and then onto the lower part.
        upper, upper_tri = plane(-2, 0, -2, 2)
        lower, lower_tri = plane(0, 2, -2, 2, z=-.35)
        support = np.r_[upper, lower]; support_tri = np.r_[upper_tri, lower_tri + len(upper)]
        rest, tri = plane(.3, .5, -.1, .1, z=.3, columns=3, rows=3)
        held = np.ones(9, bool); held[4] = False
        weight = np.where(held, 0., 1.)
        result = conform_to_surface(rest, rest, tri, held, support, support_tri, support_weights=weight, band_weight=1e-9,
                                    **self.parameters)
        metrics = result['public_metrics']
        self.assertEqual(metrics['component_changes_during'], 0)
        self.assertGreater(metrics['component_changes_projection'], 0); self.assertEqual(metrics['component_switches'], 1)
        np.testing.assert_allclose(result['deformed'][4], [.4, 0, -.35], atol=1e-6)
        self.assertTrue(any('disconnected' in text for text in result['warnings']))

    def test_refuses_supports_without_one_side(self):
        support, support_tri = plane(-2, 2, -2, 2)
        rest, tri, held = self.sheet()
        mixed = support_tri.copy(); mixed[0] = mixed[0, ::-1]
        with self.assertRaisesRegex(ValueError, 'Inconsistently wound'):
            conform_to_surface(rest, rest, tri, held, support, mixed, **self.parameters)
        fins = np.r_[support, [[0, 0, 1.], [0, 0, -1.]]]; a, b = support_tri[0, :2]      # a third face on one edge
        with self.assertRaisesRegex(ValueError, 'Nonmanifold'):
            conform_to_surface(rest, rest, tri, held, fins, np.r_[support_tri, [[b, a, len(support)], [a, b, len(support) + 1]]],
                               **self.parameters)
        with self.assertRaisesRegex(ValueError, 'lower <= upper'):
            conform_to_surface(rest, rest, tri, held, support, support_tri, lower=.2, upper=.1, **self.parameters)
        with self.assertRaisesRegex(ValueError, 'nonnegative'):
            conform_to_surface(rest, rest, tri, held, support, support_tri, support_weights=-1., **self.parameters)
