from unittest import TestCase

import numpy as np

from snapshot_recorder.periodic_image import analyze_pair, resolve_images
from test_snapshot import network, pair


class PeriodicTests(TestCase):
    def test_crossing_and_nonperiodic_axis(self):
        continuous, shifts, status = resolve_images(
            [[9.5, 0, 1]], [[0.5, 19, 1]], np.diag([10., 20., 30.]), [1, 0, 1], 0.2
        )
        np.testing.assert_allclose(continuous, [[10.5, 19, 1]])
        np.testing.assert_array_equal(shifts, [[1, 0, 0]])
        self.assertEqual(status[0], "resolved")

    def test_half_period_multiimage_and_missing_bound(self):
        h = np.diag([10., 20., 30.])
        for coordinate, bound, expected in (
            (5., 0.6, "ambiguous_half_period"),
            (1., 2.1, "ambiguous_multiple_images"),
            (1., None, "ambiguous_no_bound"),
            (3., 0.2, "ambiguous_bound_conflict"),
        ):
            with self.subTest(coordinate=coordinate, bound=bound):
                p, _, status = resolve_images([[0, 0, 0]], [[coordinate, 0, 0]], h, [1, 0, 0], bound)
                self.assertTrue(np.isnan(p).all())
                self.assertEqual(status[0], expected)

    def test_inconsistent_four_corners(self):
        a, b = network(), network()
        a["nodes"]["positions"][:, 0] = [1, 5, 3]
        b["nodes"]["positions"][:, 0] = [8, 8, 3]
        result = analyze_pair(*pair(a, b), motion_bound=0.4, segment_bound=0.45)
        self.assertEqual(result["segment_status"][0], "ambiguous_inconsistent_quad")
        self.assertTrue(np.isnan(result["segment_corner_positions"][0]).all())

    def test_resolved_corner_order_for_crossing(self):
        a, b = network(), network()
        a["nodes"]["positions"][:, 0] = [9.5, 9., 9.25]
        b["nodes"]["positions"][:, 0] = [0.5, 0., 0.25]
        result = analyze_pair(*pair(a, b), motion_bound=0.2, segment_bound=0.2)
        self.assertEqual(result["segment_status"][0], "resolved")
        np.testing.assert_allclose(result["segment_corner_positions"][0, :, 0], [9., 9.5, 10., 10.5])

    def test_triclinic_uses_cell_column_lattice(self):
        h = np.array([[10., 5., 0.], [0., 10., 0.], [0., 0., 10.]])
        a = np.array([[0.2, 0.95, 0.]]) @ h.T
        b = np.array([[0.2, 0.05, 0.]]) @ h.T
        p, shift, status = resolve_images(a, b, h, [1, 1, 1], 0.2)
        np.testing.assert_array_equal(shift, [[0, 1, 0]])
        np.testing.assert_allclose(p, b + h[:, 1])
        self.assertEqual(status[0], "resolved")
