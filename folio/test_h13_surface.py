"""Synthetic tests for local point-to-triangle distances. No data files needed."""

import unittest
from unittest.mock import patch

import numpy as np

import h13_surface as surface


def _grid(h=9, w=9):
    y, x = np.indices((h, w), dtype=float)
    return np.stack((x, y, np.zeros_like(x)), axis=-1), np.ones((h, w), dtype=bool)


def _exhaustive(point, ref, valid, row, col, radius, flip):
    """Scalar check on random nondegenerate grids, using a 2x2 Gram system."""
    h, w = valid.shape
    answers = []
    for i in range(max(0, row - radius), min(h - 1, row + radius)):
        for j in range(max(0, col - radius), min(w - 1, col + radius)):
            if not valid[i:i + 2, j:j + 2].all():
                continue
            a, b, c, d = ref[i:i + 2, j:j + 2].reshape(4, 3)
            faces = ((a, b, c), (b, c, d)) if flip else ((a, b, d), (a, c, d))
            for p, q, r in faces:
                u, v, t = q - p, r - p, point - p
                det = (u @ u) * (v @ v) - (u @ v) ** 2
                s = ((t @ u) * (v @ v) - (t @ v) * (u @ v)) / det
                z = ((t @ v) * (u @ u) - (t @ u) * (u @ v)) / det
                if s >= 0 and z >= 0 and s + z <= 1:
                    delta = t - s * u - z * v
                    answers.append(delta @ delta)
                for x, y in ((p, q), (q, r), (r, p)):
                    edge = y - x
                    k = min(1, max(0, (point - x) @ edge / (edge @ edge)))
                    delta = point - x - k * edge
                    answers.append(delta @ delta)
    return np.sqrt(min(answers, default=np.nan))


class SurfaceTests(unittest.TestCase):
    def test_normal_translation_both_directions_and_reparameterization(self):
        ref, valid = _grid(17, 19)
        x, y = ref[..., 0].copy(), ref[..., 1].copy()
        ref[..., 0], ref[..., 1], ref[..., 2] = 4 * x, 5 * y, 3 * x
        shift = 1.75 * np.array([-0.6, 0, 0.8])
        slide = (np.sin(x)[..., None] * [4, 0, 3] + np.cos(y)[..., None] * [0, 5, 0])
        select = np.zeros_like(valid)
        select[3:-3, 3:-3] = True
        for a, b, expected in ((ref + shift, ref, 1.75), (ref, ref + shift, 1.75),
                               (ref + slide, ref, 0), (ref + slide + shift, ref, 1.75)):
            for flip in (False, True):
                dist, clipped = surface.distance(a, b, valid, select, radius=3, flip=flip)
                np.testing.assert_allclose(dist[select], expected, atol=1e-12)
                self.assertTrue(np.isnan(dist[~select]).all())
                self.assertFalse(clipped.any())

    def test_fold_and_internal_crease(self):
        ref, valid = _grid()
        x = ref[..., 0] - 4
        ref[..., 0], ref[..., 2] = np.minimum(x, 0), np.maximum(x, 0)
        query = ref.copy()
        query[3:6, 4] = [(2, 3.25, -3), (1, 4, 1.75), (-0.5, 5, 0.25)]
        for flip in (False, True):
            dist, clipped = surface.distance(query, ref, valid, valid, flip=flip)
            np.testing.assert_allclose(dist[3:6, 4], [np.sqrt(13), 1, 0.25])
            self.assertFalse(clipped[1:-1, 1:-1].any())

    def test_diagonal_changes_nonplanar_cell(self):
        ref, valid = _grid(2, 2)
        ref[0, 1, 2] = ref[1, 0, 2] = 1
        query = np.full_like(ref, [0.5, 0.5, 0.0])
        for flip, expected in ((False, 0), (True, 1 / np.sqrt(3))):
            dist, clipped = surface.distance(query, ref, valid, valid, flip=flip)
            np.testing.assert_allclose(dist, expected)
            self.assertFalse(clipped.any())

    def test_search_edge_mesh_edge_and_hole(self):
        ref, valid = _grid()
        query = ref.copy()
        query[2:5, 4, 0] += [1.75, 2, 2.5]
        for flip in (False, True):
            dist, clipped = surface.distance(query, ref, valid, valid, radius=2, flip=flip)
            np.testing.assert_allclose(dist[2:5, 4], [0, 0, 0.5])
            np.testing.assert_array_equal(clipped[2:5, 4], [False, True, True])
            self.assertTrue(clipped[[0, -1], :].all() and clipped[:, [0, -1]].all())
        mask = valid.copy()
        mask[4, 4] = False
        dist, clipped = surface.distance(ref, ref, mask, valid)
        self.assertEqual(dist[4, 4], 1)
        self.assertTrue(clipped[3:6, 3:6].all())
        self.assertFalse(clipped[2, 2])

    def test_full_cells_only_and_nonfinite_queries(self):
        ref, valid = _grid(2, 2)
        select = valid.copy()
        select[1, 1] = False
        query = ref.copy()
        query[0, 1] = np.nan
        dist, clipped = surface.distance(query, ref, valid, select)
        self.assertTrue(np.isnan(dist[0, 1]) and clipped[0, 1])
        self.assertTrue(np.isnan(dist[1, 1]) and not clipped[1, 1])
        for invalid in ("mask", "xyz"):
            r, ok = ref.copy(), valid.copy()
            if invalid == "mask":
                ok[1, 0] = False
            else:
                r[1, 0] = np.inf
            dist, clipped = surface.distance(ref, r, ok, select)
            self.assertTrue(np.isnan(dist).all())
            np.testing.assert_array_equal(clipped, select)

    def test_degenerate_faces_cannot_hide_a_valid_face(self):
        ref, valid = _grid(2, 5)
        ref[:, :2] = 0
        valid[:, 2] = False
        query = np.zeros_like(ref)
        dist, clipped = surface.distance(query, ref, valid, valid)
        np.testing.assert_allclose(dist[valid], 3)
        np.testing.assert_array_equal(clipped, valid)
        ref[..., 1:] = 0  # All remaining triangles collapse onto the x axis.
        dist, clipped = surface.distance(query, ref, valid, valid)
        self.assertTrue(np.isnan(dist).all())
        np.testing.assert_array_equal(clipped, valid)

    def test_random_grid_against_exhaustive_search_and_small_batches(self):
        rng = np.random.default_rng(1306)
        ref = rng.normal(size=(6, 7, 3)).astype(np.float32)
        query = rng.normal(size=ref.shape)
        valid = rng.random(ref.shape[:2]) > 0.15
        select = rng.random(valid.shape) < 0.4
        for flip in (False, True):
            expected = np.full(valid.shape, np.nan)
            for i, j in zip(*np.nonzero(select)):
                expected[i, j] = _exhaustive(query[i, j], ref.astype(float), valid, i, j, 2, flip)
            result = surface.distance(query, ref, valid, select, radius=2, flip=flip)
            np.testing.assert_allclose(result[0], expected, atol=1e-12, rtol=1e-12)
            with patch.object(surface, "_BATCH_CELLS", 7):
                small = surface.distance(query, ref, valid, select, radius=2, flip=flip)
            np.testing.assert_allclose(small[0], result[0], atol=1e-12)
            np.testing.assert_array_equal(small[1], result[1])

    def test_empty_selection_thin_grid_and_invalid_inputs(self):
        ref, valid = _grid(1, 4)
        for select in (valid, ~valid):
            dist, clipped = surface.distance(ref, ref, valid, select)
            self.assertTrue(np.isnan(dist).all())
            np.testing.assert_array_equal(clipped, select)
        with self.assertRaises(ValueError):
            surface.distance(ref, ref, valid, valid, radius=0)
        with self.assertRaises(ValueError):
            surface.distance(ref, ref[:, :3], valid, valid)
        with self.assertRaises(TypeError):
            surface.distance(ref, ref, valid.astype(int), valid)


if __name__ == "__main__":
    unittest.main()
