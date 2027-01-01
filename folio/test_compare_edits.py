"""Synthetic checks for the optional report and the synthetic-data label."""
import unittest
from types import SimpleNamespace

import numpy as np
import compare_edits as check
import h13_folio as folio


def grid():
    y, x = np.indices((21, 21))
    return np.stack([x*4+100, y*4+100, 100+y*0], axis=-1).astype("<f4")


class Report(unittest.TestCase):
    def test_no_edit(self):
        a = grid()
        z = check.compare(a, a.copy(), a)
        self.assertEqual((z["moved"], z["affected"], z["net"]), (0, 0, 0))

    def test_one_knot_both_ways(self):
        a, b = grid(), grid()
        b[10, 10, 2] += 5
        up = check.compare(a, b, a)
        down = check.compare(b, a, a)
        self.assertEqual((up["affected"], up["moved"]), (169, 1))
        self.assertEqual((up["lost"], up["severe_subset"], down["recovered"]), (1, 1, 1))
        self.assertEqual((up["net"], down["net"]), (-1, 1))

    def test_missing_support(self):
        a, b, ref = grid(), grid(), grid()
        b[10, 10, 2] += 7
        ref[10, 10, :] = -1
        report = check.compare(a, b, ref)
        self.assertLess(report["reliable_in_both"], report["affected"])
        self.assertEqual(report["recovered"] + report["lost"], 0)

    def test_square_mask(self):
        m = np.zeros((29, 35), bool)
        m[0, 0] = m[21, 26] = True
        a = np.zeros_like(m)
        a[:7, :7] = a[15:28, 20:33] = True
        np.testing.assert_array_equal(check.affected(m), a)

    def test_invalid_support_or_shape(self):
        a, b = grid(), grid()
        b[10, 10, :] = -1
        with self.assertRaises(ValueError):
            check.compare(a, b, a)
        with self.assertRaises(ValueError):
            check.compare(a, a, b[1:])

    def test_no_synthetic_badge_by_name(self):
        page = b"<header>Private research copy</header>"
        volume = SimpleNamespace(entries=[0, 1, 2, 3], digests={})
        for k in ("synthetic-dome", "dome", "575e5e8b754ca087fd7adc592945f81a08429b889c4a7aaef360bd56364d8d99"):
            self.assertEqual(folio.fixture_page(k, volume, page), page)


if __name__ == "__main__":
    unittest.main()
