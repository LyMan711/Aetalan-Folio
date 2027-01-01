"""Synthetic checks. No cached experiment data needed."""
import unittest
import numpy as np
import h13_repair as h


def simple():
    y,x=np.indices((29,29),dtype=np.float32)*4+6
    xyz=np.stack((x,y,60+np.zeros_like(x)),axis=2)
    z,_,a=np.ogrid[:128,:128,:128]
    depth=60.+np.clip(.4*(a-31.),0.,11.)
    tile=np.broadcast_to(np.clip(100+14*(z-depth),65,145).astype("u1"),(128,)*3).copy()
    return xyz,tile


class Kernel(unittest.TestCase):
    def test_suggest(self):
        x,t=simple()
        old=x.copy()
        out,info,bits=h.run(x,(0,29,0,29),(14,5),[(0,0,0)],lambda pos:t)
        np.testing.assert_array_equal(x,old)
        self.assertEqual(info["status"],"review")
        self.assertGreater(info["both"],200)
        self.assertGreater(out[14,22,2],70)
        self.assertEqual(info["edited"],int((bits>0).sum()))
        self.assertFalse(any(h.guard.inspect(x.astype(float),out.astype(float),np.ones(x.shape[:2],bool))))

    def test_missing(self):
        x,t=simple()
        out,info,bits=h.run(x,(0,29,0,29),(14,5),[],None)
        np.testing.assert_array_equal(out,x)
        self.assertEqual(info["status"],"abstain")
        self.assertFalse(bits.any())

    def test_no_mark_or_bad_grid(self):
        x,_=simple()
        for mark in ((0,1),(9,29),(np.nan,5)):
            with self.assertRaises(ValueError):
                h.frame(x,(1,29,0,29),mark)
        x[1,2,1]=np.nan
        with self.assertRaises(ValueError):
            h.frame(x,(0,29,0,29),(5,5))

    def test_normal_uses_neighbors_beyond_box(self):
        x,_=simple()
        x[0,:,2]=64
        f=h.frame(x,(1,21,1,21),(1,5))
        self.assertGreater(f.normal[0,4,1],.4)
        self.assertTrue(np.isfinite(f.normal).all())


if __name__=="__main__":
    unittest.main()
