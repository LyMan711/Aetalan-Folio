import unittest
import numpy as np
import h13_neck as d


class Neck(unittest.TestCase):
    def test_narrow(self):
        a=np.zeros((61,81))
        a[5:34,5:34]=7
        a[14,34:55]=4
        a[4:23,55:79]=6
        f,n=d.supports(a,np.ones_like(a,bool))
        self.assertAlmostEqual(f["trim"][15,62],0.)
        self.assertAlmostEqual(f["all"][15,62],1.)
        self.assertAlmostEqual(f["trim"][18,18],1.)
        self.assertAlmostEqual(f["average"][6,6],36./81)
        self.assertGreater(n["size"],n["core"])
        self.assertFalse(d.remove_rim(np.ones((4,4),bool),2).any())
        self.assertFalse(d.largest(np.zeros_like(a,bool)).any())

    def test_interpolation(self):
        i,j=np.indices((31,39))
        grid=np.dstack((100+4*j,100+4*i,200+j-i)).astype("<f4")
        ok=np.ones_like(i,bool)
        active=(i>=5)&(i<26)&(j>=5)&(j<33)
        trial=grid.copy()
        trial[active]+=9
        out,it=d.harmonic(trial,ok,active)
        np.testing.assert_allclose(out,grid,atol=.00001,rtol=0.)
        self.assertGreater(it,1)
        with self.assertRaises(ValueError):
            d.harmonic(grid,ok,ok)
        ok[:3]=False
        trial[~ok]=np.nan
        trial[active]-=2
        out,it=d.harmonic(trial,ok,active)
        np.testing.assert_allclose(out[ok],grid[ok],atol=.00001,rtol=0.)

    def test_no_expansion(self):
        i,j=np.indices((41,41))
        grid=np.dstack((100+4*j,100+4*i,200+j*0)).astype("<f4")
        f=d.h.frame(grid,[0,41,0,41],[20,20])
        q=grid.copy()
        b=(abs(i-20)<9)&(abs(j-20)<9)
        q[b,2]+=4
        z,info=d.predict(f,b.astype(float)*4,{k:q for k in d.CONTROL})
        self.assertEqual(set(z),set(d.METHODS))
        for name in d.METHODS:
            np.testing.assert_equal(z[name][~b],grid[~b])
        for name in d.SHAPE:
            np.testing.assert_equal(z[name],grid)
