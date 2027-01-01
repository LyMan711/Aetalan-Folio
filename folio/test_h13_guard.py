import unittest
import numpy as np
import h13_guard as g


def example():
    y,x=np.indices((48,50))
    p=np.stack((4*x+10.,4*y+12.,x*0+30.),axis=2)
    z=p.copy()
    z[5:42,8:36,2]+=12
    return p,z,np.ones(p.shape[:2],bool)


class Boundaries(unittest.TestCase):
    def test_release_locally(self):
        a,b,known=example()
        z,info=g.backoff(a,b,known)
        self.assertGreater(info["initial"],0)
        self.assertFalse(any(g.inspect(a,z,known)))
        np.testing.assert_equal(z[24,18],b[24,18])
        global_z,_=g.backoff(a,b,known,global_ratio=True)
        self.assertLess(global_z[24,18,2],z[24,18,2])
        np.testing.assert_equal(z[a==b],a[a==b])

    def test_holes_and_narrow_strips(self):
        a,b,ok=example()
        ok[:,6:44]=False
        ok[12,:]=True
        a[~ok]=b[~ok]=np.nan
        self.assertTrue(any(g.inspect(a,b,ok)))
        z,_=g.backoff(a,b,ok)
        self.assertFalse(any(g.inspect(a,z,ok)))
        self.assertTrue(np.isnan(z[~ok]).all())
        c=a.copy()
        c[ok]+=1e-8
        with self.assertRaises(ValueError):
            g.backoff(c,b,ok)

    def test_cases(self):
        a,z,m=example()
        restored,meta=g.backoff(a,z,m,max_steps=1)
        np.testing.assert_equal(restored,a)
        self.assertTrue(meta["reverted"])
        z=a.copy()
        z[:,25:,0]=2*a[0,24,0]-z[:,25:,0]
        self.assertGreater(sum(g.inspect(a,z,m)[4:]),20)
        restored,meta=g.backoff(a,z,m)
        self.assertFalse(any(g.inspect(a,restored,m)))
        self.assertTrue(g.reached((z!=a).any(2),(12,13)))
        self.assertFalse(g.reached((z!=a).any(2),(12,12)))

    def test_unchanged_defect_not_new(self):
        a,_,ok=example()
        a[12,12,0]+=12.
        clean,info=g.backoff(a,a,ok)
        self.assertEqual(info["iterations"],0)
        self.assertFalse(any(g.inspect(a,clean,ok)))


if __name__=="__main__":
    unittest.main()
