import unittest
import numpy as np
import h13_export as x
from test_h13_repair import simple


class Output(unittest.TestCase):
    def test_cross_diagonal(self):
        y,c=np.indices((3,3),dtype=float)*3.
        p=np.stack([c,y,y*0+10],axis=2)
        v=np.ones(y.shape,bool)
        q=p.copy()
        q[1,1,:2]=1.2
        self.assertFalse(any(x.g.inspect(p,q,v)))
        self.assertTrue(x.checks(p,v)(q).any())
        self.assertFalse(x.checks(p,v)(p).any())

    def test_skinny_and_inherited_long_edge(self):
        y,c=np.indices((3,3),dtype=float)*4.
        p=np.stack([c,y,y*0+10],axis=2)
        v=np.ones(y.shape,bool)
        thin=np.stack([c+y,.01*y,y*0+10],axis=2)
        self.assertTrue(x.checks(p,v)(thin).any())
        p[:,2,0]=11
        z=p.copy()
        z[:,2,0]+=1
        self.assertTrue(x.checks(p,v)(z).any())
        z[:,2,0]-=2
        self.assertFalse(x.checks(p,v)(z).any())

    def test_explicit_holes_and_iterators(self):
        xyz,t=simple()
        xyz[14,20]=-1
        shape=(0,29,0,29)
        args=(xyz,shape,(14,5))
        keys=[(0,0,0)]
        a,info,flags=x.run(*args,iter(keys),lambda key:t)
        b,check,_=x.run(*args,keys,lambda key:t)
        self.assertEqual(check,info)
        self.assertEqual(info["old"],840)
        self.assertGreater(info["route_and_image"],210)
        np.testing.assert_array_equal(a,b)
        self.assertTrue((a[14,20]==-1).all())
        self.assertEqual(flags[14,20],0)
        xyz[14,20,1]=0
        with self.assertRaises(ValueError):
            x.grid(xyz)

    def test_input_and_proposal_bounds(self):
        xyz,t=simple()
        xyz[...,0]-=6
        xyz[:,1,2]+=1
        out,_,_=x.run(xyz,(0,29,0,29),(5,14),[(0,0,0)],lambda k:t.swapaxes(1,2).copy())
        self.assertTrue((out>=0).all())
        xyz[0,0,0]=7783
        with self.assertRaises(ValueError):
            x.grid(xyz)

    def test_edited_old_point_near_mark(self):
        xyz,_=simple()
        frame=x.core.frame(xyz,(0,29,0,29),(0,0))
        shifted=xyz.astype(float)
        shifted[-5:,:,2]+=3
        out,info=x.protect(frame,shifted)
        self.assertEqual(info["reason"],"out_of_range")
        np.testing.assert_array_equal(xyz,out)


if __name__=="__main__":
    unittest.main()
