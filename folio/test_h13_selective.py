import unittest
import numpy as np
import h13_selective as p


class Local(unittest.TestCase):
    def setUp(self):
        y,x=np.indices((41,41))
        self.xyz=np.dstack((50+4*x,80+4*y,200+0*y)).astype("<f4")
        self.f=p.h.frame(self.xyz,[0,41,0,41],[20,20])
        self.hole=(abs(y-20)<=1)&(abs(x-20)<=1)

    def test_cutoff(self):
        mask=self.hole
        ok=self.f.old
        line=np.where(mask,np.nan,18.)
        piece=np.nan_to_num(line)
        far=np.where(mask,20.,piece)
        trace=np.where(mask,22.,line)
        def gate(valid=ok,sign=1):
            return p.gates(ok,valid,piece,line,sign*far,sign*trace)
        self.assertTrue(np.array_equal(gate()["local"],mask))
        self.assertFalse(gate(sign=-1)["local"].any())
        self.assertFalse(gate(valid=~mask)["local"].any())
        trace[19,19]=20.
        self.assertFalse(gate()["local"].any())
        self.assertEqual(gate()["tiny"].sum(),8)
        piece[0:19,20]=0
        self.assertFalse(gate()["holes"].any())

    def test_taper(self):
        w=p.mixing(self.hole,self.f.old)
        # Two square blurs slightly taper the center of a four-neighbor diamond.
        self.assertTrue(.99<w[20,20]<1.)
        self.assertEqual(w[20,10],0.)
        self.assertGreater(w[20,11],0.)
        q=self.xyz.copy()
        q[:,:,2]+=2
        z,_=p.combine(self.f,self.xyz,q,w)
        np.testing.assert_equal(z,self.xyz)
        q[:,:,2]+=1
        z,_=p.combine(self.f,self.xyz,q,w)
        self.assertEqual(z[20,20,2],np.float32(200.+3*w[20,20]))
        self.assertEqual(z[20,10,2],200.)
        with self.assertRaises(ValueError):
            p.combine(self.f,self.xyz,q,w*2)
        self.assertIs(p.combine(self.f,q,self.xyz,w*0)[0],q)
