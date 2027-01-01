import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
import h13_range as w


class Range(unittest.TestCase):
    def test_switch_of_neighbors(self):
        f=SimpleNamespace(xyz=None,normal=None,old=None)
        for reverse in (False,True):
            p=np.full((9,9,65),112.,np.float32)
            p[:,:4]=48
            p[:,:4,57:]=np.nan
            if reverse:
                p=200-p[:,:,::-1]
            with patch.object(w.h.dense,"layers",side_effect=[p.copy(),p[:,:,8:57].copy()]):
                roots,mask,info=w.profiles(f,[],None)
            self.assertGreater(info["mixed_changed"],0)
            for k,z in roots.items():
                if k!="mixed":
                    self.assertFalse(np.isfinite(z).any(),k)
            self.assertAlmostEqual(abs(roots["mixed"][4,4,0]),24.4,places=4)

    def test_near_mask(self):
        a=np.full((2,3,6),np.nan,"<f4")
        a[0,1,0]=19.5
        mask=np.ones((2,3),bool)
        left=mask.copy()
        left[1,0]=False
        z=np.zeros((2,3,65),np.float32)
        z[:,:,5:9]=200
        z[:,:,55:61]=200
        out,count=w.add(a,z,(left,mask))
        self.assertEqual(out[0,0,0],22.5)
        self.assertEqual(out[0,0,1],-27.5)
        self.assertTrue(np.isnan(out[0,0,2]))
        self.assertEqual(out[0,1,1],-27.5)
        self.assertEqual(out[0,1,0],19.5)
        self.assertTrue(np.isnan(out[1,0,1]))
        self.assertEqual(count,dict(added=10,dropped=0))
        self.assertEqual(w.add(a,z,(left,mask),24.)[1]["added"],5)

    def test_agreement(self):
        z=np.random.default_rng(129).uniform(65,145,(11,40,65)).astype("<f4")
        m=np.ones(z.shape[:2],bool)
        raw=w.h.pick.c.entries(z[:,:,8:57],100)
        out,_=w.add(raw,z,(m,m))
        for i,j in np.ndindex(z.shape[:2]):
            v=z[i,j]
            kk=np.flatnonzero((v[:-1]<100)&(v[1:]>=100))
            depths=[]
            for k in kk:
                d=k+(100-v[k])/(v[k+1]-v[k])-32.
                if 20<abs(d)<=28 and min(v[k-2:k+1])<=96 and max(v[k+1:k+4])>=104:
                    depths.append(d)
            old=[a for a in raw[i,j] if np.isfinite(a)]
            for d in sorted(depths,key=lambda v:(abs(v),v)):
                if len(old)<6 and all(abs(float(u)-d)>=4 for u in old):
                    old.append(np.float32(d))
            np.testing.assert_array_equal(out[i,j][np.isfinite(out[i,j])],old)

    def test_full(self):
        p=np.arange(-10,11,4).reshape(1,1,6).astype("<f4")
        z=np.zeros((1,1,65),np.float32)
        z[:,:,58:]=200
        m=np.ones((1,1),bool)
        result,rec=w.add(p,z,(m,m))
        self.assertEqual(rec["dropped"],1)
        np.testing.assert_array_equal(p,result)
