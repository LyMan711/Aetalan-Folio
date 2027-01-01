import unittest
import numpy as np
import h13_cavity as v


class Cavity(unittest.TestCase):
    def test_edges(self):
        a=np.zeros((30,43))
        a[2:20,5:28]=6
        a[4:8,10:14]=0
        ok=np.ones_like(a,bool)
        self.assertEqual(v.cavities(a,ok).sum(),16)
        a[3,9]=a[2,8]=0
        self.assertFalse(v.cavities(a,ok).any())
        a[2,8]=6
        ok[4,10]=False
        self.assertFalse(v.cavities(a,ok).any())
        ok[:]=True
        a[4:18,7:27]=0
        self.assertFalse(v.cavities(a,ok).any())
        with self.assertRaises(ValueError):
            v.infer(a,a==0)

    def test_dirichlet(self):
        r,k=np.indices((23,25))
        original=-.3*k+.1*r-9
        missing=np.zeros((23,25),bool)
        missing[8:15,2:19]=True
        missing[11,14]=False
        xyz=original.copy()
        xyz[missing]=0
        np.testing.assert_allclose(v.infer(xyz,missing),original,rtol=0,atol=2e-13)
        self.assertTrue((v.infer(xyz,missing,median=True)[missing]<0).all())

    def test_abstain(self):
        i,j=np.indices((31,31))
        base=np.dstack([i*4+250,j*4+5,500+i*0]).astype("<f4")
        f=v.h.frame(base,(0,31,0,31),(15,15))
        mask=(abs(i-15)<=10)&(abs(j-15)<=10)
        delta=np.where(mask,5.,0.).astype("<f4")
        delta[12:18,12:18]=0.
        line=delta.copy()
        line[12:18,12:18]=np.nan
        cases=v.h.Lines([],line[None],delta[None],{}, {})
        proposals,rec=v.complete(f,cases,0,np.ones_like(mask))
        self.assertEqual(rec["missing"],36)
        self.assertEqual(proposals["harmonic"][15,15,2],495)
        self.assertEqual(proposals["original"][15,15,2],500)
        for index in (True,False):
            line[12:18,12:18]=0. if index else np.nan
            available=np.ones_like(mask)
            available[12,12]=index
            p,meta=v.complete(f,cases,0,available)
            self.assertEqual(meta["missing"],0)
            self.assertTrue(np.array_equal(p["harmonic"],p["original"]))
