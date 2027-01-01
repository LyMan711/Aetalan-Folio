import unittest
import numpy as np
import h13_relax as r
from test_h13_repair import simple


class Regrid(unittest.TestCase):
    def test_forces(self):
        i,j=np.indices((7,8))
        z=np.stack((j*4.,i*4.,np.sin(i+j)),2)
        valid=i!=4
        active=(j>2)&(j<5)&valid
        edges,triples=r.neighborhood(valid,active)
        pairs=r.springs(z.reshape(-1,3),edges)
        p=z.reshape(-1,3).copy()
        p[9,2]+=6
        p[12,2]+=3
        force=r.forces(p,pairs,triples,.35,1.)
        def energy(q):
            return sum(.5*w*((r.h.fit.length(q[a]-q[b])-l)**2).sum() for a,b,w,l in pairs)+.175*sum(
                  ((q[a]+q[c]-2*q[b])**2).sum() for a,b,c in triples)
        rng=np.random.default_rng(2)
        delta=rng.standard_normal(p.shape)
        check=(energy(p+1.e-5*delta)-energy(p-1.e-5*delta))/2.e-5
        self.assertAlmostEqual(float(-(force*delta).sum()),float(check),places=6)
        self.assertTrue(np.allclose(force.sum(0),0))

    def test_no_change(self):
        p,t=simple()
        f=r.h.frame(p,[0,29,0,29],[14,5])
        result,_=r.alternatives(f,None,None,p)
        for x in result.values():
            np.testing.assert_array_equal(p,x)

    def test_holes_and_coordinates(self):
        p,t=simple()
        p[14,16]=np.nan
        f=r.h.frame(p,[1,28,2,27],[14,5])
        paths=r.h.traces(f,[(0,0,0)],lambda k:t)
        idx=paths.choices["support"]
        initial=r.ex.candidate(f,paths,idx)[0]
        base=f.original[f.inside]
        edit=f.old&(initial!=base).any(2)
        self.assertGreater(int(edit.sum()),0)
        outputs,info=r.alternatives(f,paths,idx,initial)
        self.assertEqual(set(outputs),set(r.METHODS))
        np.testing.assert_array_equal(initial,outputs["original"])
        for key,a in outputs.items():
            np.testing.assert_array_equal(a[~edit],base[~edit])
            full=f.original.copy()
            full[f.inside]=a
            self.assertFalse(r.ex.checks(f.original,f.valid)(full).any())
        self.assertGreater(outputs["elastic"][15,20,2],66)
