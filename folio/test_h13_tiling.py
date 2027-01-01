import unittest
import numpy as np
import h13_tiling as t


def toy():
    rng=np.random.default_rng(358)
    ct={}
    for x in (0,1):
        for z in (0,1):
            data=rng.integers(35,136,(128,128,128),dtype="u1")
            plane=np.arange(128)+128*z
            data[(plane%14)<6]+=60
            ct[z,0,x]=data
    i,j=np.indices((21,27))
    p=np.stack((83+3.7*j,26+3.3*i,96+2.9*i+np.sin(j/2)),2).astype("<f4")
    p[8:10,7:10]=np.nan
    p[5:7,22]=np.nan
    p[0,19:]=np.nan
    return p,ct


def check(a,box):
    i,j,k,l=box
    f=t.h.frame(a.x,box,[(i+j-1)/2,(k+l-1)/2])
    slab=t.h.dense.layers(f.xyz,f.normal,f.old,a.keys,a.read)
    direct=t.h.roots(slab)
    cached,valid=a.query(box)
    np.testing.assert_array_equal(np.isfinite(slab).all(2),valid)
    np.testing.assert_array_equal(direct,cached)
    return np.isfinite(cached).sum()


class Cache(unittest.TestCase):
    def test_crossings_and_holes(self):
        p,ct=toy()
        a=t.Lattice(p,ct.keys(),ct.__getitem__,block=7)
        p[:]=np.nan
        for box in ([0,21,0,27],[3,20,4,20],[2,6,1,5],[7,13,8,16],[10,21,20,27]):
            self.assertGreater(check(a,box),10)
        self.assertGreater(a.stats["reused"],0)
        self.assertEqual(a.stats["evicted"],0)
        self.assertGreater(a.stats["complete"],a.stats["cached"])

    def test_missing_tiles_and_eviction(self):
        p,ct=toy()
        del ct[1,0,0]
        a=t.Lattice(p,ct.keys(),ct.__getitem__,block=4,cap=72_000)
        for box in ([0,21,0,27],[1,16,10,21],[9,19,1,6],[4,21,15,27]):
            check(a,box)
        self.assertGreater(a.stats["evicted"],0)
        self.assertLessEqual(a.stats["peak"],a.cap)
        self.assertLess(a.stats["sampled"],a.stats["eligible"])

    def test_bounds_and_size(self):
        p,ct=toy()
        a=t.Lattice(p,ct.keys(),ct.__getitem__,block=48,cap=0)
        check(a,[0,21,0,27])
        self.assertFalse(a.pool)
        for bad in [(0,22,1,5),(-1,11,0,4),(0,5,25,27)]:
            with self.assertRaises(ValueError):
                a.query(bad)
        for bad in [[],[(0,-1,0)],[(1,0,0),(257,1,1)]]:
            with self.assertRaises(ValueError):
                t.bounds(bad)
