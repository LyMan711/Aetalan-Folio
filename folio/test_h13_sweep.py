import unittest
import numpy as np
import h13_sweep as z
from test_h13_repair import simple


class Sweep(unittest.TestCase):
    def test_same_paths(self):
        def check(rec,slab,v,mark,p):
            old=z.h.candidates(slab,v,mark)
            np.testing.assert_array_equal(p.lines,old.lines[:10])
            np.testing.assert_array_equal(p.moves,old.moves[:10])
            self.assertEqual(p.pins,old.pins)
            self.assertEqual(p.counts,old.counts)
        x,t=simple()
        # The pass marks the middle of the window. Put that point on level ground.
        t=np.pad(t[:,:,:-36],((0,0),(0,0),(36,0)),mode="edge")
        keys=[(0,0,0)]
        source=lambda key:t
        valid=np.isfinite(x).all(2)
        seen=z.visible(x,valid,keys,source)
        self.assertTrue(seen.all())
        rows,items=z.one_pass(x,valid,seen,keys,source,methods=z.METHODS,audit=check)
        self.assertEqual(len(rows),4)
        # When the entire chart is this small, the four crops coincide.
        self.assertGreater(len(items["support"]),0)
        # Two methods can pick the same start, but their other windows differ.
        # Each needs its own mutable repeat counters.
        records=[p for group in items.values() for p in group]
        self.assertEqual(len(set(map(id,records))),len(records))
        self.assertEqual(z.select(items["support"],valid.shape),[])
        for k in (1,2,3):
            a=np.random.default_rng(k).integers(55,155,(69,57,49)).astype("<f4")
            v=np.ones((18,15),bool)
            check({},a,v,[9,7],z.travels(a,v,[9,7]))

    def test_split(self):
        for k in (0,20,40,60):
            for n in (4,39,40,80,81,82,385):
                self.assertEqual([p for i,j in z.splits(n,k) for p in range(i,j)],list(range(n)))
        self.assertFalse(z.distinct([0,8,1,9],[8,9,9,10]))
        self.assertTrue(z.distinct([0,8,1,9],[9,10,9,10]))

    def test_repetition(self):
        a=np.arange(120)
        x=np.zeros((15,20,3))
        def make(frame,offset):
            return z.patch(frame,dict(phase=frame,roi=[0,8,0,10+frame]),True,
                         a,np.array([[offset,0,0]]*120,dtype="<f4"),x)
        points=[make(i,u) for i,u in enumerate((6.,7.,8.,11.))]
        z.count(points)
        self.assertEqual([p.repeated for p in points],[120,120,120,0])
        self.assertEqual([p.frame for p in z.select(points,(15,20))],[0])
        groups=[[p] for p in points]
        self.assertEqual([p.frame for group,p in z.combine(groups)],[0])
        self.assertEqual(z.combine(groups,4),[])
        self.assertEqual(z.combine([groups[0],groups[1]+groups[2],groups[3]],3),[])
