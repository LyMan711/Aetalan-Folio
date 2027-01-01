import unittest
import numpy as np
import h13_quick as q
from test_h13_tiling import toy


class Quick(unittest.TestCase):
    def test_tracks(self):
        p,ct=toy()
        keys=list(ct)
        cache=q.tiles.Lattice(p,keys,ct.__getitem__,block=8)
        for box,mark in (([0,21,0,27],[7.5,9]),([2,19,8,18],[9,12.5])):
            f=q.h.frame(p,box,mark)
            ref=q.a.travels(q.h.dense.layers(f.xyz,f.normal,f.old,keys,ct.__getitem__),f.old,f.mark)
            new,stats=q.follow(cache.query(box)[0],f)
            j=stats["index"]
            self.assertEqual(j,ref.choices["support"])
            for k in ("hits","votes"):
                self.assertEqual(stats[k],ref.counts[k])
            np.testing.assert_array_equal(new.moves[j],ref.moves[j])
            np.testing.assert_array_equal(new.lines,ref.lines[:9])

    def test_complete_survey(self):
        p,ct=toy()
        cache=q.tiles.Lattice(p,ct,ct.__getitem__)
        v=cache.v
        mask=q.a.visible(p,v,ct,ct.__getitem__)
        expected,w=q.w.sweep(p,v,mask,ct,ct.__getitem__)
        observed,b=q.search(cache,mask)
        self.assertEqual(w,b)
        self.assertGreater(sum(g["examined"] for g in b["groups"]),1)
        self.assertEqual(len(expected),len(observed))
        for old,new in zip(expected,observed):
            self.assertEqual(old.frame,new.frame)
            np.testing.assert_array_equal(old.ids,new.ids)
            np.testing.assert_array_equal(old.pos,new.pos)
        with self.assertRaises(ValueError):
            q.search(cache,mask,offset=21)
