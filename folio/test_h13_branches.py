import unittest
import numpy as np
import h13_branches as a


class Many(unittest.TestCase):
    def test_steps(self):
        ok=np.ones((17,27),bool)
        ok[:13,9]=False
        seed=np.zeros_like(ok)
        seed[9,8]=True
        q=a.step_distance(seed,ok,10)
        self.assertEqual(q[9,9],11)
        self.assertEqual(q[9,10],10)
        self.assertEqual(q[10,10],9)
        with self.assertRaises(ValueError):
            a.step_distance(~ok,ok,1)

    def test_connected_forks(self):
        p=np.zeros((84,73))
        p[3:24,4:34]=10
        p[4:25,39:66]=12
        p[58:68,28:38]=14
        p[19,28:46]=5
        p[22:64,29]=6
        valid=np.ones_like(p,bool)
        w,r=a.pruning(p,valid)
        self.assertTrue(r["reject"] and r["keep"])
        self.assertEqual(w[13,15],1.)
        self.assertEqual(w[17,51],1.)
        self.assertEqual(w[61,32],0.)
        q,_=a.pruning(p,valid,p.size+1)
        self.assertEqual(q[17,51],0.)
        p[:]=0
        w,r=a.pruning(p,valid)
        self.assertTrue((w==1.).all())

    def test_tie(self):
        p=np.zeros((36,35))
        p[10:15,11:16]=4
        p[10:15,17:22]=4
        ok=np.ones_like(p,bool)
        w,r=a.pruning(p,ok)
        self.assertEqual(r["keep"],1)
        self.assertEqual(r["reject"],1)
        self.assertGreater(w[12,16],.5)
        self.assertLess(w[12,17],.5)
