import unittest
import numpy as np
import h13_scanwide as w


class Wide(unittest.TestCase):
    def test_recrop(self):
        z=np.empty((85,100))
        rec=dict(phase=1,mark=[10.,46.5])
        self.assertEqual(w.broaden(z,rec)["roi"],[0,67,0,100])
        with self.assertRaises(ValueError):
            w.sweep(z,None,None,None,None,60)

    def test_seam(self):
        i,j=np.indices((180,225))
        x=np.stack((300+4*j,300+4*i,i*0.+300),axis=-1)
        v=np.ones(i.shape,bool)
        def block(n,mark,shift):
            row=w.broaden(x,dict(phase=n,mark=mark))
            a,b,c,d=row["roi"]
            y=x[a:b,c:d].copy()
            y[...,2]+=shift
            return w.delta(x,n,row,y)
        l=block(0,(45,12),4.25)
        r=block(1,(45,126),4.25)
        # 2D chart knot ids have a one-knot blank seam. Each patch is locally legal alone.
        self.assertEqual(len(w.compose(x,v,[l])[0]),1)
        self.assertEqual(len(w.compose(x,v,[r])[0]),1)
        both,report=w.compose(x,v,[l,r])
        self.assertEqual(not both,True)
        self.assertEqual(report["defect"],[0,1])
        other=block(2,(45,125),4.25)
        self.assertEqual(w.compose(x,v,[l,other])[1]["clash"],[0,2])
