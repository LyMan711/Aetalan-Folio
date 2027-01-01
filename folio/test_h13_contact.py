import unittest
import numpy as np
import h13_contact as c


class Contact(unittest.TestCase):
    def test_contact(self):
        x=np.array([[7.,8.,7.5],[2.,4.,7.5],[0.,7.,7.5],[6.,5.,9.2],[7.,6.,7.5]])
        n=np.array([[0.,0.,1.]]*5)
        n[-1]*=-1
        tile=np.full((16,16,16),90,np.uint8)
        tile[8:]=110
        ok,d=c.check(x,n,[(0,0,0)],lambda k:tile,16)
        np.testing.assert_array_equal(ok,[True,True,False,True,True])
        np.testing.assert_allclose(d,[0.,0.,np.nan,np.nan,np.nan])
        with self.assertRaises(ValueError):
            c.check(x,n*2,[],None,16)

    def test_contrast(self):
        a=np.array([[95.,95.,95.,97.,99.,101.,104.,102.,102.]]*4)
        a[1,6]=103.
        a[2,0]=np.nan
        a[3,:5]=98
        ok,d=c.crossing(a)
        np.testing.assert_array_equal(ok,[1,1,0,1])
        np.testing.assert_allclose(d,[.5,np.nan,np.nan,np.nan])
        ok,d=c.check(np.empty((0,3)),np.empty((0,3)),[],None)
        self.assertEqual(len(d),0)
