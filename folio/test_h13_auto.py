"""A raised circular interface over a coarse plane. No external data."""
import tempfile
from pathlib import Path
import unittest

import numpy as np
import h13_auto as a
from h13_auto import io
from test_h13_tool import fixture


def raised(root):
    y,x=np.indices((58,58),dtype=np.float32)*4+8
    xyz=np.stack((x,y,60+np.zeros_like(x)),axis=2)
    xyz[8,26]=-1
    src=root/"old.tifxyz"
    io.publish_local(src,io.ascii_json(dict(io.ALLOWED,uuid="dome")),xyz)
    level=root/"0"
    for i in range(2):
        (level/"0"/str(i)).mkdir(parents=True)
        for j in range(2):
            z,b,c=np.ogrid[:128,:128,:128]
            r=np.hypot(b+128*i-112,c+128*j-112)
            depth=60.+np.clip((84-r)*.35,0.,11.)
            tile=np.clip(100+14*(z-depth),65,145).astype("u1")
            io.write(level/"0"/str(i)/str(j),tile.tobytes())
    io.write(level/".zarray",io.ascii_json(io.ARRAY))
    return src,level


class Queue(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)

    def test_one(self):
        root=self.root
        src,level=raised(root)
        old,x=io.planes(src)
        q=root/"queue"
        log=a.scan(src,level,q,sections=True)
        self.assertEqual(log["count"],1)
        self.assertEqual(log["seen"],58**2-1)
        patch=a.tool.unpack((q/"01/proposal.json").read_bytes())
        self.assertEqual(patch["sweep"]["focus"],"automatic")
        self.assertGreater(patch["sweep"]["repeated"],300)
        self.assertIn(b"PHerc.",(q/"index.html").read_bytes())
        with self.assertRaises(ValueError):
            a.scan(src,level,q)
        for subset in ([],[1,1],[0],[2],[True]):
            with self.assertRaises(ValueError):
                a.merge(src,q,root/"invalid",subset)
        dest=root/"accepted.tifxyz"
        final=root/"undone.tifxyz"
        a.merge(src,q,dest,[1])
        receipt,z=io.planes(dest)
        self.assertEqual(io.parse(receipt)["review_receipt"]["selection"],[1])
        self.assertEqual(io.parse(receipt)["review_receipt"]["manifest"],io.sha((q/"manifest.json").read_bytes()))
        self.assertIn(b"Auto focus",(q/"01/review.html").read_bytes())
        self.assertIn(b"Three planes",(q/"01/slice.html").read_bytes())
        import h13_section as sec
        missing=io.Level(level,{"0/0/0":io.sha((level/"0/0/0").read_bytes())})
        with self.assertRaisesRegex(ValueError,"different CT selection"):
            sec.data(src,missing,patch)
        self.assertTrue(np.all(z[8,26]==-1))
        self.assertGreater(z[26,26,2],69)
        with self.assertRaises(ValueError):
            a.merge(dest,q,root/"invalid",[1])
        a.merge(dest,q,final,[1],True)
        raw,y=io.planes(final)
        self.assertEqual(raw,old)
        self.assertEqual(y.tobytes(),x.tobytes())
        self.assertEqual(io.planes(src)[1].tobytes(),x.tobytes())
        with (q/"01/review.html").open("ab") as file:
            file.write(b" ")
        with self.assertRaisesRegex(ValueError,"review changed"):
            a.merge(src,q,root/"invalid",[1])
        self.assertFalse((root/"invalid").exists())

    def test_no_edit(self):
        src,level=fixture(self.root)
        q=self.root/"no-action"
        info=a.scan(src,level,q,consensus=True)
        self.assertEqual(info["count"],0)
        self.assertEqual(len(info["groups"]),4)
        self.assertFalse((q/"01").exists())
        with self.assertRaises(ValueError):
            a.merge(src,q,self.root/"rejected",[1])

    def test_invalid(self):
        src,level=fixture(self.root)
        with self.assertRaises(ValueError):
            a.scan(src,level,src/"overwrite")
        with self.assertRaises(ValueError):
            a.scan(src,level,self.root/"bad",{"0/0/0":"0"*64})
        self.assertFalse((self.root/"bad").exists())
        vol=io.Level(level)
        vol((0,0,0))
        with (level/"0/0/0").open("wb") as file:
            file.write(bytes(128**3))
        with self.assertRaisesRegex(ValueError,"changed CT intensity"):
            a.validate_level(vol,None)
