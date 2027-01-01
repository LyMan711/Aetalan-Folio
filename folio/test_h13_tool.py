"""Portable offline proof. Exercises a marked patch and fail-closed file handling."""
import contextlib
import io as streams
from pathlib import Path
import tempfile
import unittest
import numpy as np
import h13_tool as tool
from test_h13_repair import simple

io=tool.io


def fixture(root):
    x,t=simple()
    x[14,20]=-1
    src=root/"input.tifxyz"
    meta=io.ascii_json(dict(io.ALLOWED,uuid="toy",name="toy",audit={"stale":True}))
    io.publish_local(src,meta,x)
    level=root/"0"
    (level/"0/0").mkdir(parents=True)
    io.write(level/".zarray",io.ascii_json(io.ARRAY))
    io.write(level/"0/0/0",t.tobytes())
    return src,level


class Reversible(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d=Path(tmp.name)
        self.src,self.ct=fixture(self.d)
        self.box=[0,29,0,29]
        self.mark=[14,5]

    def make(self):
        return tool.propose(self.src,self.ct,self.box,self.mark)

    def test_cycle(self):
        d=self.d
        p=d/"review.json"
        a,b=d/"after.tifxyz",d/"restored.tifxyz"
        def run(args):
            with contextlib.redirect_stdout(streams.StringIO()):
                tool.cli(list(map(str,args)))
        run(["propose",self.src,self.ct,p,"--box",*self.box,"--mark",*self.mark])
        doc=tool.unpack(p.read_bytes())
        self.assertGreater(doc["report"]["route_and_image"],200)
        run(["apply",self.src,p,a])
        run(["undo",a,p,b])
        old,x=io.planes(self.src)
        meta,y=io.planes(a)
        restored,z=io.planes(b)
        self.assertNotIn("audit",io.parse(meta))
        self.assertEqual(old,restored)
        self.assertEqual(x.tobytes(),z.tobytes())
        self.assertTrue((y[14,20]==-1).all())
        self.assertFalse(np.array_equal(y,x))
        with self.assertRaises(ValueError):
            run(["apply",self.src,p,a])
        with self.assertRaises(ValueError):
            run(["apply",self.src,p,self.src/"child"])
        with self.assertRaises(ValueError):
            run(["apply",a,p,d/"unexpected"])

    def test_reject_damage_and_stale_source(self):
        patch=self.make()
        good=tool.pack(patch)
        with self.assertRaises(ValueError):
            tool.unpack(good.replace(b'"review"',b'"replace"',1))
        patch["new"][0][0]=-1.
        with self.assertRaises(ValueError):
            tool.verify(self.src,patch)
        with (self.src/"meta.json").open("ab") as file:
            file.write(b" ")
        with self.assertRaises(ValueError):
            tool.verify(self.src,tool.unpack(good))

    def test_ct_and_grammar(self):
        with self.assertRaises(ValueError):
            io.parse(b'{"one":1,"one":2}')
        for bad in ({"0/0/0":"0"*64},{"0/1/../0":"0"*64}):
            with self.assertRaises(ValueError):
                tool.propose(self.src,self.ct,self.box,self.mark,selection=bad)
        with (self.ct/"0/0/0").open("ab") as file:
            file.write(b"x")
        with self.assertRaises(ValueError):
            self.make()
        with (self.ct/".zarray").open("wb") as file:
            file.write(io.ascii_json(dict(io.ARRAY,order="F")))
        with self.assertRaises(ValueError):
            io.Level(self.ct)

    def test_flat_scan_no_change(self):
        (self.ct/"0/0/0").write_bytes(bytes(128**3))
        p=self.make()
        self.assertEqual(len(p["ids"]),0)
        with self.assertRaises(ValueError):
            tool.verify(self.src,p)

    def test_padded_chunk_cannot_fake_an_edge(self):
        vol=io.Level(self.ct,{"0/0/60":"0"*64})
        with self.assertRaisesRegex(ValueError,"padded outer"):
            vol((0,0,60))

    def test_missing_measurements_are_visible(self):
        _,x=io.planes(self.src)
        x[x[:,:,0]>=0,0]+=16
        raw=io.ascii_json(dict(io.ALLOWED,uuid="offset"))
        src=self.d/"partial"
        io.publish_local(src,raw,x)
        p=tool.propose(src,self.ct,self.box,self.mark)
        self.assertGreater(len(p["incomplete_input"]),0)
        tool.verify(src,p)
        p["incomplete_input"]=[]
        with self.assertRaises(ValueError):
            tool.verify(src,p)

    def test_wrong_order_and_marks(self):
        for mark in ((-1,13),(14,29)):
            with self.assertRaises(ValueError):
                tool.propose(self.src,self.ct,self.box,mark)
        bad=io.ascii_json(dict(io.ALLOWED,uuid="toy",scale=[.5,.5]))
        with self.assertRaises(ValueError):
            io.metadata(bad)


if __name__=="__main__":
    unittest.main()
