"""Offline field workflow tests with a synthetic scan and no later surface."""
from pathlib import Path
import contextlib
import io
import json
import tempfile
import unittest

import numpy as np
import h13_desk as d
from test_h13_tool import fixture


def read_page(p):
    return json.loads(p.read_text("utf8").split('id="data">')[1].split("</script>")[0])


class Workflow(unittest.TestCase):
    def test_sites(self):
        self.assertEqual(d.box_at((320,360),[140,160.5]),[84,197,105,218])
        self.assertEqual(d.box_at((113,113),[0,0]),[0,57,0,57])
        with self.assertRaises(ValueError):
            d.box_at((100,100),[-1,22])
        mask=np.zeros((7,10),bool)
        mask[1:4,2:5]=True
        mask[5,8]=True
        self.assertEqual(d.landmark(mask),[2,3])
        self.assertEqual(d.landmark(mask,[5,7]),[5,8])
        self.assertIsNone(d.landmark(~np.ones_like(mask)))

    def test_flags(self):
        a=np.array([[0,1,255,203,123,75,3]],np.uint8)
        self.assertEqual([int(np.nonzero(row)[1][0]) for row in d.severity(a).values()],list(range(1,7)))

    def test_workflow(self):
        with tempfile.TemporaryDirectory() as name, contextlib.redirect_stdout(io.StringIO()):
            path=Path(name)
            src,ct=fixture(path)
            pick=path/"pick.html"
            dest=path/"candidate"
            def go(*args):
                d.main(list(map(str,args)))
            go("pick",src,ct,pick)
            self.assertEqual(read_page(pick)["seen"],840)
            go("propose",src,ct,dest,"--mark",14,5,"--focus",5,5)
            page=read_page(dest/"review.html")
            patch=d.tool.unpack((dest/"proposal.json").read_bytes())
            self.assertEqual(sum(page["groups"].values()),len(patch["ids"]))
            self.assertEqual(page["visits"]["custom"]["knot"],[5,5])
            self.assertEqual(len(page["visits"]["prompt"]["frames"]),7)
            self.assertNotIn("source_meta",page)
            self.assertNotIn(str(path),json.dumps(page))
            self.assertEqual(page["fingerprint"],d.io.sha(d.tool.pack(patch))[:16])
            with self.assertRaises(ValueError):
                go("propose",src,ct,dest,"--mark",14,5)
            newer,older=path/"trial",path/"restored"
            go("apply",src,dest/"proposal.json",newer)
            go("undo",newer,dest/"proposal.json",older)
            self.assertEqual(d.io.identity(*d.io.planes(src)),d.io.identity(*d.io.planes(older)))
            with self.assertRaises(ValueError):
                d.checkpoint(src,d.io.Level(ct),patch,extra=[14,20])


if __name__=="__main__":
    unittest.main()
