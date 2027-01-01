import unittest
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np
import h13_folio as p
from test_h13_auto import raised

io=p.io


def padded(root):
    src,ct=raised(root)
    raw,x=io.planes(src)
    out=np.full((170,170,3),-1.,dtype="<f4")
    out[56:114,56:114]=x
    dest=root/"padded.tifxyz"
    io.publish_local(dest,raw,out)
    return dest,ct


class Review(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)

    def test_no_live(self):
        empty=p.adjust(None,None,[],{},None,None,False)
        self.assertEqual(empty[0],[])
        self.assertEqual(empty[1],{})

    def test_empty_queue(self):
        raw=io.ascii_json(dict(io.ALLOWED,uuid="tiny"))
        i,j=np.indices((8,9),dtype="f4")
        x=np.stack((30+4*i,30+4*j,60.+i*0),axis=-1)
        surf=self.root/"flat.tifxyz"
        io.publish_local(surf,raw,x)
        ct=self.root/"0"
        (ct/"0/0").mkdir(parents=True)
        io.write(ct/"0/0/0",bytes(128**3))
        io.write(ct/".zarray",io.ascii_json(io.ARRAY))
        target=self.root/"empty"
        report=p.scan(surf,ct,target)
        self.assertEqual(report["count"],0)
        self.assertTrue((target/"index.html").exists())
        with self.assertRaises(ValueError):
            p.validate(target,[1])
        with self.assertRaises(ValueError):
            p.scan(surf,ct,target)

    def test_no_revived_proposal(self):
        class Candidate:
            frame=42
        with patch.object(p.wide,"compose",return_value=([Candidate()],{})):
            with self.assertRaisesRegex(ValueError,"new position"):
                p.adjust(None,None,[],{},None,None,False)

    def test_unique_witnesses(self):
        self.assertEqual(p.witnesses([{1},{1},{1},{1}]),1)
        self.assertEqual(p.witnesses([{1},{2,3},{3},{2}]),3)
        self.assertEqual(p.witnesses([{1},{1,2,3,4},{2,3},{2}]),4)

    def test_roundtrip(self):
        surf,ct=padded(self.root)
        original=io.identity(*io.planes(surf))
        root=self.root/"review"
        report=p.scan(surf,ct,root,sections=True)
        self.assertEqual(report["count"],1)
        self.assertEqual(len(report["groups"]),4)
        book=io.parse((root/"manifest.json").read_bytes())
        book["info"]["checks"]["final"]["defect"].append(book["items"][0]["method"]["frame"])
        with self.assertRaisesRegex(ValueError,"withdrawals"):
            p.validate_selection(book["info"],book["items"])
        self.assertGreaterEqual(p.validate(root,[1])[0][0]["sweep"]["origin_votes"],3)
        with self.assertRaises(ValueError):
            p.auto.checked(root,[1])
        with self.assertRaises(ValueError):
            p.tool.unpack((root/"01/proposal.json").read_bytes())
        for picks in ([True],[1,1],[],[2]):
            with self.assertRaises(ValueError):
                p.validate(root,picks)
        changed=self.root/"applied.tifxyz"
        stamp=p.merge(surf,root,changed,[1])
        self.assertNotEqual(stamp,original)
        self.assertEqual(p.merge(changed,root,self.root/"recovered.tifxyz",[1],True),original)
        with self.assertRaises(ValueError):
            p.merge(surf,root,self.root/"wrong.tifxyz",[1],True)
        with self.assertRaises(ValueError):
            p.merge(changed,root,self.root/"other.tifxyz",[1])
        with self.assertRaises(ValueError):
            p.merge(surf,root,root/"inside.tifxyz",[1])
        with (root/"01/slice.html").open("ab") as out:
            out.write(b"!")
        with self.assertRaises(ValueError):
            p.merge(surf,root,self.root/"tampered.tifxyz",[1])
        self.assertFalse((self.root/"tampered.tifxyz").exists())
        self.assertEqual(io.identity(*io.planes(surf)),original)
