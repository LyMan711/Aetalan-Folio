import base64
from io import BytesIO
import json
import unittest
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np
from PIL import Image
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
        self.assertEqual(report["screening"]["status"],"not_examined")
        self.assertFalse(report["screening"]["manual_profiles"])
        self.assertIn(b'"manual":null',(target/"index.html").read_bytes())
        self.assertTrue((target/"index.html").exists())
        with self.assertRaises(ValueError):
            p.validate(target,[1])
        with self.assertRaises(ValueError):
            p.scan(surf,ct,target)

    def flat(self,shape,start=30,depth=60):
        i,j=np.indices(shape,dtype="f4")
        xyz=np.stack((start+4*j,start+4*i,depth+i*0),axis=-1)
        surf=self.root/"chart.tifxyz"
        io.publish_local(surf,io.ascii_json(dict(io.ALLOWED,uuid="flat")),xyz)
        ct=self.root/"level"
        (ct/"0/0").mkdir(parents=True)
        io.write(ct/"0/0/0",bytes(128**3))
        io.write(ct/".zarray",io.ascii_json(io.ARRAY))
        return surf,ct

    def test_too_small_is_not_a_clear_scan(self):
        surf,ct=self.flat((13,13))
        for scan,tag in ((p.scan,"folio"),(p.auto.scan,"auto")):
            root=self.root/tag
            info=scan(surf,ct,root,sections=True)
            self.assertEqual((info["seen"],info["count"]),(169,0))
            s=info["screening"]
            self.assertEqual((s["status"],s["reason"]),("not_examined","too_few_knots"))
            self.assertEqual((s["min_profiles"],s["max_window_profiles"]),(179,169))
            self.assertEqual((s["examined_windows"],s["examined_profiles"]),(0,0))
            self.assertTrue(s["manual_profiles"])
            self.assertEqual(io.parse((root/"manifest.json").read_bytes())["info"],info)
            self.assertFalse((root/"01").exists())
            with self.assertRaises(ValueError):
                scan_module=p if tag=="folio" else p.auto
                scan_module.merge(surf,root,self.root/"unwanted.tifxyz",[1])
            self.assertFalse((self.root/"unwanted.tifxyz").exists())

    def test_repeated_window_is_not_three_views(self):
        surf,ct=self.flat((14,14))
        s=p.scan(surf,ct,self.root/"repeat")["screening"]
        self.assertEqual((s["status"],s["reason"]),("no_proposal","too_few_views"))
        self.assertEqual((s["examined_windows"],s["examined_profiles"]),(16,196))
        self.assertEqual((s["view_upper_bound"],s["min_views"]),(0,3))
        other=p.auto.scan(surf,ct,self.root/"single")["screening"]
        self.assertEqual((other["status"],other["reason"]),("no_proposal","too_few_views"))

    def test_no_visible_samples_in_a_loaded_block(self):
        surf,ct=self.flat((5,7),depth=151)
        s=p.scan(surf,ct,self.root/"no-samples",sections=True)["screening"]
        self.assertEqual(s["preview_unavailable"],"no_samples")
        self.assertFalse(s["manual_profiles"])

    def test_structural_limits_after_initial_pass(self):
        a=p.wide.a
        def check(mask,proposed=0):
            groups=[list(a.windows(mask,mask,b)) for b in a.BASES]
            log=[dict(windows=len(rows),examined=sum(int(r["eligible"]) for r in rows),
                      proposed=proposed) for rows in groups]
            return a.screening([r for rows in groups for r in rows],log,mask,mask,0,
                               view_key=lambda r:p.view_key(p.wide.broaden(mask,r)))
        narrow=check(np.ones((20,29),bool))
        self.assertEqual((narrow["reason"],narrow["view_upper_bound"]),("too_few_views",2))
        islands=np.zeros((29,29),bool)
        islands[1:11,1:11]=islands[12:22,1:11]=True
        split=check(islands)
        self.assertEqual((split["reason"],split["fragment_limit"]),("fragmented_profiles",100))
        islands[11,11]=True
        self.assertIsNone(check(islands)["fragment_limit"])
        whole=np.ones((90,90),bool)
        self.assertEqual(check(whole)["reason"],"no_candidate")
        self.assertEqual(check(whole,1)["reason"],"withheld")

    def test_private_partial_profile_preview(self):
        surf,ct=self.flat((16,16),80)
        root=self.root/"partial"
        info=p.scan(surf,ct,root,sections=True)
        s=info["screening"]
        self.assertEqual((s["status"],s["reason"]),("not_examined","incomplete_profiles"))
        self.assertEqual((s["max_window_knots"],s["max_window_profiles"]),(256,144))
        self.assertNotIn(b'"manual":',(root/"manifest.json").read_bytes())
        payload=json.JSONDecoder().raw_decode((root/"index.html").read_text("utf8").split("profiles,manual}=",1)[1])[0]
        with Image.open(BytesIO(base64.b64decode(payload["manual"]))) as im:
            self.assertEqual(im.size,(16,16*49))
            self.assertEqual(im.getpixel((0,24)),(0,255))
            self.assertEqual(im.getpixel((15,24)),(0,0))
        self.assertIsNone(p.wide.a.profile_buffer((114,16),True))
        self.assertIsNone(p.wide.a.profile_buffer((16,113),False))

    def test_no_ct_stops_without_a_queue(self):
        surf,ct=self.flat((13,13),180)
        dest=self.root/"no-ct"
        with self.assertRaisesRegex(ValueError,"no CT sampled"):
            p.scan(surf,ct,dest,sections=True)
        self.assertFalse(dest.exists())

    def test_minimum_is_per_window(self):
        a=p.wide.a
        def summarize(valid,seen):
            rows=list(a.windows(valid,seen,a.BASES[0]))
            counts=[dict(windows=len(rows),examined=sum(int(r["eligible"]) for r in rows),proposed=0)]
            return a.screening(rows,counts,valid,seen,0)
        valid=np.ones((15,15),bool)
        seen=valid.copy()
        seen.flat[178:]=False
        self.assertEqual(summarize(valid,seen)["reason"],"incomplete_profiles")
        seen.flat[178]=True
        self.assertEqual(summarize(valid,seen)["examined_profiles"],179)
        narrow=np.ones((3,80),bool)
        self.assertEqual(summarize(narrow,narrow)["reason"],"narrow_grid")
        far=np.zeros((15,170),bool)
        far[:,:8]=far[:,-8:]=True
        self.assertEqual(summarize(far,far)["reason"],"too_few_knots")
        far[:,8:13]=True
        self.assertEqual(summarize(far,far)["examined_profiles"],195)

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
        self.assertEqual(report["screening"]["status"],"review")
        self.assertFalse(report["screening"]["manual_profiles"])
        self.assertGreaterEqual(report["screening"]["view_upper_bound"],3)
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
