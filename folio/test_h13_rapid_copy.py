"""Run only from the assembled review copy with its --rapid option."""
from pathlib import Path
import tempfile
import unittest
import h13_folio as a
from test_h13_folio import padded


class Equivalent(unittest.TestCase):
    def test_outputs(self):
        def inventory(root):
            return {f.relative_to(root).as_posix():a.io.sha(f.read_bytes())
                    for f in root.rglob("*") if f.is_file()}
        for core in (False,True):
            with self.subTest(core=core), tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp)
                surface,level=padded(root)
                p=a.scan(surface,level,root/"one",core=core,sections=True)
                q=a.scan(surface,level,root/"two",core=core,sections=True,rapid=True)
                self.assertEqual(p["count"],1)
                self.assertEqual(p,q)
                self.assertEqual(inventory(root/"one"),inventory(root/"two"))
                self.assertEqual(a.validate(root/"one",[1]),a.validate(root/"two",[1]))
