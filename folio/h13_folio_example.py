"""No external inputs or network. Exercise the wider review workflow on a toy dome."""
from pathlib import Path
import sys
import h13_folio as folio
from test_h13_folio import padded


def demo(path,core=False):
    io=folio.io
    root=io.new(Path(path))
    root.mkdir()
    surface,level=padded(root)
    queue=root/"queue"
    trial=root/"trial.tifxyz"
    restored=root/"restored.tifxyz"
    code=lambda p:io.identity(*io.planes(p))
    before=code(surface)
    summary=folio.scan(surface,level,queue,core=core,sections=True)
    io.require(summary["count"]==1,"unexpected number of review sites")
    check=folio.validate(queue,[1])[0][0]
    i,j,k,l=check["box"]
    io.require(j-i==l-k==113 and check["sweep"]["origin_votes"]==4,"full-width test")
    folio.merge(surface,queue,trial,[1])
    folio.merge(trial,queue,restored,[1],undo=True)
    io.require(before==code(restored)==code(surface) and before!=code(trial),"round trip")
    print("Synthetic example. Open queue/index.html locally. All chart coordinates and metadata restored.")


if __name__=="__main__":
    if len(sys.argv) not in (2,3) or len(sys.argv)==3 and sys.argv[2]!="--core":
        raise SystemExit("Usage: python -B h13_folio_example.py NEW_DIRECTORY [--core]")
    demo(sys.argv[1],len(sys.argv)==3)
