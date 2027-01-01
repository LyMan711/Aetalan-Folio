"""A reversible local proposal for a user-marked area of PHerc0358. No network code."""
from pathlib import Path
import argparse
import base64
import json

import numpy as np
import h13_export as ex
import h13_io as io
from h13_io import require

SCHEMA="marked-patch/1"


def target_meta(points,source,patch):
    _,valid=ex.grid(points)
    xyz=points[valid]
    identity="candidate_"+io.sha(io.ascii_json(patch))[:16]
    return io.ascii_json(dict(io.ALLOWED,uuid=identity,name=identity,anatomy_certified=False,
           coordinate_system="native XYZ voxels, level 0",
           bbox=[xyz.min(0).tolist(),xyz.max(0).tolist()],
           source_surface=io.metadata(source)["uuid"],source_sha256=patch["source"],
           note="Proposed geometry for visual review. Same index domain as parent. "
                "Possible sheet jumps. No ink input. No certification."))


def pack(obj):
    return io.ascii_json(dict(payload=obj,sha256=io.sha(io.ascii_json(obj))))+b"\n"


def unpack(data):
    obj=io.parse(data)
    p=obj["payload"]
    require(io.sha(io.ascii_json(p))==obj["sha256"] and p["schema"]==SCHEMA,"patch checksum or version")
    return p


def inspect(before,after,box,mark,flags):
    a,v=ex.grid(before)
    z,ok=ex.grid(after)
    require(np.array_equal(v,ok) and after[~v].tobytes()==before[~v].tobytes(),"changed hole")
    i,j,k,l=box
    require(all(type(t) is int for t in box),"integer bounds")
    frame=ex.core.frame(a,box,mark)
    movement=(before!=after).any(2)
    relevant=movement[i:j,k:l]
    require(int(movement.sum())==int(relevant.sum())==int((flags!=0).sum())
            and np.array_equal(relevant,flags!=0),"scope mismatch")
    patch=frame.original.copy()
    patch[frame.inside]=z[i:j,k:l]
    require(not ex.checks(frame.original,frame.valid)(patch).any(),"unsafe mesh")
    d=ex.f.length(patch-frame.original)[frame.inside]
    require(not (d>22.).any() and np.array_equal(d>2,(flags&2)!=0),"invalid motion")
    require(not movement.any() or ex.g.reached(d>2,frame.mark),"no significant edit near mark")


def propose(folder,level,box,mark,bridge=False,selection=None):
    raw,xyz=io.planes(folder)
    tiles=io.Level(level,selection)
    trial,report,flags=ex.run(xyz,box,mark,tiles.entries,tiles,bridge=bridge)
    require(tiles.digests,"no nearby scan chunks")
    i,j,k,l=box
    out=xyz.copy()
    out[i:j,k:l]=trial
    inspect(xyz,out,box,mark,flags)
    ids=np.flatnonzero(flags)
    # Distinguish actual 49-sample coverage from the route hit count. The
    # smoothing shoulder may enter unknown space even at small displacements.
    frame=ex.core.frame(ex.grid(xyz)[0],box,mark,bridge=bridge)
    changed=flags!=0
    n=frame.normal[changed]
    n=n/np.linalg.norm(n,axis=1)[:,None]
    data=ex.c.sampler.sample(frame.xyz[changed],n,np.arange(-24,25),tuple(tiles.entries),tiles,128)
    no_profile=~np.isfinite(data).all(1)
    report.update(small_not_rechecked=int((flags==1).sum()),
                  missing_original_profile=int(no_profile.sum()),
                  missing_large=int((no_profile&(flags[changed]!=1)).sum()))
    src=xyz[i:j,k:l].reshape(-1,3)
    dst=trial.reshape(-1,3)
    p=dict(schema=SCHEMA,source=io.identity(raw,xyz),source_meta=base64.b64encode(raw).decode("ascii"),
           box=box,mark=mark,bridge=bridge,scan=dict(level=tiles.sha,chunks=tiles.digests),
           report=report,ids=ids.tolist(),flags=flags.ravel()[ids].tolist(),
           incomplete_input=ids[no_profile].tolist(),
           old=src[ids].tolist(),new=dst[ids].tolist())
    # The derived identifier is based on the proposal before adding the target digest.
    meta=target_meta(out,raw,p)
    p["target"]=io.identity(meta,out)
    return p


def verify(folder,patch,undo=False):
    raw,xyz=io.planes(folder)
    p=patch
    require(p["schema"]==SCHEMA and io.identity(raw,xyz)==p["target" if undo else "source"],
            "wrong source grid or metadata")
    original=base64.b64decode(p["source_meta"],validate=True)
    require(len(original)<=256_000,"metadata size")
    io.metadata(original)
    i,j,k,l=box=p["box"]
    require(all(type(n) is int for n in box) and 0<=i<j<=len(xyz) and
            0<=k<l<=xyz.shape[1] and max(j-i,l-k)<=180,"bad box")
    require(0<len(p["ids"])<=(j-i)*(l-k),"empty or oversized proposal")
    require(all(type(n) is int and 0<=n<(j-i)*(l-k) for n in p["ids"]),"index range")
    ids=np.asarray(p["ids"],dtype=np.int64)
    require((np.diff(ids)>0).all(),"repeated or unordered indices")
    r,c=np.unravel_index(ids,(j-i,l-k))
    flags=np.zeros((j-i,l-k),np.uint8)
    require(len(p["flags"])==len(ids) and all(type(n) is int and 1<=n<=255 and n%2==1
            for n in p["flags"]),"invalid flags")
    flags[r,c]=p["flags"]
    missed=p["incomplete_input"]
    require(all(type(k) is int for k in missed) and missed==sorted(set(missed)) and
            set(missed)<=set(p["ids"]) and p["report"]["missing_original_profile"]==len(missed)
            and p["report"]["missing_large"]==sum(int(flags.flat[k]>1) for k in missed)
            and p["report"]["small_not_rechecked"]==int((flags==1).sum()),"coverage count")
    require(all(p["report"].get(k)==v for k,v in ex.explain(flags).items()),"review counts")
    idx=r+i,c+k
    old,new=(np.asarray(p[key],dtype="<f4") for key in ("old","new"))
    require(old.shape==new.shape==(len(ids),3) and
            np.array_equal(xyz[idx],new if undo else old),"preimage mismatch")
    out=xyz.copy()
    out[idx]=old if undo else new
    a,b=(out,xyz) if undo else (xyz,out)
    inspect(a,b,box,p["mark"],flags)
    meta=target_meta(b,original,{k:v for k,v in p.items() if k!="target"})
    require(io.identity(original,a)==p["source"] and io.identity(meta,b)==p["target"],"target mismatch")
    return (original if undo else meta),out


def cli(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    add=sub.add_parser("propose",help="write only a private review patch")
    add.add_argument("surface",type=Path)
    add.add_argument("level",type=Path,help="local uncompressed Zarr level 0 directory")
    add.add_argument("patch",type=Path)
    add.add_argument("--box",type=int,nargs=4,metavar=("TOP","BOTTOM","LEFT","RIGHT"),required=True)
    add.add_argument("--mark",type=float,nargs=2,metavar=("ROW","COL"),required=True)
    add.add_argument("--bridge",action="store_true",help="use provisional samples only, never fill holes")
    add.add_argument("--selection",type=Path,help="optional JSON of allowed z/y/x keys to SHA-256")
    for name in ("apply","undo"):
        cmd=sub.add_parser(name,help="write a NEW directory after verifying both sides")
        cmd.add_argument("surface",type=Path)
        cmd.add_argument("patch",type=Path)
        cmd.add_argument("output",type=Path)
    args=parser.parse_args(argv)
    if args.command=="propose":
        target=io.new(args.patch,[args.surface,args.level])
        subset=None if args.selection is None else io.parse(io.read(args.selection,5_000_000))
        p=propose(args.surface,args.level,args.box,args.mark,args.bridge,subset)
        data=pack(p)
        require(len(data)<=16_000_000,"patch size")
        if p["ids"]:
            verify(args.surface,unpack(data))
        io.write(target,data)
        require(io.read(target,16_000_000)==data,"bad patch write")
        result=p["report"]
    else:
        p=unpack(io.read(args.patch,16_000_000))
        raw,xyz=verify(args.surface,p,args.command=="undo")
        digest=io.publish_local(args.output,raw,xyz,[args.surface])
        result=dict(command=args.command,grid_and_metadata_sha256=digest)
    print(json.dumps(result,ensure_ascii=True,sort_keys=True))


if __name__=="__main__":
    try:
        cli()
    except (ValueError,KeyError,OSError,ArithmeticError,TypeError,IndexError) as exc:
        raise SystemExit("Stopped: "+str(exc)) from exc
