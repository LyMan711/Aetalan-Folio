"""Private offline marked repairs. The later surface is not an input.

Run h13_desk.py --help. All outputs are new files or directories.
"""
import argparse
from base64 import b64encode
from functools import lru_cache
from io import BytesIO
from pathlib import Path
import sys

import numpy as np
from PIL import Image

import h13_tool as tool
import h13_io as io
import h13_repair as core
from h13_io import require

NEIGHBORHOOD=56
LEVELS=(-12,-8,-4,0,4,8,12)
SIDE=160
CODE=Path(__file__).resolve().parent


def box_at(shape,mark):
    y,x=map(float,mark)
    h,w=shape[:2]
    require(0<=y<=h-1 and 0<=x<=w-1,"mark outside the input")
    i,j=int(y+.5),int(x+.5)
    r=NEIGHBORHOOD
    return [max(0,i-r),min(h,i+r+1),max(0,j-r),min(w,j+r+1)]


def panel(a):
    """Encode CT-derived numbers, preserving alpha for genuinely missing information."""
    mask=np.isfinite(a)
    pixels=np.stack([np.where(mask,np.rint(np.clip(a,0,255)),0),mask*255],2).astype("u1")
    stream=BytesIO()
    Image.fromarray(pixels).save(stream,"PNG")
    return b64encode(stream.getvalue()).decode("ascii")


def html(payload):
    template=io.read(CODE/"h13_desk.html",90_000)
    obj=io.ascii_json(payload)
    require(b"<" not in obj and template.count(b"@@DATA@@")==1,"page payload")
    return template.replace(b"@@DATA@@",obj)


def read_subset(path):
    return io.parse(io.read(path,5_000_000)) if path is not None else None


def sketch(xyz,level):
    """An index map, native at chart knots. Sample two voxels toward the paper."""
    x,old=tool.ex.grid(xyz)
    normal=core.normals(x,old)
    visible=old&np.isfinite(normal).all(2)
    shade=np.where(old,115.+65.*np.nan_to_num(normal[:,:,2]),np.nan)
    shade[old&~visible]=80
    body=np.full(old.shape,np.nan)
    read=lru_cache(maxsize=32)(level)
    for y in range(0,len(x),32):
        sel=visible[y:y+32]
        if sel.any():
            values=core.dense.sample(x[y:y+32][sel],normal[y:y+32][sel],[2],level.entries,read,128)
            body[y:y+32][sel]=values[:,0]
    return dict(mode="pick",chart=panel(shade),ct=panel(body),rows=len(old),cols=old.shape[1],
                seen=int(np.isfinite(body).sum()),old=int(old.sum()),radius=NEIGHBORHOOD)


def texture(p,keys,read):
    ok=np.isfinite(p).all(2)
    a=core.dense.interpolate(p,ok,4)
    n=core.dense.interpolate(core.normals(p,ok),ok,4)
    size=np.linalg.norm(n,axis=2)
    use=np.isfinite(a).all(2)&(size>.2)
    img=np.full(size.shape,np.nan)
    img[use]=core.dense.sample(a[use],n[use]/size[use,None],[2],keys,read,128)[:,0]
    return panel(img)


def severity(flags):
    """The names describe rising-edge evidence, not decisions on authenticity."""
    large=(flags&2)!=0
    complete=((flags&72)==72)&large
    was=(flags&128)!=0
    now=(flags&48)==48
    parts={"small":flags==1,"both":complete&was&now,"old":complete&was&~now,
           "new":complete&~was&now,"neither":complete&~was&~now,"partial":large&~complete}
    require(np.array_equal(np.sum(list(parts.values()),axis=0),flags!=0),"overlap in review labels")
    return parts


def landmark(mask,point=None):
    if not mask.any():
        return None
    if point is None:
        labels=core.blend.components(mask)
        ids,counts=np.unique(labels[mask],return_counts=True)
        mask=labels==ids[counts.argmax()]
        point=np.mean(np.stack(np.nonzero(mask),1),0)
    q=np.stack(np.nonzero(mask),1)
    return q[((q-point)**2).sum(1).argmin()].tolist()


def trace(p,depth,origin):
    """Intersections of complete XYZ cells, diagonal (row,col) to (row+1,col+1)."""
    valid=np.isfinite(p).all(2)
    cells=valid[:-1,:-1]&valid[:-1,1:]&valid[1:,1:]&valid[1:,:-1]
    a,b,c,d=(v[cells].astype(float) for v in (p[:-1,:-1],p[:-1,1:],p[1:,1:],p[1:,:-1]))
    tri=np.stack([np.r_[a,a],np.r_[b,c],np.r_[c,d]],1)
    lower=tri[:,:,2]<=depth
    touch=lower!=np.roll(lower,1,axis=1)
    u,v=tri[touch],np.roll(tri,1,axis=1)[touch]
    alpha=((depth-u[:,2])/(v[:,2]-u[:,2]))[:,None]
    xy=u[:,:2]+alpha*(v[:,:2]-u[:,:2])-origin+.5
    seg=xy.reshape(-1,2,2)
    pick=(seg.min(1)<=SIDE).all(1)&(seg.max(1)>=0).all(1)&(np.linalg.norm(seg[:,0]-seg[:,1],axis=1)>1e-4)
    return np.rint(seg[pick]*1000).astype(int).ravel().tolist()


def cut(x,y,z,keys,read):
    i,j=np.indices((SIDE,SIDE))
    i,j=i+y,j+x
    a=np.full((SIDE,SIDE),np.nan)
    for u in np.unique(i//128):
        for v in np.unique(j//128):
            k=z//128,int(u),int(v)
            if k in keys:
                use=(i//128==u)&(j//128==v)
                a[use]=read(k)[z%128,i[use]%128,j[use]%128]
    return a


def window(start,finish,anchor,level,read):
    pos=start[tuple(anchor)].astype(float)
    next_pos=finish[tuple(anchor)].astype(float)
    x,y,z=map(int,np.rint((pos+next_pos)*.5))
    x,y=x-SIDE//2,y-SIDE//2
    frames=[]
    for step in LEVELS:
        k=z+step
        raw=cut(x,y,k,level.entries,read)
        frames.append(dict(z=k,scan=panel(raw),old=trace(start,k,(x,y)),new=trace(finish,k,(x,y)),
                           known=int(np.isfinite(raw).sum())))
    return dict(knot=anchor,x=x,y=y,frames=frames,move=round(float(np.linalg.norm(pos-next_pos)),3))


def checkpoint(source,level,p,*,extra=None):
    raw,xyz=io.planes(source)
    require(io.identity(raw,xyz)==p["source"] and level.sha==p["scan"]["level"],"wrong parent files")
    i,j,k,l=p["box"]
    updated=tool.verify(source,p)[1] if p["ids"] else xyz
    a,v=tool.ex.grid(xyz)
    b,u=tool.ex.grid(updated)
    a,b=a[i:j,k:l],b[i:j,k:l]
    flags=np.zeros((j-i,l-k),np.uint8)
    flags.flat[p["ids"]]=p["flags"]
    read=lru_cache(maxsize=40)(level)
    for key,digest in p["scan"]["chunks"].items():
        pos=tuple(map(int,key.split("/")))
        require(pos in level.entries and io.sha(read(pos).tobytes())==digest,"wrong review CT")
    sections=severity(flags)
    spot=np.asarray(p["mark"])-[i,k]
    near=landmark((flags&2)!=0,spot)
    anchor=near or landmark(v[i:j,k:l],spot)
    picked={"prompt":anchor}
    for name,m in sections.items():
        point=landmark(m)
        if point is not None:
            picked[name]=point
    if extra is not None:
        r,c=extra
        require(i<=r<j and k<=c<l and v[r,c],"focus requires a valid knot in the crop")
        picked["custom"]=[r-i,c-k]
    visits={name:window(a,b,point,level,read) for name,point in picked.items()}
    heat=np.zeros_like(flags)
    for n,m in enumerate(sections.values(),1):
        heat[m]=n
    return dict(mode="review",box=p["box"],mark=p["mark"],side=SIDE,
                old=texture(a,level.entries,read),new=texture(b,level.entries,read),
                groups={name:int(mask.sum()) for name,mask in sections.items()},
                heat=b64encode(heat.tobytes()).decode("ascii"),visits=visits,
                missing=p["report"]["missing_original_profile"],fingerprint=io.sha(tool.pack(p))[:16])


def generate(args):
    source,level=args.surface,args.level
    target=io.new(args.destination,[source,level])
    refs=read_subset(args.selection)
    volume=io.Level(level,refs)
    raw,x=io.planes(source)
    if args.command=="pick":
        data=sketch(x,volume)
        require(volume.digests,"no local image data")
        result=html(data)
        io.write(target,result)
        print("Single-sample coverage",data["seen"],"/",data["old"])
        return
    box=args.box or box_at(x.shape,args.mark)
    payload=tool.propose(source,level,box,args.mark,args.bridge,refs)
    patch=tool.pack(payload)
    require(len(patch)<=16_000_000,"patch size")
    report=checkpoint(source,volume,tool.unpack(patch),extra=args.focus)
    page=html(report)
    inventory=io.ascii_json(dict(patch=io.sha(patch),review=io.sha(page),scan=volume.digests))
    require(io.identity(*io.planes(source))==io.identity(raw,x)==payload["source"],"source changed")
    target.mkdir()
    for name,encoded in (("proposal.json",patch),("review.html",page),("inputs.json",inventory)):
        io.write(target/name,encoded)
        require(io.read(target/name,len(encoded))==encoded,"output readback")
    print(io.ascii_json(dict(edited=payload["report"]["edited"],groups=report["groups"],
                             review=report["fingerprint"])).decode("ascii"))


def main(argv=None):
    argv=sys.argv[1:] if argv is None else argv
    if argv and argv[0] in ("apply","undo"):
        return tool.cli(argv)
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    for cmd in ("pick","propose"):
        p=sub.add_parser(cmd,help="choose a mark on a chart" if cmd=="pick" else "make a review page and private patch")
        p.add_argument("surface",type=Path)
        p.add_argument("level",type=Path)
        p.add_argument("destination",type=Path,help="new HTML file" if cmd=="pick" else "new directory")
        p.add_argument("--selection",type=Path,help="optional approved Z/Y/X chunk to SHA-256 map")
        if cmd=="propose":
            p.add_argument("--mark",nargs=2,type=float,required=True,metavar=("ROW","COLUMN"))
            p.add_argument("--box",nargs=4,type=int,metavar=("TOP","BOTTOM","LEFT","RIGHT"))
            p.add_argument("--focus",nargs=2,type=int,metavar=("ROW","COLUMN"),help="inspect one more old knot")
            p.add_argument("--bridge",action="store_true",help="temporary chart support only")
    sub.add_parser("apply",help="apply an inspected patch to a new directory")
    sub.add_parser("undo",help="restore the original geometry to a new directory")
    generate(parser.parse_args(argv))


if __name__=="__main__":
    try:
        main()
    except (ValueError,KeyError,OSError,ArithmeticError,TypeError,IndexError) as exc:
        raise SystemExit("Stopped: "+str(exc)) from exc
