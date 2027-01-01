"""Inspect an H13 edit in native orthogonal CT planes and surface coordinates.

This is a PRIVATE local viewer. HTML includes native scan data. Use only the
exact same set of tiles as when proposing a patch. Do not redistribute it.
"""
import argparse
from base64 import b64encode
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np
import h13_desk as desk
import h13_tool as tool
import h13_io as io
from h13_io import require

ex=tool.ex
core=ex.core
LIMIT=23_000_000


def encode(a):
    return b64encode(np.ascontiguousarray(a).tobytes()).decode("ascii")


def extent(old,new,mask,focus):
    require(mask.any() and mask[tuple(focus)],"need a moved focus")
    pts=np.concatenate([old[mask],new[mask]]).astype(float)
    lo,hi=pts.min(0),pts.max(0)
    size=np.clip(np.ceil(hi-lo).astype(int)+49,148,352)
    while int(np.prod(size))>LIMIT:
        size[size.argmax()]-=8
    anchor=.5*(old[tuple(focus)].astype(float)+new[tuple(focus)])
    center=np.rint((lo+hi)*.5).astype(int)
    center=np.minimum(np.maximum(center,np.ceil(anchor).astype(int)+32-size//2),
                      np.floor(anchor).astype(int)-32+size//2)
    low=np.clip(center-size//2,0,ex.LIMIT.astype(int)-size)
    return low,size


def crop(low,size,keys,read):
    """Pack observed intersections only, always ZYX. No intensity value signals a hole."""
    require(np.all(low>=0) and np.all(size>0) and np.all(size+low<=ex.LIMIT) and
            int(np.prod(size))<=LIMIT,"native crop bounds")
    starts=low//128
    stops=(low+size-1)//128
    pieces=[]
    volume=0
    for x,y,z in product(*(range(int(i),int(j)+1) for i,j in zip(starts,stops))):
        key=z,y,x
        if key not in keys:
            continue
        base=np.array((x,y,z))*128
        first=np.maximum(base,low)
        last=np.minimum(base+128,low+size)
        sub=tuple(slice(i,j) for i,j in zip((first-base)[::-1],(last-base)[::-1]))
        tile=read(key)[sub]
        require(tile.dtype==np.uint8 and tile.shape==tuple((last-first)[::-1]),"cropped tile")
        pieces.append(dict(at=(first-low).tolist(),size=(last-first).tolist(),data=encode(tile)))
        volume+=tile.size
    return dict(low=low.tolist(),size=size.tolist(),observed=int(volume),parts=pieces)


def image(positions,keys,read):
    """Four samples per chart interval, trilinear CT at signed normal offsets."""
    p=positions.astype("<f4")
    ok=np.isfinite(p).all(2)
    point=core.dense.interpolate(p,ok,4)
    normals=core.normals(p,ok)
    n=core.dense.interpolate(normals,ok,4)
    length=np.linalg.norm(n,axis=2)
    use=(length>.2)&np.isfinite(point).all(2)
    depths=(0,2,4)
    body=np.full((*use.shape,3),np.nan,np.float32)
    body[use]=core.dense.sample(point[use],n[use]/length[use,None],depths,keys,read,128)
    return dict(xyz=encode(p),normals=encode(normals.astype("<f8")),
                pictures=[desk.panel(layer) for layer in body.transpose(2,0,1)])


def add(result,key,p,keys,reader):
    require(key not in result["refs"] and list(p.shape[:2])==result["shape"],"chart crop")
    marker=io.sha(p.astype("<f4").tobytes())
    if marker not in result["geometry"]:
        result["geometry"][marker]=image(p,keys,reader)
    result["refs"][key]=marker


def data(source,level,p):
    raw,xyz=io.planes(source)
    require(io.identity(raw,xyz)==p["source"] and level.sha==p["scan"]["level"],"different source")
    updated=tool.verify(source,p)[1]
    x,valid=ex.grid(xyz)
    out,_=ex.grid(updated)
    reader=lru_cache(maxsize=48)(level)
    keys=tuple(sorted(level.entries))
    if "sweep" in p:
        require(io.sha(io.ascii_json(keys))==p["scan"]["roster"],"different CT selection")
    else:
        # Legacy manual proposals have no full roster. Limit the viewer to observed inputs.
        keys=tuple(sorted(tuple(map(int,label.split("/"))) for label in p["scan"]["chunks"]))
    for label,digest in p["scan"]["chunks"].items():
        key=tuple(map(int,label.split("/")))
        require(key in level.entries and io.sha(reader(key).tobytes())==digest,"wrong CT for review")
    i,j,k,l=box=p["box"]
    mark=p.get("sweep",{}).get("center",p["mark"])
    f=core.frame(x,box,mark,bridge=p["bridge"])
    old=x[i:j,k:l]
    new=out[i:j,k:l]
    flags=np.zeros_like(f.old,dtype="u1")
    flags.flat[p["ids"]]=p["flags"]
    moved=(flags&2)!=0
    focus=desk.landmark(moved,np.asarray(p["mark"])-[i,k])
    require(focus is not None,"no moved knot")
    low,size=extent(old,new,moved,focus)
    cube=crop(low,size,keys,reader)
    contained=np.ones(moved.shape,bool)
    for surface in (old,new):
        contained&=((surface>=low)&(surface<low+size)).all(2)
    sites=dict(focus=focus)
    for name,mask in desk.severity(flags).items():
        point=desk.landmark(mask&contained)
        if point is not None and point not in sites.values():
            sites[name]=point
    paths=core.traces(f,keys,reader)
    result=dict(cube=cube,shape=list(moved.shape),box=box,focus=focus,spots=sites,
              count=int(moved.sum()),inside=int((moved&contained).sum()),
              pitch=io.ALLOWED["voxelsize"],automatic="sweep" in p,flags=encode(flags),
              id=io.sha(tool.pack(p))[:16],crop=io.sha(io.ascii_json(cube))[:12],
              geometry={},refs={})
    add(result,"old",old,keys,reader)
    add(result,"proposed",new,keys,reader)
    tried={}
    for policy in ("support","center","reached","fraction","median"):
        idx=paths.choices[policy]
        if idx not in tried:
            trial,_=ex.candidate(f,paths,idx,require_mark="sweep" not in p)
            tried[idx]=trial.astype("<f4")
        if policy=="support":
            require(np.array_equal(tried[idx],new,equal_nan=True),"proposal cannot be reproduced")
        else:
            add(result,policy,tried[idx],keys,reader)
    require(io.identity(*io.planes(source))==p["source"],"source changed")
    return result


def page(payload):
    html=io.read(desk.CODE/"h13_section.html",130_000)
    packet=io.ascii_json(payload)
    require(len(packet)<=68_000_000 and b"<" not in packet and html.count(b"@@DATA@@")==1,"viewer data")
    return html.replace(b"@@DATA@@",packet)


def main(argv=None):
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("surface","level","patch","destination"):
        cli.add_argument(name,type=Path)
    cli.add_argument("--selection",type=Path)
    args=cli.parse_args(argv)
    target=io.new(args.destination,[args.surface,args.level])
    p=tool.unpack(io.read(args.patch,16_000_000))
    selection=desk.read_subset(args.selection)
    volume=io.Level(args.level,selection)
    result=data(args.surface,volume,p)
    from h13_auto import validate_level
    validate_level(volume,selection)
    payload=page(result)
    io.write(target,payload)
    require(io.read(target,len(payload))==payload,"write error")
    print(io.ascii_json(dict(proposal=result["id"],size=result["cube"]["size"])).decode("ascii"))


if __name__=="__main__":
    try:
        main()
    except (ValueError,KeyError,TypeError,IndexError,OSError,ArithmeticError) as exc:
        raise SystemExit("Stopped: "+str(exc)) from exc
