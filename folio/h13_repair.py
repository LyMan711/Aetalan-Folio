"""Marked-patch prototype for PHerc0358 CT. Pure local arrays, no file I/O.

Input chart is YX -> XYZ. A rough point is expressed in fractional chart knots.
Only previously valid vertices are ever proposed for export. Missing data abstain.
"""
from dataclasses import dataclass
import numpy as np
import h13_plate as plate
import h13_guard as guard
import h13_contact as contact
import h13_pick as pick
import h13_refine as fit
from h13_one import blend, dense, roots, nine

POLICIES=(*pick.POLICIES,"nearest")
HALO=12


@dataclass
class Frame:
    original: np.ndarray
    valid: np.ndarray
    inside: tuple
    xyz: np.ndarray
    normal: np.ndarray
    old: np.ndarray
    good: np.ndarray
    mark: np.ndarray


@dataclass
class Lines:
    pins: list
    lines: np.ndarray
    moves: np.ndarray
    choices: dict
    counts: dict


def normals(p,valid):
    z=np.where(valid[:,:,None],p,np.nan).astype(float)
    pad=np.pad(z,((1,1),(1,1),(0,0)),constant_values=np.nan)
    def sub(q):
        return np.where(np.isfinite(q),q,z)
    col=sub(pad[1:-1,2:])-sub(pad[1:-1,:-2])
    row=sub(pad[2:,1:-1])-sub(pad[:-2,1:-1])
    cross=np.cross(col,row)
    length=fit.length(cross)
    return np.divide(cross,length[...,None],out=np.full_like(z,np.nan),
                     where=(length>1.e-7)[...,None])


def frame(xyz,box,mark,*,bridge=False):
    """Build a sampling chart and an independent unfilled halo for edge checks."""
    if xyz.ndim!=3 or xyz.shape[2]!=3 or xyz.dtype!=np.dtype("<f4"):
        raise ValueError("float32 XYZ")
    i,j,k,l=box
    if not (0<=i<j<=len(xyz) and 0<=k<l<=xyz.shape[1] and 4<=j-i<=180 and 4<=l-k<=180):
        raise ValueError("crop range")
    m=np.asarray(mark,dtype=float)-[i,k]
    if m.shape!=(2,) or not ((m>=0)&(m<=[j-i-1,l-k-1])).all():
        raise ValueError("mark outside crop")
    a,b=max(0,i-HALO),max(0,k-HALO)
    area=np.s_[a:j+HALO,b:l+HALO]
    inside=np.s_[i-a:j-a,k-b:l-b]
    original=xyz[area].astype(float)
    ok=np.isfinite(original).all(2)
    if not ok[inside].any() or np.any(np.isfinite(original).any(2)!=ok):
        raise ValueError("empty or partial coordinates")
    p=original.copy()
    if bridge:
        # Predict temporary sampling locations, never output them as vertices.
        old=np.isfinite(xyz).all(2)
        want=plate.targets(old)
        if want.sum()>60_000:
            raise ValueError("provisional chart too large")
        z=xyz.copy()
        z[want]=np.round(plate.plate(xyz,old,want)["plate"],6).astype("<f4")
        p=z[area].astype(float)
    good=np.isfinite(p).all(2)
    n=normals(p,good)[inside]
    return Frame(original,ok,inside,p[inside],n,ok[inside],good[inside],m)


def candidates(slab,old,mark):
    z=roots(slab)
    pins,measured,shifts=nine(z,old,4*np.asarray(mark))
    choices,counts=pick.scores(measured,old,shifts)
    choices["nearest"]=10
    z0=z[::4,::4,0]
    lines=np.concatenate((measured,np.full_like(z0[None],np.nan),z0[None]))
    moves=np.concatenate((shifts,pick.c.coherent(z0)[None]))
    return Lines(pins,lines,moves,choices,counts)


def traces(f,keys,reader):
    slab=dense.layers(f.xyz,f.normal,f.good,keys,reader,step=4,radius=24)
    return candidates(slab,f.old,f.mark)


def strokes(f,paths,index):
    edits,extra=blend.versions(paths.moves[index],f.old,f.good)
    u=np.round(np.stack([edits[k] for k in ("hard","soft","ramp")]),5).astype("<f4")
    u[:,~np.isfinite(f.normal).all(2)]=0.
    return u,extra


def correct(f,paths,index,*,require_mark=True):
    """Produce one protected float32 crop, in the input chart and at its original extent."""
    (hard,soft,_),extra=strokes(f,paths,index)
    close=guard.reached(hard,f.mark)
    meta=dict(index=int(index),piece=int(np.count_nonzero(hard)),close=close)
    start=f.original[f.inside]
    if not hard.any() or (require_mark and not close):
        return start.copy(),dict(meta,status="abstain")
    line=paths.lines[index]
    active=f.old|extra
    base=np.where(active[...,None],f.xyz,np.nan).astype(float)
    if (np.any((soft!=0)&~active) or not np.isfinite(f.normal[soft!=0]).all()):
        raise ValueError("unsupported update")
    raw=base+fit.vector(soft,f.normal)
    q,n,fixed=fit.limits(raw,base,active,line,hard,f.normal,soft)
    movable=fit.neighborhood(raw,base,active,soft)
    trial=fit.smooth_nodes(base,raw,active,movable,q,n,fixed,"tangent")
    proposed=f.original.copy()
    proposed[f.inside][f.old]=trial[f.old]
    protected,info=guard.backoff(f.original,proposed,f.valid)
    edited=protected[f.inside]
    touched=f.old&(edited!=start).any(2)
    if np.any(touched&(soft==0)) or not np.array_equal(np.isfinite(edited).all(2),f.old):
        raise ArithmeticError("support drift")
    if any(guard.inspect(f.original,protected,f.valid)):
        raise ArithmeticError("malformed output")
    return edited,dict(meta,status="review" if touched.any() else "abstain",guard=info)


def measure(f,paths,proposal,index,keys,read):
    return contact.contexts(f.original[f.inside],proposal,f.old,f.normal,paths.lines[index],keys,read)


def run(xyz,box,mark,keys,read,*,bridge=False):
    """Return the proposed crop, context summary, and per-point image warning masks."""
    f=frame(xyz,box,mark,bridge=bridge)
    paths=traces(f,keys,read)
    idx=paths.choices["support"]
    trial,meta=correct(f,paths,idx)
    moved,near,full,edge=measure(f,paths,trial,idx,keys,read)
    changed=f.old&(trial!=f.original[f.inside]).any(2)
    info=dict(meta,starts=paths.pins,votes=paths.counts["votes"],
              old=int(f.old.sum()),provisional=int((f.good&~f.old).sum()),
              edited=int(changed.sum()),large=int(moved.sum()),complete=int(full.sum()),
              on_route=int(near.sum()),rising=int(edge.sum()),both=int((near&edge).sum()))
    flags=changed.astype("u1")+2*moved+4*near+8*full+16*edge
    return trial.astype("<f4"),info,flags.astype("u1")
