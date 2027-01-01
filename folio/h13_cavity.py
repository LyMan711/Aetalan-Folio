"""Restore small holes within an established correction before tapering its seam."""
import numpy as np
import h13_relax as r

h=r.h
MODES=("original","harmonic","divide","interior","median","seam","anchors","larger","soft4")


def cavities(piece,eligible):
    """Reject components touching the exterior, a chart hole or an incomplete ray."""
    if piece.ndim!=2 or eligible.shape!=piece.shape or eligible.dtype!=bool or not np.isfinite(piece).all():
        raise ValueError("inputs")
    label=h.blend.components(piece==0)
    forbidden=~eligible
    forbidden[[0,-1]]=True
    forbidden[:,[0,-1]]=True
    k=np.bincount(label[label>=0],minlength=label.size)
    accept=(k>0)&(k<h.blend.FLOOR)
    accept[label[forbidden&(label>=0)]]=False
    return (label>=0)&accept[label]


def infer(piece,gaps,*,median=False):
    """Each 4-connected missing patch has a Dirichlet boundary made of measured or fixed nodes."""
    if gaps.dtype!=bool or piece.shape!=gaps.shape or (gaps&(piece!=0)).any() or (
        gaps[[0,-1]].any() or gaps[:,[0,-1]].any()):
        raise ValueError("invalid gaps")
    out=piece.astype(float)
    if not gaps.any():
        return out
    group=h.blend.components(gaps)
    for k in np.unique(group[gaps]):
        i,j=np.nonzero(group==k)
        m=len(i)
        if m>=h.blend.FLOOR:
            raise ValueError("too large")
        idx=np.full_like(group,-1)
        idx[i,j]=np.arange(m)
        system=4*np.eye(m)
        rhs=np.zeros(m)
        side=[]
        for a,b in ((1,0),(-1,0),(0,1),(0,-1)):
            z=idx[i+a,j+b]
            inner=z>=0
            system[inner,z[inner]]-=1
            rhs[~inner]+=piece[i[~inner]+a,j[~inner]+b]
            side.append((i[~inner]+a)*piece.shape[1]+j[~inner]+b)
        bounds=piece.flat[np.unique(np.concatenate(side))]
        val=np.full(m,np.median(bounds)) if median else np.linalg.solve(system,rhs)
        if not np.isfinite(val).all() or (val>bounds.max()+1.e-6).any() or (val<bounds.min()-1.e-6).any():
            raise ArithmeticError("maximum principle")
        out[i,j]=val
    return out


def depths(f,paths,idx,visible):
    piece=h.blend.biggest(paths.moves[idx])
    line=paths.lines[idx]
    ok=f.old&np.isfinite(f.normal).all(2)
    if visible.shape!=ok.shape or visible.dtype!=bool or not np.array_equal(f.old,f.good):
        raise ValueError("old-only observations")
    enclosed=cavities(piece,ok&visible)
    absent=enclosed&~np.isfinite(line)
    def smooth(v):
        return h.blend.soft(v,f.old)
    raw=smooth(piece)
    piece0=infer(piece,absent)
    goal=smooth(piece0)
    weights=smooth((~absent).astype(float))
    divide=np.divide(raw,weights,out=np.zeros_like(raw),where=weights>0)
    touched=(piece0!=0)&(smooth((piece0!=0).astype(float))>=1.)
    anchors=(piece!=0)&np.isfinite(line)&(abs(line-piece)<=1.)
    values=dict(original=raw,harmonic=goal,divide=divide,interior=smooth(infer(piece,enclosed)),
        median=smooth(infer(piece,absent,median=True)),seam=np.where(touched,piece0,goal),
        anchors=np.where(anchors,piece0,goal),larger=np.clip(1.1*raw,-20.,20.))
    # Quantize in the same order as h13_repair.strokes.
    def quantize(p):
        return np.where(ok,np.round(p,5).astype("<f4"),0.).astype("<f4")
    return quantize(piece),{k:quantize(z) for k,z in values.items()},dict(
                       enclosed=int(enclosed.sum()),missing=int(absent.sum()),pinned=int(anchors.sum()))


def export(f,line,piece,depth,*,marked=False):
    original=f.original[f.inside]
    if not piece.any() or marked and not h.guard.reached(piece,f.mark):
        return original.copy(),dict(reason="abstain")
    raw=original+h.fit.vector(depth,f.normal)
    q,n,fixed=h.fit.limits(raw,original,f.old,line,piece,f.normal,depth)
    active=h.fit.neighborhood(raw,original,f.old,depth)
    refit=h.fit.smooth_nodes(original,raw,f.old,active,q,n,fixed,"tangent")
    p=f.original.copy()
    p[f.inside][f.old]=refit[f.old]
    safe,info=h.guard.backoff(f.original,p,f.valid)
    out,note=r.ex.protect(f,safe[f.inside],require_mark=marked)
    changed=f.old&(out!=original).any(2)
    if (changed&(depth==0)).any() or (h.fit.length(out-original)[changed]>22).any():
        raise ArithmeticError("beyond movement limit")
    return out,dict(guard=info,export=note)


def complete(f,paths,idx,seen,*,marked=False,modes=MODES):
    if not set(modes)<=set(MODES) or "original" not in modes:
        raise ValueError("policies")
    piece,values,meta=depths(f,paths,idx,seen)
    line=paths.lines[idx]
    stored={}
    proposals={}
    for tag,depth in values.items():
        if tag not in modes:
            continue
        key=depth.tobytes()
        if key not in stored:
            stored[key]=export(f,line,piece,depth,marked=marked)
        proposals[tag]=stored[key][0]
    check=r.ex.candidate(f,paths,idx,require_mark=marked)[0]
    if not np.array_equal(proposals["original"],check,equal_nan=True):
        raise ArithmeticError("proposal drift")
    if "soft4" in modes:
        proposals.update(r.alternatives(f,paths,idx,check,required=marked,methods=("soft4",))[0])
    return proposals,meta
