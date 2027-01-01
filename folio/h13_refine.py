"""Bounded repair of local mis-stretched regions on a proposed XYZ grid.

The measured branch is fixed. A displacement may be purely geometrical; this
routine does not select another branch, certify paper identity or alter the input.
"""
import numpy as np

MODES=("keep","hard","soft","ramp","tangent","core","fit")


def length(v):
    return np.linalg.norm(v,axis=-1)


def dot(u,v):
    return np.sum(u*v,axis=-1)


def unit(v):
    amount=length(v)
    return np.divide(v,amount[...,None],out=np.zeros_like(v),where=amount[...,None]>1.e-8)


def vector(a,n):
    return np.multiply(n,a[...,None],out=np.zeros(n.shape,float),where=a[...,None]!=0.)


def normal(p,ok):
    z=np.where(ok[...,None],p,np.nan).astype(float)
    pad=np.pad(z,((1,1),(1,1),(0,0)),constant_values=np.nan)
    def sub(q):
        return np.where(np.isfinite(q),q,z)
    col=sub(pad[1:-1,2:])-sub(pad[1:-1,:-2])
    row=sub(pad[2:,1:-1])-sub(pad[:-2,1:-1])
    return unit(np.cross(col,row))


def shape(p):
    a,b,c,d=p[:-1,:-1],p[:-1,1:],p[1:,1:],p[1:,:-1]
    return np.cross(b-a,c-a),np.cross(c-a,d-a)


def detail(p,ref,valid):
    """Reject short, long or inverted quads. Orientation is local, not global."""
    a,b,c,d=p[:-1,:-1],p[:-1,1:],p[1:,1:],p[1:,:-1]
    active=valid[:-1,:-1]&valid[:-1,1:]&valid[1:,1:]&valid[1:,:-1]
    spans=np.stack([length(u-v) for u,v in ((a,b),(b,c),(c,d),(d,a))])
    n,m=shape(p)
    rn,rm=shape(ref)
    bad=active&((spans.min(0)<2)|(spans.max(0)>6)|(dot(n,m)<=0))
    flip=active&((dot(n,rn)<=0)|(dot(m,rm)<=0))
    folded=np.zeros_like(active)
    # Across the lower and right cell edges two noncoplanar triangles meet.
    lower=active[1:]&active[:-1]&(dot(n[1:],m[:-1])<=0)
    right=active[:,1:]&active[:,:-1]&(dot(n[:,:-1],m[:,1:])<=0)
    folded[1:]|=lower
    folded[:-1]|=lower
    folded[:,1:]|=right
    folded[:,:-1]|=right
    return active,bad,flip,folded


def neighbors(a):
    v=np.pad(a,1)
    return v[:-2,1:-1]|v[2:,1:-1]|v[1:-1,:-2]|v[1:-1,2:]


def limits(soft,zero,valid,line,hard,normal0,depth):
    """Strong support requires an actual same-route measurement and four neighbors."""
    q=zero+vector(np.where(np.isfinite(line),line,0.),normal0)
    near=valid&(hard!=0)&(hard*line>0)&(abs(line-depth)<=1.)
    z=np.where(near,line,np.nan)
    v=np.pad(z,1,constant_values=np.nan)
    connected=np.maximum.reduce([abs(w-z) for w in
                    (v[:-2,1:-1],v[2:,1:-1],v[1:-1,:-2],v[1:-1,2:])])<=4
    measured=normal(q,near)
    strong=near&connected&(length(measured)>.9)
    plane=np.where(strong[...,None],measured,normal(soft,valid))
    return q,plane,strong


def neighborhood(soft,zero,valid,depth):
    here=detail(soft,zero,valid)
    before=detail(zero,zero,valid)
    bad=np.logical_or.reduce([a&~b for a,b in zip(here[1:],before[1:])])
    mask=np.zeros_like(valid)
    mask[:-1,:-1]|=bad
    mask[:-1,1:]|=bad
    mask[1:,1:]|=bad
    mask[1:,:-1]|=bad
    return (mask|neighbors(mask))&(depth!=0)&valid


def links(mask,valid):
    """Only include valid neighbors of editable points."""
    y,x=np.nonzero(mask)
    idx=np.arange(len(y))
    h,w=mask.shape
    out=[]
    for i,j in ((0,1),(1,0),(0,-1),(-1,0),(1,1),(-1,1),(-1,-1),(1,-1)):
        a,b=y+i,x+j
        take=(a>=0)&(a<h)&(b>=0)&(b<w)
        active=idx[take]
        active=active[valid[a[active],b[active]]]
        out.append((active,a[active],b[active]))
    return out


def clip_vec(v,limit):
    return v*np.minimum(1.,limit/np.maximum(length(v),1.e-12))[:,None]


def smooth_nodes(base,soft,valid,active,q,plane,strong,mode):
    """Simple constrained tangent or bounded local metric fit. Fixed chart exterior."""
    if mode not in MODES[-3:]:
        raise ValueError("fit mode")
    mask=active&(length(plane)>.9)
    if mode=="core":
        mask&=strong
    if not mask.any():
        return soft.copy()
    start=soft[mask].copy()
    fixed=base[mask]
    axes=plane[mask]
    pinned=strong[mask]
    residual=dot(start-q[mask],axes)
    graph=links(mask,valid)
    current=soft.copy()
    normal_cap=np.maximum(.5,np.abs(residual))
    # Strong support can move no farther off its plane than at the start
    # (within 0.5). All points stay within one voxel of their soft proposal.
    for _ in range(4 if mode=="tangent" else 24):
        here=current[mask]
        step=np.zeros_like(here)
        denom=np.zeros(len(here))
        for k,(nodes,y,x) in enumerate(graph):
            if k>=4 and mode=="tangent":
                break
            toward=current[y,x]-here[nodes]
            if mode=="tangent":
                f=1.
                weight=1.
            else:
                old=length(fixed[nodes]-base[y,x])
                wanted=np.clip(old,3.,5.) if k<4 else np.clip(old,4.,7.)
                delta=length(toward)
                bound=np.clip(delta,2.45,5.55) if k<4 else np.clip(delta,3.,8.)
                weight=.28 if k>=4 else 1.
                f=(delta-(.3*wanted+.7*bound))[:,None]/np.maximum(delta,1e-8)[:,None]
            step[nodes]+=weight*f*toward
            denom[nodes]+=weight
        step/=np.maximum(denom,1.)[:,None]
        diff=here-start
        if mode=="tangent":
            step*=.5
            step-=vector(dot(step,axes),axes)
        else:
            step=step*.95-.035*diff
            residual_now=residual+dot(diff,axes)
            step-=vector(np.where(pinned,.22*residual_now,0.),axes)
        trial=diff+clip_vec(step,.25)
        axial=dot(trial,axes)
        lateral=trial-vector(axial,axes)
        if mode=="tangent":
            update=clip_vec(lateral,.75)
        else:
            d=np.where(pinned,np.clip(residual+axial,-normal_cap,normal_cap)-residual,
                       np.clip(axial,-.5,.5))
            update=clip_vec(clip_vec(lateral,1.)+vector(d,axes),1.)
        current[mask]=start+update
    return current


def variants(base,n,valid,line,hard,soft,ramp):
    all_edits=(hard!=0)|(soft!=0)|(ramp!=0)
    if (all_edits&~valid).any() or not np.isfinite(n[all_edits]).all():
        raise ValueError("missing placement or direction")
    if not np.isfinite(base[valid]).all():
        raise ValueError("invalid base")
    points={"keep":base.astype(float)}
    for k,d in (("hard",hard),("soft",soft),("ramp",ramp)):
        points[k]=base+vector(d,n)
    seed=points["soft"]
    q,m,strong=limits(seed,base,valid,line,hard,n,soft)
    moving=neighborhood(seed,base,valid,soft)
    for mode in MODES[-3:]:
        points[mode]=smooth_nodes(base,seed,valid,moving,q,m,strong,mode)
    return points,dict(core=strong,active=moving,contact=q,plane=m)
