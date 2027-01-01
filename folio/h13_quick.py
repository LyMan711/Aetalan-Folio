"""Fast ordinary search on an unfilled chart. h13_scanwide remains the oracle."""
import numpy as np
from h13_io import require
import h13_tiling as tiles
import h13_scanwide as w

a=w.a
h=w.h


def follow(z,f):
    """Same graph as h13_sweep.travels. Keep the winning displacement only."""
    one=h.pick.one
    sites=one.supported(f.old)
    pins=[one.pick(z,sites,4*f.mark+v) for v in one.OFFSETS]
    edges=h.pick.c.connections(z,.7)
    labels=h.pick.c.label(z.size,edges).reshape(z.shape)
    labels[~np.isfinite(z)]=-1
    direct={}
    traces={}
    for pin in dict.fromkeys(pins):
        if pin is None:
            traces[pin]=np.full(f.old.shape,np.nan,"<f4")
            continue
        group=int(labels[pin])
        if group not in direct:
            piece=labels==group
            if (piece.sum(2)>1).any():
                direct[group]=None
            else:
                used=piece[::4,::4]
                heights=np.where(used,z[::4,::4],0).sum(2)
                direct[group]=np.where(used.any(2),heights,np.nan)
        route=direct[group]
        traces[pin]=one.f.first(z,edges,pin)[::4,::4].copy() if route is None else route
    lines=np.stack([traces[p] for p in pins])
    hit=np.isfinite(lines)&f.old
    votes=(hit&(abs(lines)<=1.5)).sum((1,2))
    idx=int(votes.argmax())
    meta=dict(index=idx,votes=votes.tolist(),hits=hit.sum((1,2)).tolist())
    moves=np.zeros_like(lines)
    moves[idx]=h.pick.c.coherent(lines[idx])
    return h.Lines(pins,lines,moves,{"support":idx},meta),meta


def solve(cache,n,rec,seen,inspect=None):
    x=cache.x
    f=h.frame(x,rec["roi"],rec["mark"])
    roots,full=cache.query(rec["roi"])
    i,j,k,l=rec["roi"]
    require(np.array_equal(full[::4,::4],seen[i:j,k:l]),"observed rays")
    paths,report=follow(roots,f)
    p,_=a.ex.candidate(f,paths,report["index"],require_mark=False)
    change=w.delta(x,n,rec,p)
    report["large"]=len(change.large) if change else 0
    if inspect:
        inspect(n,rec,change,roots,full,report)
    return change,report


def search(cache,seen,offset=0,progress=None,inspect=None):
    """Independently repeat the four origin groups, retaining the publication log schema."""
    require(type(offset) is int and 0<=offset<=20,"offset")
    x,v=cache.x,cache.v
    require(seen.dtype==bool and seen.shape==v.shape and not (seen&~v).any(),"scan mask")
    groups=[]
    info=[]
    rows=[]
    for i,(y,k) in enumerate(a.BASES):
        base=y+offset,k+offset
        start=len(rows)
        region=list(a.windows(v,seen,base))
        rows.extend(region)
        eligible=[n for n in range(start,len(rows)) if rows[n]["eligible"]]
        proposals=[]
        for count,n in enumerate(eligible,1):
            patch,rows[n]["quick"]=solve(cache,n,rows[n],seen,inspect)
            if patch:
                proposals.append(patch)
            if progress and (not count%40 or count==len(eligible)):
                progress(i,count,len(eligible))
        a.count(proposals)
        for p in proposals:
            rows[p.frame]["repeat"]=p.repeated
        kept,veto=w.compose(x,v,a.select(proposals,v.shape))
        large=[]
        for p in kept:
            rec=w.broaden(x,rows[p.frame])
            patch,stats=solve(cache,p.frame,rec,seen,inspect)
            rows[p.frame]["expanded"]=dict(record=rec,result=stats)
            if patch:
                large.append(patch)
        final,drop=w.compose(x,v,large)
        groups.append(final)
        info.append(dict(base=list(base),windows=len(region),examined=len(eligible),proposed=len(proposals),
                    kept=len(kept),choices=[p.frame for p in kept],wide=[p.frame for p in final],
                    withdrawn=[veto,drop]))
    live,removed=w.compose(x,v,[p for _,p in a.combine(groups)])
    votes={str(p.frame):dict(group=i,votes=p.votes) for i,parts in enumerate(groups) for p in parts}
    return live,dict(offset=offset,groups=info,rows=rows,votes=votes,removed=removed)


def sweep(x,v,seen,keys,reader,offset=0,progress=None):
    cache=tiles.Lattice(x,keys,reader)
    require(np.array_equal(cache.v,v),"invalid coordinate support")
    return search(cache,seen,offset,progress)
