"""Sweep 16 offset grids, recenter at width 113, require three groups to agree.

Only the input chart and available CT are used. All offsets in chart knots.
"""
import numpy as np
import h13_sweep as a
from h13_io import require

h=a.h


def broaden(x,rec):
    y,x0=(int(v+.5) for v in rec["mark"])
    roi=[max(y-56,0),min(y+57,len(x)),max(x0-56,0),min(x0+57,x.shape[1])]
    return dict(roi=roi,phase=rec["phase"],mark=rec["mark"])


def delta(x,n,row,z):
    i,j,k,l=row["roi"]
    base=x[i:j,k:l]
    take=np.isfinite(base).all(2)&(base!=z).any(2)
    if not take.any():
        return None
    y,b=np.nonzero(take)
    ids=((y+i)*x.shape[1]+b+k).astype("<i4")
    return a.patch(n,row,False,ids,z[take].astype("<f4"),x)


def compose(x,v,items):
    """Reject touching suggestions. Also reject both sides of any new local defect."""
    index={p.frame:p for p in items}
    require(len(index)==len(items),"duplicate window")
    if not items:
        return [],dict(clash=[],defect=[])
    owner=np.full(v.shape,-1,np.int32)
    clash=set()
    for n,p in sorted(index.items()):
        require(n>=0 and v.flat[p.ids].all(),"invalid footprint")
        yy,xx=np.unravel_index(p.ids,v.shape)
        for dy in (-1,0,1):
            for dx in (-1,0,1):
                found=owner[(yy+dy).clip(0,len(v)-1),(xx+dx).clip(0,v.shape[1]-1)]
                if (found>=0).any():
                    clash.add(n)
                    clash.update(int(t) for t in found[found>=0])
        owner.flat[p.ids]=n
    kept=[p for p in items if p.frame not in clash]
    drop=[]
    while kept:
        owner.fill(-1)
        z=x.copy(order="C")
        for p in kept:
            owner.flat[p.ids]=p.frame
            z.reshape(-1,3)[p.ids]=p.pos
        bad=set()
        for p in kept:
            i,j,k,l=p.box
            roi=np.s_[max(i-4,0):j+4,max(k-4,0):l+4]
            failed=a.ex.checks(x[roi],v[roi])(z[roi])
            if failed.any():
                part=owner[roi][failed]
                require((part>=0).any(),"unassigned seam")
                bad.update(int(u) for u in np.unique(part[part>=0]))
        if not bad:
            break
        kept=[p for p in kept if p.frame not in bad]
        drop.extend(sorted(bad))
    return kept,dict(clash=sorted(clash),defect=sorted(drop))


def infer(x,n,row,keys,reader,visible):
    i,j,k,l=row["roi"]
    f=h.frame(x,row["roi"],row["mark"])
    slab=h.dense.layers(f.xyz,f.normal,f.old,keys,reader)
    require(np.array_equal(np.isfinite(slab[::4,::4]).all(2),visible[i:j,k:l]),"missing scan support")
    paths=a.travels(slab,f.old,f.mark)
    idx=paths.choices["support"]
    z,_=a.ex.candidate(f,paths,idx,require_mark=False)
    p=delta(x,n,row,z)
    return p,dict(index=int(idx),votes=paths.counts["votes"],hits=paths.counts["hits"],
                  large=0 if p is None else len(p.large))


def sweep(x,v,seen,keys,reader,offset=0,progress=None):
    require(type(offset) is int and 0<=offset<=20,"offset")
    bases=[(a0+offset,b+offset) for a0,b in a.BASES]
    records=[]
    groups=[]
    counts=[]
    for group,base in enumerate(bases):
        windows=list(a.windows(v,seen,base))
        goal=sum(int(rec["eligible"]) for rec in windows)
        done=0
        offered=[]
        for n,row in enumerate(windows,len(records)):
            if not row["eligible"]:
                continue
            p,notes=infer(x,n,row,keys,reader,seen)
            row["quick"]=notes
            if p:
                offered.append(p)
            done+=1
            if progress and (done==goal or done%40==0):
                progress(group,done,goal)
        a.count(offered)
        for t in offered:
            windows[t.frame-len(records)]["repeat"]=t.repeated
        chosen=a.select(offered,v.shape)
        first,removed=compose(x,v,chosen)
        wide=[]
        for t in first:
            row=windows[t.frame-len(records)]
            rec=broaden(x,row)
            p,info=infer(x,t.frame,rec,keys,reader,seen)
            row["expanded"]=dict(record=rec,result=info)
            if p:
                wide.append(p)
        batch,refused=compose(x,v,wide)
        groups.append(batch)
        counts.append(dict(base=list(base),windows=len(windows),examined=done,proposed=len(offered),kept=len(first),
                   choices=[p.frame for p in first],wide=[p.frame for p in batch],withdrawn=[removed,refused]))
        records.extend(windows)
    picked=a.combine(groups)
    live,removed=compose(x,v,[p for g,p in picked])
    votes={str(p.frame):dict(group=g,votes=p.votes) for g,items in enumerate(groups) for p in items}
    return live,dict(offset=offset,groups=counts,rows=records,votes=votes,removed=removed)
