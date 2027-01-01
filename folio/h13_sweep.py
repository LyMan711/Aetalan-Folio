"""Find whole, disjoint repair proposals using only an existing chart and local CT.

Coordinates are row/column in the chart, positions are XYZ. A vote describes
repeatability on the same scan. It is not a physical layer label.
"""
from collections import Counter
from dataclasses import dataclass, replace
import numpy as np
import h13_repair as h
import h13_export as ex

BASES=((0,0),(20,0),(0,20),(20,20))
STEPS=((0,0),(0,40),(40,0),(40,40))
METHODS=("support","reached","fraction","median")
RULES=("span","first","half","any")
MIN_SIDE=4
MIN_REPEAT=90
MIN_GROUPS=3
DEPTHS=np.arange(-24,25)
PREVIEW_SIDE=113


def profile_buffer(shape,sections):
    """Opt-in, bounded storage for manual inspection of a small chart."""
    if sections and max(shape)<=PREVIEW_SIDE:
        return np.full((*shape,len(DEPTHS)),np.nan,dtype=np.float32)
    return None


def visible(x,valid,keys,reader,*,profiles=None):
    n=h.normals(x,valid)
    have=np.isfinite(n).all(2)&valid
    out=np.zeros_like(have)
    for i in range(0,len(have),28):
        cut=np.s_[i:i+28]
        ok=have[cut]
        if ok.any():
            p=x[cut][ok].astype(float)
            direction=h.fit.unit(n[cut][ok])
            a=h.dense.sample(p,direction,DEPTHS,keys,reader,128)
            if profiles is not None:
                profiles[cut][ok]=a
            out[cut][ok]=np.isfinite(a).all(1)
    return out


def splits(n,k):
    start=k-81 if k else 0
    for i in range(start,n,81):
        yield max(0,i),min(i+81,n)


def windows(valid,seen,base):
    height,width=valid.shape
    for phase,(y,x) in enumerate(STEPS):
        for i,j in splits(height,y+base[0]):
            for k,l in splits(width,x+base[1]):
                old=int(valid[i:j,k:l].sum())
                if old:
                    visible_count=int(seen[i:j,k:l].sum())
                    yield dict(phase=phase,roi=[i,j,k,l],mark=[(i+j-1)/2,(k+l-1)/2],
                            old=old,visible=visible_count,eligible=min(j-i,l-k)>=MIN_SIDE and visible_count>=h.blend.FLOOR)


def repeatable(rows,valid):
    """An upper bound on the windows that could survive count() and select().

    Each tiling partitions the grid. At a given knot any *different* box
    covering it must therefore come from another tiling. Ignore agreement
    and count each old knot at most once, even if several boxes cover it.
    """
    boxes=Counter(tuple(r["roi"]) for r in rows if r["eligible"])
    if len(boxes)<2:
        return
    hits=np.zeros(valid.shape,np.uint8)
    for (i,j,k,l),n in boxes.items():
        hits[i:j,k:l]+=n
    for r in rows:
        if r["eligible"]:
            i,j,k,l=box=tuple(r["roi"])
            overlap=(hits[i:j,k:l]>boxes[box])&valid[i:j,k:l]
            if np.count_nonzero(overlap)>=MIN_REPEAT:
                yield r


def disconnected_limit(rows,seen):
    """Return the largest available island only if no window could seed an edit.

    roots() drops incomplete profiles. coherent() cannot move a rootless
    knot and biggest() needs a sign-consistent eight-connected component.
    Stop at the first window with enough support, without inferring success.
    """
    best=0
    checked=set()
    for r in rows:
        box=tuple(r["roi"])
        if not r["eligible"] or box in checked:
            continue
        checked.add(box)
        i,j,k,l=box
        mask=seen[i:j,k:l]
        if mask.all():
            return None
        labels=h.blend.components(mask)
        best=max(best,int(np.bincount(labels[mask]).max()))
        if best>=h.blend.FLOOR:
            return None
    return best


def screening(rows,groups,valid,seen,count,*,view_key=None):
    """Summarize the actual initial passes. Overlapping windows share profiles."""
    covered=np.zeros_like(seen)
    best_knots=best_profiles=examined=0
    for row in rows:
        i,j,k,l=row["roi"]
        if min(j-i,l-k)>=MIN_SIDE:
            best_knots=max(best_knots,row["old"])
            best_profiles=max(best_profiles,row["visible"])
        if row["eligible"]:
            examined+=1
            covered[i:j,k:l]=True
    if examined!=sum(g["examined"] for g in groups) or len(rows)!=sum(g["windows"] for g in groups):
        raise ValueError("inconsistent window accounting")
    required=MIN_GROUPS if len(groups)>1 else 1
    limit=start=0
    possible=set()
    for group in groups:
        end=start+group["windows"]
        eligible=list(repeatable(rows[start:end],valid))
        start=end
        if eligible:
            limit+=1
            if view_key:
                possible.update(view_key(r) for r in eligible)
    if view_key:
        limit=min(limit,len(possible))
    if count and limit<required:
        raise ValueError("inconsistent view accounting")
    offered=any(g["proposed"] for g in groups)
    island=disconnected_limit(rows,seen) if examined and not offered and not count else None
    if not examined:
        status="not_examined"
        if min(seen.shape)<MIN_SIDE:
            reason="narrow_grid"
        elif best_knots<h.blend.FLOOR:
            reason="too_few_knots"
        else:
            reason="incomplete_profiles"
    elif count:
        status,reason="review",None
    elif island is not None:
        status,reason="no_proposal","fragmented_profiles"
        limit=0
    elif limit<required:
        status,reason="no_proposal","too_few_views"
    else:
        status="no_proposal"
        reason="withheld" if offered else "no_candidate"
    return dict(status=status,reason=reason,examined_windows=examined,
                examined_profiles=int((covered&seen).sum()),min_side=MIN_SIDE,
                min_profiles=h.blend.FLOOR,max_window_knots=best_knots,
                max_window_profiles=best_profiles,min_repeat=MIN_REPEAT,
                min_views=required,view_upper_bound=limit,fragment_limit=island)


def travels(slab,known,mark):
    """A single-valued connected component never has two choices on the same ray.

    Trace that case by connected component. For any ambiguous component use the
    reference arrival order, with exactly the original incoming edges.
    """
    z=h.roots(slab)
    one=h.pick.one
    support=one.supported(known)
    start=4*np.asarray(mark)
    pins=[one.pick(z,support,start+q) for q in one.OFFSETS]
    edges=h.pick.c.connections(z,.7)
    labels=h.pick.c.label(z.size,edges).reshape(z.shape)
    labels[~np.isfinite(z)]=-1
    by_id={}
    path={}
    for pin in dict.fromkeys(pins):
        if pin is None:
            path[pin]=np.full(known.shape,np.nan,np.float32)
            continue
        key=int(labels[pin])
        if key not in by_id:
            members=labels==key
            if (members.sum(2)>1).any():
                by_id[key]=None
            else:
                take=members[::4,::4]
                raw=np.where(take,z[::4,::4],0).sum(2)
                by_id[key]=np.where(take.any(2),raw,np.nan)
        line=by_id[key]
        if line is None:
            line=one.f.first(z,edges,pin)[::4,::4].copy()
        path[pin]=line
    lines=np.stack([path[a] for a in pins])
    (selected,counts),moves=h.pick.reconstruct(lines,known)
    return h.Lines(pins,np.concatenate([lines,np.full_like(lines[:1],np.nan)]),moves,selected,counts)


@dataclass
class Patch:
    frame:int
    phase:int
    box:list
    near:bool
    ids:np.ndarray
    pos:np.ndarray
    large:np.ndarray
    after:np.ndarray
    repeated:int=0
    votes:int=1


def patch(number,record,near,ids,pos,x):
    raw=pos.astype(float)
    big=h.fit.length(raw-x.reshape(-1,3)[ids].astype(float))>2
    if not big.any() or (np.diff(ids)<=0).any() or not np.isfinite(pos).all():
        raise ValueError("invalid change list")
    return Patch(number,record["phase"],record["roi"],bool(near),ids,pos,ids[big],raw[big])


def compatible(a,b):
    if a.large[0]>b.large[-1] or a.large[-1]<b.large[0]:
        return np.empty(0,np.int64)
    _,i,j=np.intersect1d(a.large,b.large,assume_unique=True,return_indices=True)
    return i[h.fit.length(a.after[i]-b.after[j])<=2]


def count(items):
    for t in items:
        keep=np.zeros(len(t.large),bool)
        for u in items:
            if t.phase!=u.phase and t.box!=u.box:
                keep[compatible(t,u)]=True
        t.repeated=int(keep.sum())


def one_pass(x,valid,seen,keys,reader,base=BASES[0],methods=("support",),progress=None,audit=None):
    """Yield complete windows and their eligible proposals. Keep no scan chunks here."""
    if base not in BASES or not methods or len(set(methods))!=len(methods) or not set(methods)<=set(METHODS):
        raise ValueError("chart configuration")
    rows=list(windows(valid,seen,base))
    goal=sum(r["eligible"] for r in rows)
    book={name:[] for name in methods}
    finished=0
    for j,rec in enumerate(rows):
        if not rec["eligible"]:
            continue
        i,k,c,d=rec["roi"]
        f=h.frame(x,rec["roi"],rec["mark"])
        slab=h.dense.layers(f.xyz,f.normal,f.old,keys,reader)
        if not np.array_equal(np.isfinite(slab[::4,::4]).all(2),seen[i:k,c:d]):
            raise ValueError("scan availability mismatch")
        routes=travels(slab,f.old,f.mark)
        if audit:
            audit(rec,slab,f.old,f.mark,routes)
        del slab
        rec.update(votes=routes.counts["votes"],hits=routes.counts["hits"],choices=routes.choices)
        found={}
        for name in methods:
            which=routes.choices[name]
            if which not in found:
                output,log=ex.candidate(f,routes,which,require_mark=False)
                mask=f.old&(output!=f.original[f.inside]).any(2)
                found[which]=None
                if mask.any():
                    y,z=np.nonzero(mask)
                    ids=((y+i)*x.shape[1]+z+c).astype("<i4")
                    near=log["first"]["close"] and log["second"]["near"]
                    found[which]=patch(j,rec,near,ids,output[mask].astype("<f4"),x)
            if found[which] is not None:
                # Immutable coordinate arrays may be shared, vote counters may not.
                book[name].append(replace(found[which]))
        finished+=1
        if progress and (finished%20==0 or finished==goal):
            progress(finished,goal)
    for items in book.values():
        count(items)
    return rows,book


def distinct(r,s):
    i,j,k,l=r
    a,b,c,d=s
    return j<a or b<i or l<c or d<k


def select(items,shape,rule="span"):
    """The main rule reserves the entire overlapping window and a one-knot margin."""
    if rule not in RULES:
        raise ValueError("unknown selection")
    if rule=="first":
        return [t for t in items if t.phase==0 and t.near]
    if rule=="half":
        order=sorted(items,key=lambda t:(-t.repeated,-len(t.large),t.frame))
        blocked=np.zeros(shape,bool)
        result=[]
        for t in order:
            if t.repeated<90 or 2*t.repeated<len(t.large) or blocked.flat[t.ids].any():
                continue
            result.append(t)
            i,j=np.unravel_index(t.ids,shape)
            for y in (-1,0,1):
                for x in (-1,0,1):
                    blocked[(i+y).clip(0,shape[0]-1),(j+x).clip(0,shape[1]-1)]=True
        return result
    result=[]
    for t in sorted(items,key=lambda z:(-len(z.large),-z.repeated if rule=="span" else 0,z.frame)):
        if rule=="span" and t.repeated<MIN_REPEAT:
            continue
        if all(distinct(t.box,r.box) for r in result):
            result.append(t)
    return result


def combine(groups,minimum=MIN_GROUPS):
    """Count each alternative base only once per proposal. Never splice surfaces."""
    if not 1<=minimum<=len(groups):
        raise ValueError("vote count")
    pool=[]
    for i,current in enumerate(groups):
        for t in current:
            other=sum(any(len(compatible(t,u))>=90 for u in choices) for j,choices in enumerate(groups) if i!=j)
            t.votes=1+other
            if t.votes>=minimum:
                pool.append((i,t))
    kept=[]
    for i,t in sorted(pool,key=lambda a:(-len(a[1].large),-a[1].repeated,a[0],a[1].frame)):
        if all(distinct(t.box,r.box) for j,r in kept):
            kept.append((i,t))
    return kept
