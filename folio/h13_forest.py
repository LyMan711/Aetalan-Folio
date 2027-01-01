"""Grow single-valued patches on a lattice of measured layer candidates.

The promise is about projection to a local chart, not global sheet identity.
Graph order is deterministic. Nearest-neighbor edges come from h13_components.
"""
from array import array
import heapq
import numpy as np
import h13_components as c


def ordered(z,tol):
    # connections() has canonical lower-ID endpoint first.
    edges=c.connections(z,tol)
    flat=z.reshape(-1)
    delta=abs(flat[edges[:,0]]-flat[edges[:,1]])
    ix=np.lexsort((edges[:,1],edges[:,0],delta))
    return edges[ix],delta[ix]


class Forest:
    """Disjoint set union. Each component also remembers its occupied chart sites."""
    def __init__(self,size,width):
        self.width=width
        self.parent=array("i",range(size))
        self.components={}
        self.refused=0
        self.accepted=0

    def grow(self,edges):
        w,parent,groups=self.width,self.parent,self.components
        used,rejected=0,0
        if not len(edges):
            return
        links=memoryview(np.ascontiguousarray(edges,dtype=np.int32)).cast("B").cast("i")
        for k in range(0,len(links),2):
            a,b=links[k],links[k+1]
            while parent[a]!=a:
                parent[a]=parent[parent[a]]
                a=parent[a]
            while parent[b]!=b:
                parent[b]=parent[parent[b]]
                b=parent[b]
            if a==b:
                continue
            x,y=groups.get(a),groups.get(b)
            # A singleton occupies its own ray. Avoid millions of one-element sets.
            if x is None or (y is not None and len(x)<len(y)):
                a,b,x,y=b,a,y,x
            if x is None:
                if a//w==b//w:
                    rejected+=1
                    continue
                groups[a]={a//w,b//w}
            elif y is None:
                if b//w in x:
                    rejected+=1
                    continue
                x.add(b//w)
            else:
                if not x.isdisjoint(y):
                    rejected+=1
                    continue
                x.update(y)
                del groups[b]
            parent[b]=a
            used+=1
        self.refused+=rejected
        self.accepted+=used

    def labels(self,z):
        arr=np.asarray(self.parent)
        while True:
            nxt=arr[arr]
            if np.array_equal(nxt,arr):
                break
            arr=nxt
        label=arr.reshape(z.shape).copy()
        label[~np.isfinite(z)]=-1
        return label


def pin_height(z,where):
    if where is None:
        return np.full(z.shape[:2],np.nan,np.float32)
    return z[where]


def trace(z,lab,where):
    """Project the entire piece containing the selected measurement."""
    if where is None:
        return pin_height(z,where)
    take=lab==lab[where]
    if lab[where]<0 or (take.sum(2)>1).any():
        raise ValueError("not a single-valued component")
    return np.where(take.any(2),np.where(take,z,0.).sum(2),np.nan)


def first(z,edges,where):
    """Cheapest first arrival locks each ray. Same graph and seed as the forest.

    The cumulative edge cost follows the published rule from The Greek Library
    Team (see the attribution in the repository README). No private ink masks, smoothing or other native code.
    """
    if where is None:
        return pin_height(z,where)
    h,w,k=z.shape
    if not np.isfinite(z[where]):
        raise ValueError("invalid pin")
    start=int(np.ravel_multi_index(where,z.shape))
    a,b=edges.T
    src=np.r_[a,b]
    dst=np.r_[b,a]
    order=np.argsort(src,kind="stable")
    jump=memoryview(dst[order])
    indptr=memoryview(np.r_[0,np.bincount(src,minlength=z.size)].cumsum())
    data=memoryview(np.ascontiguousarray(z,dtype=np.float32).reshape(-1))
    done=bytearray(h*w)
    report=np.full(h*w,np.nan,np.float32)
    todo=[(0.,start)]
    while todo:
        score,curr=heapq.heappop(todo)
        pix=curr//k
        if done[pix]:
            continue
        done[pix]=1
        val=data[curr]
        report[pix]=val
        for idx in range(indptr[curr],indptr[curr+1]):
            nxt=jump[idx]
            if not done[nxt//k]:
                change=data[nxt]-val
                heapq.heappush(todo,(score+1+4*change*change,nxt))
    return report.reshape(h,w)


def pin(z,point,limit=12):
    """Nearest plausible old depth to a user mark, then row and column."""
    i,j=np.indices(z.shape[:2])
    y,x=point
    ok=(abs(i-y)<=limit)&(abs(j-x)<=limit)&(abs(z[:,:,0])<=1.5)
    if not ok.any():
        return None
    score=np.where(ok,(i-y)**2+(j-x)**2,np.inf)
    a,b=np.unravel_index(np.argmin(score),ok.shape)
    return int(a),int(b),0


def evaluate(z,old,where):
    if z.shape[:2]!=tuple(4*d-3 for d in old.shape):
        raise ValueError("unmatched grid")
    info={}
    out={}
    edges,cost=ordered(z,.85)
    f=Forest(z.size,z.shape[2])
    pos=0
    for level in (50,70,85):
        end=np.searchsorted(cost,np.float32(level/100.),side="right")
        f.grow(edges[pos:end])
        pos=end
        lab=f.labels(z)
        suffix="" if level==70 else str(level)
        votes,stats=c.proposals(z[::4,::4],lab[::4,::4],old)
        if stats["repeated"]:
            raise ValueError("duplicate component in one ray")
        out["auto"+suffix]=votes["largest"]
        out["pin"+suffix]=trace(z,lab,where)[::4,::4].copy()
        info[str(level)]={**stats,"accepted":f.accepted,"refused":f.refused,
                          "pin_hits":int(np.isfinite(out["pin"+suffix]).sum())}
        if level!=70:
            continue
        free=c.label(z.size,edges[:end]).reshape(z.shape)
        free[~np.isfinite(z)]=-1
        alt,info["free"]=c.proposals(z[::4,::4],free[::4,::4],old)
        out["free"]=alt["largest"]
        out["paired"]=votes["bracket"]
        out["first"]=first(z,edges[:end],where)[::4,::4].copy()
        out["flat"]=np.where(np.isfinite(z[::4,::4,0]),
                            z[where] if where is not None else np.nan,np.nan)
    return {k:c.coherent(v) for k,v in out.items()},info,out
