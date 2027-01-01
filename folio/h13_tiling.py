"""In-memory cache for the ordinary 4x lattice. No tracing, no synthetic knots.

Each block owns a half-open rectangle of dense rays. Two extra rays on each
side are needed for the separable five-tap filter. Near the requested crop
edges the full-field filter is invalid and is re-evaluated on clipped strips.
"""
from collections import OrderedDict
from dataclasses import dataclass
import numpy as np

import h13_repair as h
from h13_io import require

STEP=4
DEPTHS=np.arange(-24,25)
WIDTH=h.pick.c.WIDTH


@dataclass
class Tile:
    index:np.ndarray
    values:np.ndarray
    roots:np.ndarray
    rays:int

    @property
    def size(self):
        return self.index.nbytes+self.values.nbytes+self.roots.nbytes


def bounds(keys):
    table=np.asarray(keys,dtype=np.int64)
    require(table.ndim==2 and table.shape[1]==3 and len(table)>0,"empty scan")
    lo=table.min(0)
    ext=table.max(0)-lo+1
    require((lo>=0).all() and (ext<=256).all(),"tile range")
    mask=np.zeros(tuple(ext),bool)
    mask[tuple((table-lo).T)]=True
    return mask,lo


def possible(points,normals,tiles):
    """Three necessary corners. The sampler still validates all eight at all depths."""
    mask,lo=tiles
    keep=np.ones(len(points),bool)
    for t in (0,-24,24):
        index=np.flatnonzero(keep)
        corner=np.floor(points[index]+normals[index]*t).astype(np.int64)//128
        coords=corner[:,::-1]-lo
        valid=((coords>=0)&(coords<mask.shape)).all(1)
        valid[valid]=mask[tuple(coords[valid].T)]
        keep[index]=valid
    return keep


class Lattice:
    def __init__(self,xyz,keys,reader,*,block=32,cap=448_000_000):
        require(type(block) is int and 3<=block<=64 and type(cap) is int and 0<=cap<=800_000_000,
                "cache configuration")
        require(xyz.ndim==3 and xyz.shape[-1]==3 and xyz.dtype==np.dtype("<f4"),"expected YX by XYZ")
        self.x=xyz.copy(order="C")
        self.x.flags.writeable=False
        self.v=np.isfinite(self.x).all(2)
        require((np.isfinite(self.x).any(2)==self.v).all(),"invalid grid")
        self.size=tuple(STEP*(k-1)+1 for k in self.v.shape)
        self.normal=h.normals(self.x,self.v)
        self.keys=tuple(sorted(keys))
        self.tiles=bounds(self.keys)
        self.read=reader
        self.side=block*STEP
        self.cap=cap
        self.current=0
        self.pool=OrderedDict()
        self.stats=dict(built=0,reused=0,evicted=0,peak=0,eligible=0,sampled=0,cached=0,
                        lookups=0,dense=0,complete=0)

    def span(self,start,n):
        stop=min(n,start+self.side)
        lo=max(start//STEP-1,0)
        hi=min((stop+STEP-2+2)//STEP+1,(n-1)//STEP+1)
        return slice(lo,hi),slice(start-lo*STEP,stop-lo*STEP)

    def build(self,y,x):
        r,i=self.span(y,self.size[0])
        c,j=self.span(x,self.size[1])
        valid=self.v[r,c]
        points=h.dense.interpolate(self.x[r,c],valid,STEP)
        normal=h.dense.interpolate(self.normal[r,c],valid,STEP)
        length=np.linalg.norm(normal,axis=2)
        active=(length>.2)&np.isfinite(points).all(2)
        p=points[active]
        unit=normal[active]/length[active,None]
        keep=possible(p,unit,self.tiles)
        raw=np.full((*active.shape,49),np.nan,"<f4")
        if keep.any():
            raw.reshape(-1,49)[np.flatnonzero(active)[keep]]=h.dense.sample(
                p[keep],unit[keep],DEPTHS,self.keys,self.read,128)
        field=raw[i,j]
        live=np.isfinite(field).all(2)
        index=np.full(live.shape,-1,"<i4")
        index[live]=np.arange(live.sum(),dtype="<i4")
        roots=h.roots(raw)[i,j][live] if live.any() else np.empty((0,WIDTH),"<f4")
        self.stats["eligible"]+=int(len(p))
        self.stats["sampled"]+=int(keep.sum())
        self.stats["cached"]+=int(live.sum())
        return Tile(index,field[live],roots,int(active[i,j].sum()))

    def get(self,key):
        if key in self.pool:
            self.stats["reused"]+=1
            self.pool.move_to_end(key)
            return self.pool[key]
        tile=self.build(*key)
        self.stats["built"]+=1
        if tile.size<=self.cap:
            while self.current+tile.size>self.cap:
                self.current-=self.pool.popitem(last=False)[1].size
                self.stats["evicted"]+=1
            self.current+=tile.size
            self.pool[key]=tile
            self.stats["peak"]=max(self.stats["peak"],self.current)
        return tile

    def query(self,box):
        r,t,c,u=box
        require(0<=r<t<=len(self.v) and 0<=c<u<=self.v.shape[1] and
                4<=t-r<=180 and 4<=u-c<=180,"cache window")
        r,t,c,u=r*STEP,(t-1)*STEP+1,c*STEP,(u-1)*STEP+1
        height,width=t-r,u-c
        roots=np.full((height,width,WIDTH),np.nan,"<f4")
        full=np.zeros((height,width),bool)
        strips=[np.full((4,width,49),np.nan,"<f4") for _ in range(2)]
        strips.extend(np.full((height,4,49),np.nan,"<f4") for _ in range(2))
        for y in range(r//self.side*self.side,t,self.side):
            for x in range(c//self.side*self.side,u,self.side):
                tile=self.get((y,x))
                if not len(tile.values):
                    continue
                y0,y1=max(r,y),min(t,y+self.side)
                x0,x1=max(c,x),min(u,x+self.side)
                ids=tile.index[y0-y:y1-y,x0-x:x1-x]
                ii,jj=np.nonzero(ids>=0)
                if not len(ii):
                    continue
                num=ids[ii,jj]
                i=ii+(y0-r)
                j=jj+(x0-c)
                roots[i,j]=tile.roots[num]
                full[i,j]=True
                for edge,hit in zip(strips,(i<4,i>=height-4,j<4,j>=width-4)):
                    if hit.any():
                        edge[i[hit]-(height-4 if edge is strips[1] else 0),
                             j[hit]-(width-4 if edge is strips[3] else 0)]=tile.values[num[hit]]
        for strip,edge in zip(strips,(np.s_[:2,:],np.s_[-2:,:],np.s_[:,:2],np.s_[:,-2:])):
            roots[edge]=h.roots(strip)[edge]
        self.stats["lookups"]+=1
        self.stats["dense"]+=full.size
        self.stats["complete"]+=int(full.sum())
        return roots,full
