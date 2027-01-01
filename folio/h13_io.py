"""Strict local adapters for PHerc0358 level 0 and three float32 TIFF planes."""
from pathlib import Path
import hashlib
import io
import json
import re
import stat

import numpy as np
from PIL import Image
import h13_export as output

VOL="20250821151737"
VOLUME=VOL+"-9.362um-1.2m-113keV-masked.zarr"
ALLOWED=dict(format="tifxyz",type="seg",scale=[.25,.25],voxelsize=9.362,
             scroll_source="PHerc0358",volume=VOL,target_volume=VOLUME)
ARRAY=dict(zarr_format=2,shape=[14744,7783,7783],chunks=[128]*3,dtype="|u1",
           order="C",compressor=None,filters=None,dimension_separator="/",fill_value=0)
AXES=("x.tif","y.tif","z.tif")


def require(test,why):
    if not test:
        raise ValueError(why)


def ascii_json(value):
    return json.dumps(value,ensure_ascii=True,sort_keys=True,allow_nan=False,separators=(",",":")).encode("ascii")


def parse(data):
    def unique(pairs):
        obj=dict(pairs)
        require(len(pairs)==len(obj),"duplicate JSON key")
        return obj
    obj=json.loads(data.decode("utf-8"),object_pairs_hook=unique)
    require(type(obj) is dict,"object required")
    ascii_json(obj)
    return obj


def sha(data):
    return hashlib.sha256(data).hexdigest()


def ordinary(path,folder=False):
    """Refuse links and reparse points. Use only with trusted local directories."""
    p=Path(path)
    require(".." not in p.parts,"use normalized paths")
    st=p.lstat()
    require(not (getattr(st,"st_file_attributes",0)&getattr(stat,"FILE_ATTRIBUTE_REPARSE_POINT",1024)),
            "reparse point")
    require(stat.S_ISDIR(st.st_mode) if folder else stat.S_ISREG(st.st_mode),"ordinary path required")
    return st


def check_dir(path):
    p=Path(path).absolute()
    for d in (*reversed(p.parents),p):
        ordinary(d,True)
    return p


def read(path,limit):
    p=Path(path)
    st=ordinary(p)
    require(0<st.st_size<=limit,"bad local input size")
    with p.open("rb") as file:
        data=file.read(limit+1)
    require(len(data)==st.st_size,"input changed during read")
    return data


def write(path,data):
    with Path(path).open("xb") as file:
        require(file.write(data)==len(data),"short write")


def new(path,exclude=()):
    p=Path(path).absolute()
    check_dir(p.parent)
    require(not any(p.is_relative_to(Path(q).absolute()) for q in exclude),"output inside input")
    require(not p.exists() and not p.is_symlink(),"destination exists")
    return p


def metadata(raw):
    obj=parse(raw)
    require(all(obj.get(k)==v for k,v in ALLOWED.items()),"expected PHerc0358 level 0, 9.362um, scale 0.25")
    require(isinstance(obj.get("uuid"),str) and 0<len(obj["uuid"])<=160,"invalid surface identifier")
    return obj


def identity(raw,xyz):
    """Metadata bytes and decoded float planes. Independent of TIFF compressor."""
    require(xyz.dtype==np.dtype("<f4") and xyz.ndim==3 and xyz.shape[2]==3,"grid")
    head=ascii_json([sha(raw),list(xyz.shape),"<f4","XYZ"])
    h=hashlib.sha256(head)
    h.update(np.ascontiguousarray(xyz).tobytes())
    return h.hexdigest()


def planes(path):
    root=check_dir(path)
    raw=read(root/"meta.json",256_000)
    metadata(raw)
    xyz=[]
    for name in AXES:
        data=read(root/name,24_000_000)
        with Image.open(io.BytesIO(data),formats=["TIFF"]) as im:
            require(im.mode=="F" and im.n_frames==1 and im.width*im.height<=3_000_000
                    and im.tag_v2.get(274,1)==1,"expected one float32 plane with top-left origin")
            xyz.append(np.array(im,copy=True))
    p=np.stack(xyz,axis=2)
    # This adapter expects the customary -1 triple, so holes round-trip exactly.
    require(np.isfinite(p).all(),"use (-1,-1,-1) for missing knots")
    output.grid(p)
    return raw,p


def encode(xyz):
    for name,axis in zip(AXES,xyz.transpose(2,0,1),strict=True):
        f=io.BytesIO()
        Image.fromarray(np.ascontiguousarray(axis)).save(f,"TIFF",compression="tiff_deflate")
        yield name,f.getvalue()


def publish_local(dest,raw,xyz,exclude=()):
    """Create a NEW derived directory. Metadata is the last file written."""
    dst=new(dest,exclude)
    metadata(raw)
    output.grid(xyz)
    files=list(encode(xyz))
    dst.mkdir()
    for name,data in files:
        write(dst/name,data)
    write(dst/"meta.json",raw)
    meta,readback=planes(dst)
    require(meta==raw and identity(raw,xyz)==identity(meta,readback),"output failed readback")
    return identity(meta,readback)


class Level:
    """Read one existing Zarr v2 level. Missing chunks are unknown, never zeros."""
    def __init__(self,path,selection=None):
        self.root=check_dir(path)
        raw=read(self.root/".zarray",32_768)
        require(parse(raw)==ARRAY,"expected uncompressed PHerc0358 Zarr v2 level 0 with slash separator")
        self.sha=sha(raw)
        self.digests={}
        entries={}
        def numbered(parent,n):
            for sub in parent.iterdir():
                if re.fullmatch(r"0|[1-9][0-9]{0,2}",sub.name):
                    idx=int(sub.name)
                    require(128*idx<ARRAY["shape"][n],"tile number out of range")
                    if n<2:
                        ordinary(sub,True)
                    yield idx,sub
        if selection is None:
            for z,a in numbered(self.root,0):
                for y,b in numbered(a,1):
                    for x,f in numbered(b,2):
                        entries[z,y,x]=None
        else:
            for key,digest in selection.items():
                require(re.fullmatch(r"(0|[1-9][0-9]{0,2})(/(0|[1-9][0-9]{0,2})){2}",key)
                        and re.fullmatch("[0-9a-f]{64}",digest),"invalid requested tile")
                pos=tuple(map(int,key.split("/")))
                require(all(i*128<k for i,k in zip(pos,ARRAY["shape"])),"tile outside volume")
                entries[pos]=digest
        require(entries,"no CT chunks")
        self.entries=entries

    def __call__(self,key):
        expected=self.entries[key]
        # The raw outer chunks may include zero padding beyond the native scan.
        # Refuse the entire request if any such block would be used.
        require(all((i+1)*128<=bound for i,bound in zip(key,ARRAY["shape"],strict=True)),
                "padded outer chunks are unsupported")
        path=self.root.joinpath(*map(str,key))
        ordinary(path.parent.parent,True)
        ordinary(path.parent,True)
        data=read(path,128**3)
        digest=sha(data)
        label="/".join(map(str,key))
        require(len(data)==128**3 and (expected is None or expected==digest) and
                self.digests.setdefault(label,digest)==digest,"changed or invalid CT chunk")
        return np.frombuffer(data,np.uint8).reshape((128,)*3)
