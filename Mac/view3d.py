"""Fast local preview of metric point clouds and triangle meshes. Keeps original units."""
from pathlib import Path
from functools import lru_cache
import ctypes as C
import subprocess,os
import numpy as np
import cv2 as cv

@lru_cache(1)
def lib():
    src=Path(__file__).absolute().with_name('Surface.cpp')
    out=src.parent/'__pycache__'/'libDepthStageSurface.dylib'
    out.parent.mkdir(exist_ok=True)
    if not out.exists() or src.stat().st_mtime>out.stat().st_mtime:
        tmp=out.with_suffix('.%d.dylib'%os.getpid())
        subprocess.run(['xcrun','clang++','-std=c++17','-O3','-ffast-math','-dynamiclib','-fPIC',str(src),'-o',str(tmp)],check=True)
        tmp.replace(out)
    dll=C.CDLL(str(out))
    P=C.c_void_p;I=C.c_int;F=C.c_float
    dll.surface_view.restype=None
    dll.surface_view.argtypes=[P,P,I,I,P,P,P,I,P,I,P,P]+[F]*9
    return dll

def read_mesh(f):
    # Our Open3D PLYs store doubles for XYZ and normals, followed by RGB8.
    with open(f,'rb') as s:
        assert s.readline().strip()==b'ply'
        n=m=0
        for _ in range(64):
            line=s.readline().decode().strip()
            if line.startswith('element vertex '):n=int(line.split()[-1])
            if line.startswith('element face '):m=int(line.split()[-1])
            if line=='end_header':break
        if not n or not m:raise ValueError('Expected a binary DepthStage mesh')
        v=np.fromfile(s,[('p','<f8',3),('n','<f8',3),('color','u1',3)],count=n)
        ids=np.fromfile(s,[('m','u1'),('tri','<i4',3)],count=m)
        if len(ids)!=m or (ids['m']!=3).any():raise ValueError('Not a binary triangle list')
        return tuple(np.ascontiguousarray(a,dtype=d) for a,d in zip([v['p'],v['color'],v['n'],ids['tri']],['f','f','f','i']))

def look(eye,target,up=(0,1,0),roll=0):
    def unit(x):return x/max(np.linalg.norm(x),1e-8)
    f=unit(np.array(target)-np.array(eye));x=unit(np.cross(f,up));y=unit(np.cross(x,f))
    c,s=np.cos(roll),np.sin(roll)
    return np.array([c*x+s*y,c*y-s*x,f],np.float32)

def orbit(centre,az,el,distance,roll=0.):
    a,e=np.deg2rad([az,el])
    eye=np.array(centre)+distance*np.array([np.sin(a)*np.cos(e),np.sin(e),np.cos(a)*np.cos(e)])
    return eye.astype('f'),look(eye,centre,roll=np.deg2rad(roll))

def viewport(img,pose,lens,mesh,radius=0.,light=.75,wire=0.,alpha=1.,z=None,cull=False):
    eye,basis=pose
    h,w=img.shape[:2]
    if z is None:z=np.full((h,w),1e6,np.float32)
    if np.isscalar(lens):lens=(lens,lens,w/2,h/2)
    xyz,rgb,norm,tri=mesh
    if norm is None:norm=np.zeros_like(xyz)
    if tri is None:tri=np.empty((0,3),np.int32)
    pos,col,nrm,basis,eye=[np.ascontiguousarray(x,np.float32) for x in (xyz,rgb,norm,basis,eye)]
    tri=np.ascontiguousarray(tri,np.int32)
    assert img.dtype==np.uint8 and img.shape==(h,w,3) and img.flags.c_contiguous and img.flags.writeable
    assert pos.shape==col.shape==nrm.shape==(len(pos),3) and basis.shape==(3,3) and eye.shape==(3,)
    assert tri.shape==(len(tri),3) and z.shape==(h,w) and z.dtype==np.float32 and z.flags.c_contiguous
    ptr=lambda x:x.ctypes.data_as(C.c_void_p)
    lib().surface_view(ptr(img),ptr(z),w,h,ptr(pos),ptr(col),ptr(nrm),len(pos),ptr(tri),len(tri),ptr(basis),ptr(eye),*map(float,lens),light,radius,wire,alpha,float(cull))
    return z

def project(xyz,pose,lens):
    eye,rot=pose
    q=(xyz-eye)@rot.T
    return q[:,:2]/np.maximum(.001,q[:,2:])*[lens[0],-lens[1]]+lens[2:]

def shade_cloud(p,n,kind='front'):
    if kind=='front':
        col=np.array([194.,228.,222.])+np.clip((p[:,2]+.33)*6,-1,1)[:,None]*np.array([48.,-8.,-52.])
    else:
        t=np.clip((p[:,1]-.1)*.95,-1,1)
        col=np.array([101.,188.,217.])+t[:,None]*np.array([62.,24.,12.])
    return col.astype('float32')
