"""Parallax-corrected panoramic rooms. All lengths are in metres.

Positions are in the gravity-aligned selfie world. Each room has a set of
survey estimates for its walls, floor and ceiling. This is a textured proxy
for a photographed location. No imagery from the rear movie is used here.
"""
from pathlib import Path
import math
import numpy as np
import cv2 as cv
from scipy.spatial.transform import Rotation
from scipy.interpolate import CubicSpline

ROOMS=Path(__file__).resolve().parents[1]/'Rooms'
# centre yaw, angular alignment of local walls, distance from the projector
# to the left/top/near planes and the right/bottom/far planes
ROOM_DATA={
    'Atelier':(-110.,-36.,(3.1,2.35,4.1),(3.05,1.48,2.45)),
    'Loft':(-7.,54.,(3.15,1.68,4.4),(3.9,1.37,2.04)),
    'Office':(75.,-55.,(3.65,1.56,3.05),(3.15,1.44,2.35)),
}
def yaw(angle):
    return Rotation.from_euler('y',angle,degrees=True).as_matrix().astype(np.float32)
def grid(w,h,detail):
    # Sample through pixel centres, also when using the coarser UV grid.
    cols=int(math.ceil(w/detail));rows=int(math.ceil(h/detail))
    x=(np.arange(cols,dtype=np.float32)+.5)*w/cols
    y=(np.arange(rows,dtype=np.float32)+.5)*h/rows
    return np.meshgrid(x,y)
def matrix_field(r,v):
    return tuple(row[0]*v[0]+row[1]*v[1]+row[2]*v[2] for row in r)
def project(d,o,lo,hi):
    """Analytic intersection with the inside walls of the set."""
    distances=[]
    for i,r in enumerate(d):
        distances.append(np.where(r>0,hi[i]-o[i],o[i]-lo[i])/np.maximum(abs(r),1e-7))
    t=np.minimum(np.minimum(*distances[:2]),distances[2])
    return [o[i]+t*r for i,r in enumerate(d)]
def room_uv(p,north):
    x,y,z=p
    angle=np.arctan2(x,z)
    centre=angle[angle.shape[0]//2,angle.shape[1]//2]
    angle+=np.where(angle-centre<-np.pi,2*np.pi,np.where(angle-centre>np.pi,-2*np.pi,0.)).astype(np.float32)
    return ((.5+north/360)+angle/(2*np.pi),.5+np.arctan2(y,np.hypot(x,z))/np.pi)
class PathCamera:
    def __init__(self,a,solution):
        self.a=a
        self.R,self.T,self.K,self.t=[solution[k] for k in ['R','T','K','t']]
        self.velocity=CubicSpline(self.t,self.T,axis=0)(self.t,1)
        # ω in the local camera basis, in rad/s.
        rel=Rotation.from_matrix(np.swapaxes(self.R[:-1],1,2)@self.R[1:]).as_rotvec()/np.diff(self.t)[:,None]
        self.speed=.5*(np.vstack((rel[:1],rel))+np.vstack((rel,rel[-1:])))
        self.sensorRotation=a.rot['front']
        self.w,self.h=a.size()
        self.shutter=np.array([min(r.get('exposure',.5/a.fps),1./a.fps) for r in a.e['front']])
    def relative(self,ang,lo,hi):
        T=self.T@ang.T
        # Keep camera inside the set for larger walks. Scale the room instead
        # of clipping any component of its measured path.
        factor=max(1.,float(np.max((T.max(0)+.35)/hi)),float(np.max((T.min(0)-.35)/lo)))
        return T.astype('float32'),factor
class Stage:
    def __init__(self,cam,room,heading=None,blur=6.,preview=False,readout=.010):
        self.cam=cam
        ang,self.north,l,h=ROOM_DATA[room]
        self.heading=ang if heading is None else heading
        self.room=room
        self.angle=yaw(self.heading-self.north)
        self.lo=-np.array(l,np.float32);self.hi=np.array(h,np.float32)
        self.T,self.scale=cam.relative(self.angle,self.lo,self.hi)
        self.lo*=self.scale;self.hi*=self.scale
        self.R=self.angle@cam.R.astype('float32')
        self.velocity=(cam.velocity@self.angle.T).astype(np.float32)
        self.blur=blur
        self.readout=readout
        self.preview=preview
        self.im=cv.imread(str(ROOMS/(room+'.jpg')),cv.IMREAD_REDUCED_COLOR_4 if preview else cv.IMREAD_REDUCED_COLOR_2)
        if self.im is None:raise FileNotFoundError(room+'.jpg')
        self.H,self.W=self.im.shape[:2]
        self.grids={}
    def rays(self,i,wh):
        if wh not in self.grids:
            self.grids[wh]=grid(*wh,5)
        xx,yy=self.grids[wh]
        w,h=self.cam.w,self.cam.h
        k=self.cam.K[i].astype('float32')
        u,v=(xx*(w/wh[0])-k[2])/k[0],(yy*(h/wh[1])-k[3])/k[1]
        phase={0:yy/wh[1],90:1-xx/wh[0],180:1-yy/wh[1],270:xx/wh[0]}[self.cam.sensorRotation]-.5
        return (u,v,1.),phase*self.readout
    def sample(self,i,ray,time):
        sx,sy,sz=self.cam.speed[i].astype('float32')
        # First-order rolling readout and exposure. A centre exposure uses
        # the full solved rotation. The residual is ω × ray times seconds.
        x,y,z=ray
        d=matrix_field(self.R[i],(x+time*(sy-sz*y),y+time*(sz*x-sx),z+time*(sx*y-sy*x)))
        o=[p+s*time for p,s in zip(self.T[i],self.velocity[i])]
        return project(d,o,self.lo,self.hi)
    def render(self,i,wh=None):
        wh=wh or (self.cam.w,self.cam.h)
        # Half-resolution gathering is above the optical cutoff of the
        # defocused set. Camera motion is integrated across the shutter.
        ratio=min(1.,780./min(wh)) if self.blur>2 else 1.
        rw,rh=max(2,round(wh[0]*ratio)),max(2,round(wh[1]*ratio))
        ray,base=self.rays(i,(rw,rh))
        exposure=self.cam.shutter[i]
        arc=np.linalg.norm(self.cam.speed[i])+np.linalg.norm(self.velocity[i])/2.6
        length=arc*exposure*self.cam.K[i,0]*(rw/self.cam.w)
        sigma=self.blur*min(rw,rh)/1080
        n=1 if self.preview else min(21,max(1,int(math.ceil(length/max(4,1.8*sigma)))))
        # Gather several shutter samples on the smaller sensor, using the
        # smooth grid of lens coordinates without wrapping longitude first.
        out=None
        for j in range(n):
            off=np.float32(exposure*((j+.5)/n-.5))
            p=self.sample(i,ray,base+off)
            u,v=room_uv(p,self.north)
            mu=cv.resize((u*self.W-.5).astype(np.float32),(rw,rh),interpolation=cv.INTER_CUBIC)
            mv=cv.resize(np.clip(v*self.H-.5,0,self.H-1).astype(np.float32),(rw,rh),interpolation=cv.INTER_CUBIC)
            c=cv.remap(self.im,mu,mv,cv.INTER_LINEAR,borderMode=cv.BORDER_WRAP)
            if n==1:out=c
            elif j==0:out=c.astype(np.uint16)
            else:cv.add(out,c,out,dtype=cv.CV_16U)
        if n>1:out=cv.convertScaleAbs(out,alpha=1/n)
        if sigma>.35:
            out=cv.GaussianBlur(out,(0,0),sigma)
        if (rw,rh)!=wh:out=cv.resize(out,wh,interpolation=cv.INTER_LINEAR)
        return out
