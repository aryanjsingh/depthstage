"""Apple AVDepthData pixel geometry in the display orientation.

Sensor maps align with the *distorted* YUV images. Convert individual pixel
centres to ideal rays with the inverse table. Rectifying an image requires
the opposite map, sampling the distorted input on each ideal output ray.
Depth values are optical-axis metres. Zero always means no measurement.
"""
import base64
import numpy as np
import cv2 as cv

DEPTH_OF={'front':'TrueDepth','rear':'LiDAR','TrueDepth':'TrueDepth','LiDAR':'LiDAR'}

class Lens:
    def __init__(self,take,name):
        key=DEPTH_OF[name]
        info=take.meta.get(key+'Calibration',{})
        angle=take.rot[key]
        w,h=info.get('size',(1.,1.))
        cx,cy=info.get('center',(w/2,h/2))
        if angle==90:w,h,cx,cy=h,w,h-cy,cx
        elif angle==180:cx,cy=w-cx,h-cy
        elif angle==270:w,h,cx,cy=h,w,cy,w-cx
        self.reference=np.array([w,h],np.float64)
        self.center=np.array([cx,cy],np.float64)
        self.max_radius=np.linalg.norm(np.maximum(self.center,self.reference-self.center))
        self.size=np.array(take.size(name))
        def table(name):
            lut=np.frombuffer(base64.b64decode(info.get(name,'')),dtype='<f4')
            if not np.isfinite(lut).all() or np.max(abs(lut),initial=0.)>.5:raise ValueError('Damaged calibration data')
            return lut
        self.forward=table('distortion')
        self.inverse=table('inverseDistortion')
        self.calibrated=bool(len(self.inverse) and len(self.forward))
        self.maps={}
    def correct(self,xy,wh=None,to_ideal=True):
        """Distorted pixel positions to ideal pixels, or the reverse."""
        wh=self.size if wh is None else np.asarray(wh)
        table=self.inverse if to_ideal else self.forward
        xy=np.asarray(xy)
        if not len(table):return xy
        c=self.center*wh/self.reference
        v=xy-c
        r=np.hypot(v[...,0]*self.reference[0]/wh[0],v[...,1]*self.reference[1]/wh[1])
        m=np.interp(r*(len(table)-1)/self.max_radius,np.arange(len(table)),table)
        return xy+v*m[...,None]
    def remap(self,im,rectify=True,linear=False):
        wh=im.shape[:2][::-1]
        key=wh,rectify
        if key not in self.maps:
            xx,yy=np.meshgrid(np.arange(wh[0],dtype=np.float32)+.5,np.arange(wh[1],dtype=np.float32)+.5)
            uv=self.correct(np.dstack((xx,yy)),wh,to_ideal=not rectify)
            self.maps[key]=np.ascontiguousarray(uv-.5,dtype='float32')
        return cv.remap(im,self.maps[key],None,cv.INTER_LINEAR if linear else cv.INTER_NEAREST,
                        borderMode=cv.BORDER_REPLICATE if linear else cv.BORDER_CONSTANT)
    def directions(self,uv,k,wh=None):
        return (self.correct(uv,wh)-k[2:])/k[:2]
    def unproject(self,depth,k,keep=None,step=1):
        if keep is None:keep=depth>0
        y,x=np.nonzero(keep[::step,::step] & (depth[::step,::step]>0))
        y*=step;x*=step
        uv=self.directions(np.stack([x+.5,y+.5],axis=-1),k,depth.shape[::-1])
        xyz=np.column_stack([uv,np.ones(len(uv))])*depth[y,x,None]
        return xyz.astype(np.float32),y,x
    def project(self,xyz,k,wh=None):
        norm=xyz[...,0:2]/np.maximum(xyz[...,2:3],.001)
        return self.correct(norm*k[:2]+k[2:],wh,to_ideal=False)
