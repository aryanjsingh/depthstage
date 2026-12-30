"""Space/time filters for *visible* TrueDepth surface samples.

Never interpolate across an uncovered depth pixel, invent a back side or
assume a face and a gesturing hand are one rigid object.
"""
import numpy as np
import cv2 as cv

def normalized(z,w,sigma):
    def blur(a):return cv.GaussianBlur(a,(0,0),sigma,borderType=cv.BORDER_REPLICATE)
    return blur(w*z)/np.maximum(blur(w),1e-6)

def valid_regions(z,limit):
    # Reject flying pixels surrounded by depths on other surfaces. Keep
    # supported sloped surfaces and all sound IR samples inside each region.
    med=cv.medianBlur(z,5)
    err=abs(z-med)
    in_range=(z>.10)&(z<limit)
    good=in_range&(err<.015+z*.034)
    neighbours=cv.boxFilter(good.astype('float32'),-1,(3,3))
    return good&(neighbours>.41)

def depth_patch(z,good,scale=1.):
    # Split at large range jumps to keep a raised hand separate from a face.
    # Use robust reweighting against a local, normalized depth estimate.
    w=good.astype(np.float32)
    mean=normalized(z,w,2.2*scale)
    for sigma in [3.6*scale,4.6*scale]:
        width=.009+.012*z
        weights=w/(1+((z-mean)/width)**4)
        mean=normalized(z,weights,sigma)
    limit=.010+.022*z
    q=np.clip(mean,z-limit,z+limit)
    # Don't blur an actual range discontinuity. Restrict smoothing to the
    # near layer where one surface occludes the other.
    edge=(cv.dilate(z,np.ones((9,9),np.uint8))-cv.erode(np.where(good,z,10.),np.ones((9,9),np.uint8)))>.061
    smaller=normalized(z,w,1.4*scale)
    q=np.where(edge,np.clip(smaller,z-.005,z+.005),q)
    return np.where(good,q,0).astype('float32')

def temporal_depth(take,idx,limit=.65,radius=5):
    """Warp neighbouring depth samples onto this exposure.

    With local inverse-consistency tests, subtract low-frequency axial
    motion, then average only samples that agree in depth. Keep the true
    centre frame for any disocclusion. Precision is range dependent.
    """
    j=take.fdepth[idx]
    z=take.z('TrueDepth',j)
    h,w=z.shape
    z=np.where((z>.10)&(z<limit),z,0.).astype(np.float32)
    valid=valid_regions(z,limit)
    ids=list(range(max(idx-radius,0),min(take.n,idx+radius+1)))
    images={};orig=None
    for k,b in take.sample_frames(ids):
        if k==idx:orig=b
        images[k]=cv.cvtColor(cv.resize(b,(w,h),interpolation=cv.INTER_AREA),cv.COLOR_BGR2GRAY)
    if orig is None:raise ValueError('No frame at requested time')
    dis=cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)
    dis.setFinestScale(0)
    dis.setGradientDescentIterations(18)
    dis.setVariationalRefinementIterations(3)
    y,x=np.mgrid[:h,:w].astype(np.float32)
    accum=z.copy();mass=np.ones_like(z)
    for k in ids:
        if k==idx:continue
        nb=take.fdepth[k]
        if abs(take.t['front'][k]-take.t['TrueDepth'][nb])>.5/take.fps:continue
        q=take.z('TrueDepth',nb)
        good=valid_regions(q,limit)
        uv=dis.calc(images[idx],images[k],None)
        vu=dis.calc(images[k],images[idx],None)
        u,v=x+uv[:,:,0],y+uv[:,:,1]
        def warp(im,mode=cv.INTER_LINEAR):
            return cv.remap(im,u,v,mode,borderMode=cv.BORDER_CONSTANT,borderValue=0)
        fb=np.linalg.norm(uv+warp(vu),axis=2)
        z2=warp(q)
        corr=valid&(warp(good.astype('float32'))>.995)&(fb<1.35)&(abs(z2-z)<.055)
        # Smooth only the change in axial distance, not the surface itself.
        weight=corr.astype(np.float32)
        dz=z2-z
        low=normalized(dz,weight,12.)
        weight/=1+((dz-low)/.011)**4
        low=normalized(dz,weight,13.)
        residual=dz-low
        conf=weight/(1.+(residual/.012)**2)/(1.+(fb/.85)**2)
        accum+=conf*(z+residual)
        mass+=conf
    fused=accum/mass
    good=(valid&(abs(fused-normalized(fused,valid.astype('float32'),3.2))<.021))
    return orig,depth_patch(fused,good,min(h,w)/360),mass

def spatial_depth(z,limit=.65):
    z=np.where((z>.1)&(z<limit),z,0).astype('float32')
    valid=valid_regions(z,limit)
    return depth_patch(z,valid,min(z.shape)/360)
