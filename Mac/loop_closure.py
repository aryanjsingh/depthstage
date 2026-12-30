"""Post-process the local RGB-D trajectory. Recognise revisited static surfaces
by appearance, test their spacing in metres, and jointly solve for camera
translations using calibrated image rays and a handheld inertial prior.
"""
from pathlib import Path
import sys,time
import numpy as np
import cv2 as cv
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy import sparse
from scipy.sparse.linalg import spsolve
from streams import Take,near,axis
from calibration import Lens

def keyframes(a,camera,name='rear',interval=13):
    ts=a.t[name]
    dep='TrueDepth' if name=='front' else 'LiDAR'
    nearest=near(a.t[dep],ts)
    angular=np.r_[0,Rotation.from_matrix(camera[:-1].transpose(0,2,1)@camera[1:]).magnitude()]
    # Keep more frames on quick turns. Ignore a map held beyond half a frame.
    ids=[];i=0
    while i<len(ts):
        j=min(i+int(max(3,interval/max(1.,angular[i]/.025))),len(ts))
        cand=np.arange(i,j)
        cand=cand[abs(ts[cand]-a.t[dep][nearest[cand]])<.49/a.fps]
        if len(cand):
            k=cand[np.argmin(.9*angular[cand]+.012*abs(cand-(i+j-1)/2))]
            ids.append(int(k))
        i=j
    return ids

def features(a,ids,name='rear',width=820):
    begin=time.monotonic()
    sift=cv.SIFT_create(nfeatures=750,contrastThreshold=.019,edgeThreshold=11)
    src='LiDAR' if name=='rear' else 'TrueDepth'
    lookup=a.rdepth if name=='rear' else a.fdepth
    L=Lens(a,name)
    scale=min(1.,width/max(a.size(name)))
    dst={}
    for i,im in enumerate(a.frames(name,scale,True)):
        if i not in ids:continue
        z=a.z(src,lookup[i])
        zmin,zmax=(.83,4.) if name=='front' else (.245,4.1)
        mask=(z>zmin)&(z<zmax)&(cv.dilate(z,None)-cv.erode(z,None)<.037+.032*z)
        mask=cv.resize(mask.astype('uint8'),im.shape[::-1],interpolation=cv.INTER_NEAREST)
        g=cv.createCLAHE(1.7,(8,8)).apply(im)
        points,desc=sift.detectAndCompute(g,mask)
        if desc is None or len(points)<8:continue
        uv=(np.array([p.pt for p in points])+.5)*np.array(a.size(name))/im.shape[::-1]
        k=a.k[name][i]
        rays=(uv-k[2:])/k[:2]
        kd=a.k[src][lookup[i]]
        x,y=np.int32(np.floor(rays*kd[:2]+kd[2:])).T
        good=(x>=0)&(x<z.shape[1])&(y>=0)&(y<z.shape[0])
        v=z[y.clip(0,z.shape[0]-1),x.clip(0,z.shape[1]-1)]
        good&=(v>=zmin)&(v<=zmax)
        # RootSIFT normalisation, retained only for this local solve.
        desc=np.sqrt(desc/(np.sum(desc,axis=1,keepdims=True)+1e-6))
        data=np.column_stack([rays,v,L.directions(uv,k)])
        dst[i]=(data[good],desc[good])
        if len(dst)%50==0:print(name,'keyframes',len(dst),round(time.monotonic()-begin,1),'s',flush=True)
    return dst

def place_pairs(a,work,camera,name='rear',interval=13):
    """Mutual descriptors and a metric consensus reject repetitive curtains."""
    R=camera['backR' if name=='rear' else 'R']
    target=Path(work)/('revisits-'+name+'.npz')
    if target.is_file():
        with np.load(target) as f:return [(int(k.split('_')[0]),int(k.split('_')[1]),f[k]) for k in f.files]
    ids=keyframes(a,R,name,interval)
    feats=features(a,ids,name)
    matches={}
    matcher=cv.BFMatcher(cv.NORM_L2)
    nAll=0;start=time.monotonic()
    for idx,(i,(fi,di)) in enumerate(feats.items()):
        if len(di)<8:continue
        for j,(fj,dj) in feats.items():
            if j<=i or len(dj)<8:continue
            elapsed=j-i
            if (R[i,:,2]@R[j,:,2])<.48:continue
            if elapsed>90 and (idx%2 and i>5) and (j%3):continue
            nAll+=1
            forward=matcher.knnMatch(di,dj,k=2)
            mm=[m for m,n in forward if m.distance<.75*n.distance and m.distance<.56]
            if len(mm)<7:continue
            i1,i2=np.asarray([(m.queryIdx,m.trainIdx) for m in mm]).T
            # Demand a unique target as well as a low ratio.
            _,sel,counts=np.unique(i2,return_index=True,return_counts=True)
            sel=sel[counts==1]
            if len(sel)<7:continue
            u,v=fi[i1[sel]],fj[i2[sel]]
            def rays(z):return np.column_stack([z[:,3:5],np.ones(len(z))])*z[:,2:3]
            dif=rays(u)@R[i].T-rays(v)@R[j].T
            nbr=cKDTree(dif).query_ball_point(dif,.055,return_length=True)
            m=np.argmax(nbr)
            if nbr[m]<6:continue
            med=np.median(dif[np.linalg.norm(dif-dif[m],axis=1)<.055],axis=0)
            sel=np.linalg.norm(dif-med,axis=1)<.075
            if sel.sum()<6 or sel.mean()<.19:continue
            if np.linalg.norm(np.ptp(u[sel,:2],axis=0))<.125:continue
            matches[f'{i}_{j}']=np.column_stack([u[sel],v[sel]]).astype('float32')
        if idx%30==0:print('Checking revisits',name,idx,'/',len(feats),len(matches),nAll,round(time.monotonic()-start,1),'s',flush=True)
    target.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(target,**matches)
    return [(int(k.split('_')[0]),int(k.split('_')[1]),v) for k,v in matches.items()]

if __name__=='__main__':
    a=Take(sys.argv[1]);cam=dict(np.load(sys.argv[2]));work=Path(sys.argv[3])
    cv.setNumThreads(2)
    for name in (sys.argv[4:] or ['rear']):
        m=place_pairs(a,work,cam,name)
        print(name,len(m),sum(len(q) for i,j,q in m),flush=True)
