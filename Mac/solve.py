"""Rear RGB-D odometry with a Core Motion orientation prior.

Native camera samples are matched by host time. Live LiDAR points put optical
flow into metres. Long and short baselines share one robust position solve.
No subject tracks or simulated camera moves are used.
"""
from streams import *
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import CubicSpline
import sys,time

def pixel_depth(z,xy,k):
    """Reject measurements close to a discontinuity or failed IR return."""
    uv=np.round(xy*k[:2]+k[2:]).astype('int32')
    xx,yy=uv.T
    pos=np.array([[-1,-1],[0,-1],[1,-1],[-1,0],[0,0],[1,0],[-1,1],[0,1],[1,1]])
    s=z[(yy[:,None]+pos[:,1]).clip(0,z.shape[0]-1),(xx[:,None]+pos[:,0]).clip(0,z.shape[1]-1)]
    good=(s>0).sum(axis=1)>=6
    med=np.median(s,axis=1)
    span=(np.abs(s-med[:,None])<(0.026+.025*med[:,None])).sum(axis=1)
    return med,(med>.15)&(med<8)&(span>=6)&good

def tracks(a,cache):
    cv.setNumThreads(3)
    start=time.time()
    scale=min(1.,840/max(a.size('rear')))
    rgbK=a.k['rear']*scale
    pairs={}
    recent={}
    att=a.camera('rear')
    opts=dict(winSize=(25,25),maxLevel=3,criteria=(cv.TERM_CRITERIA_EPS|cv.TERM_CRITERIA_COUNT,22,.025),minEigThreshold=2.e-5,flags=cv.OPTFLOW_USE_INITIAL_FLOW)
    skip=1
    for j,img in enumerate(a.frames('rear',scale=scale,gray=True)):
        d=a.rdepth[j]
        if abs(a.t['rear'][j]-a.t['LiDAR'][d])>0.48/a.fps:continue
        h,w=img.shape
        depth=a.z('LiDAR',d)
        img=cv.GaussianBlur(img,(3,3),0.55)
        # Local contrast makes the distant wall useful, even with foreground clutter.
        img=cv.createCLAHE(1.65,(7,10)).apply(img)
        points=cv.goodFeaturesToTrack(img,420,0.0025,11,blockSize=7)
        if points is None:points=np.zeros((0,1,2),np.float32)
        p=points.reshape(-1,2)
        rays=normalized(p,rgbK[j])
        z0,valid=pixel_depth(depth,rays,a.k['LiDAR'][d])
        v=valid&(p[:,0]>10)&(p[:,0]<w-10)&(p[:,1]>10)&(p[:,1]<h-10)
        # Key frames reduce integration drift and bridge an occasional missing map.
        ids=sorted(recent)
        use=set(ids[-1:])
        for distance,step in [(4,2),(10,3),(21,7),(42,12)]:
            if j%step==0 and ids:
                i=min(ids,key=lambda t:abs(j-t-distance))
                if i<j-1 and abs(j-i-distance)<=3:use.add(i)
        for i in sorted(use):
            old,prev,src,z=recent[i]
            if len(src)<8:continue
            rel=att[j].T@att[i]
            tr=np.column_stack([src,np.ones(len(src))])@rel.T
            valid2=tr[:,2]>.58
            guess=tr[:,:2]/np.maximum(.1,tr[:,2:])*rgbK[j,:2]+rgbK[j,2:]
            valid2&=(guess[:,0]>-30)&(guess[:,0]<w+30)&(guess[:,1]>-30)&(guess[:,1]<h+30)
            if valid2.sum()<8:continue
            pa=prev[valid2].reshape(-1,1,2).astype('float32')
            pb=guess[valid2].reshape(-1,1,2).astype('float32')
            q,a1,err=cv.calcOpticalFlowPyrLK(old,img,pa,pb,**opts)
            back,b1,err2=cv.calcOpticalFlowPyrLK(img,old,q,pa.copy(),**opts)
            x,y=q[:,0].T
            ok=(a1[:,0]>0)&(b1[:,0]>0)&(np.linalg.norm(back[:,0]-pa[:,0],axis=1)<1.35)&(err[:,0]<30)&(x>6)&(x<w-6)&(y>6)&(y<h-6)
            if ok.sum()<6:continue
            dst=normalized(q[ok,0],rgbK[j])
            zj,vj=pixel_depth(depth,dst,a.k['LiDAR'][d])
            zj[~vj]=0.
            pairs[f'{i}_{j}']=np.column_stack((src[valid2][ok],dst,z[valid2][ok],zj)).astype('float32')
        recent[j]=(img,p[v],rays[v],z0[v])
        recent={ii:vv for ii,vv in recent.items() if ii>j-46}
        if j%75==0: print('Rear tracking',j,len(pairs),'edges',round(time.time()-start,1),'s',flush=True)
    np.savez_compressed(cache,**pairs)
    return pairs
def match_delta(p,r1,r2,full=False):
    """Find camera translation in world coordinates, with the IMU attitude held fixed."""
    src=p[:,:2];dst=p[:,2:4];z=p[:,4];zj=p[:,5]
    points=np.column_stack((src,np.ones(len(p))))*z[:,None]
    A=(r2.T@r1)
    projected=points@A.T
    # A 3D point on the second ray p' satisfies (X - delta) x p' = 0.
    B=np.tile(np.eye(3)[None],(len(p),1,1))
    B[:,:2,2]=-dst
    use=zj>.1
    d=projected.copy()
    d[:,:2]-=projected[:,2:]*dst
    d[:,2]-=zj
    B[:,2,2]=np.where(use,.34,0)
    d[:,2]*=B[:,2,2]
    init=projected[use]-np.column_stack([dst[use],np.ones(sum(use))])*zj[use,None]
    v=np.median(init,axis=0) if len(init)>3 else np.zeros(3)
    std=np.clip(z*.0025+.0015,.0018,.013)
    depErr=np.where(use,np.abs(projected[:,2]-zj-v[2]),0)
    base=1/(1+(depErr/(.035+z*.045))**2)
    # Limit the influence of dense features on a single nearby surface.
    base*=np.clip(1.1/(z+.45),.45,1.5)
    for it in range(5):
        err=np.linalg.norm((B@v-d)[:,:2],axis=1)/std
        scale=np.clip(np.median(err)*1.6,.6,4.8)
        w=base/(1+(err/scale)**2)
        eq=np.einsum('ijk,ijm,i->km',B,B,w)
        rhs=np.einsum('ijk,ij,i->k',B,d,w)
        v=np.linalg.solve(eq+np.eye(3)*1.e-6,rhs)
    pred=projected-v
    px=np.linalg.norm(pred[:,:2]/np.maximum(pred[:,2:],.1)-dst,axis=1)
    inliers=px<.006
    return r2@v,np.median(px),int(inliers.sum())
def load_pairs(data):
    return [(int(name.split('_')[0]),int(name.split('_')[1]),np.asarray(p,dtype=float)) for name,p in data.items()]
def offset(a,pairs):
    """Estimate a small residual timing offset between image exposure and attitude."""
    ss=[(i,j,p) for i,j,p in pairs if 3<=j-i<=11 and len(p)>28]
    if len(ss)<10:return 0.
    ss=ss[::max(1,len(ss)//55)][:75]
    def loss(delta):
        m=a.camera('rear',a.t['rear']+delta)
        residual=[match_delta(p,m[i],m[j])[1] for i,j,p in ss]
        return np.mean(np.minimum(residual,.015))
    tests=np.arange(-.04,.045,.005)
    scores=np.array([loss(dt) for dt in tests])
    best=int(np.argmin(scores))
    print('Motion offsets (ms) and robust angular error (mrad)',np.round(np.stack((tests*1000,scores*1000)),2),flush=True)
    if best in [0,len(tests)-1] or np.ptp(scores) <.00005:return 0.
    a1,a2,a3=scores[best-1:best+2]
    return float(tests[best]+.0025*(a1-a3)/max(a1-2*a2+a3,1.e-10))
def positions(count,edges,prior=None,fps=30):
    if len(edges)<count//5:raise RuntimeError('Too few reliable rear observations. Try a textured, evenly lit room and a slower turn.')
    fi=np.array([a[0] for a in edges]);fj=np.array([a[1] for a in edges])
    n=len(fi)
    M=sparse.csr_matrix((np.tile([-1.,1.],n),(np.repeat(np.arange(n),2),np.column_stack((fi,fj)).ravel())),shape=(n,count))
    D=sparse.diags([np.ones(count-2),-2*np.ones(count-2),np.ones(count-2)],[0,1,2],shape=(count-2,count),format='csr')
    V=sparse.diags([-np.ones(count-1),np.ones(count-1)],[0,1],shape=(count-1,count),format='csr')
    ref=np.array([a[2] for a in edges])
    quality=np.array([a[3] for a in edges])
    conf=quality.copy()
    reg=4.*(D.T@D)+.007*(V.T@V)
    reg=reg+sparse.diags(np.r_[1000.,np.zeros(count-1)])
    smooth=D.T@(prior*4.) if prior is not None else np.zeros((count,3))
    for _ in range(6):
        At=M.T@sparse.diags(conf)
        loc=spsolve((At@M+reg).tocsc(),At@ref+smooth)
        resid=np.linalg.norm(M@loc-ref,axis=1)
        conf=quality/(1+(resid/(.004+.0018*(fj-fi)))**2)
    print('Graph edges',len(edges),'median fit in mm',round(float(np.median(resid)*1000),2))
    return loc,resid
def solve(a,work):
    work=Path(work);work.mkdir(parents=True,exist_ok=True)
    cache=work/'correspondences.npz'
    if cache.exists():
        with np.load(cache) as d:pairs=load_pairs(d)
    else:pairs=load_pairs(tracks(a,cache))
    delta=offset(a,pairs)
    tr=a.t['rear'];tf=a.t['front']
    Rb=a.camera('rear',tr+delta)
    Rf=a.camera('front',tf+delta)
    edges=[];quality=[]
    for i,j,p in pairs:
        v,error,m=match_delta(p,Rb[i],Rb[j])
        if not np.isfinite(v).all() or np.linalg.norm(v)>.12*(j-i) or m<5 or error>.025:continue
        confidence=(min(m/45,1.0)**.65)/(1+(error/.0045)**2)
        quality.append([i,j,m,error*a.k['rear'][i,0],confidence])
        edges.append((i,j,v,confidence))
    # In our camera world down is positive. Gravity is +Y at rest.
    # A moving accelerometer reports apparent force (free fall = zero
    # total). Negate userAcceleration for kinematic acceleration. Only a
    # local derivative prior is used, never free double integration.
    orient=a.world@a.quat.as_matrix()
    acc=np.einsum('nij,nj->ni',orient,a.motion[:,10:13])*(-9.80665)
    acc=gaussian_filter1d(acc,2,axis=0)
    interp=np.stack([np.interp(tr[1:-1]+delta,a.t['motion'],v) for v in acc.T],axis=1)/a.fps**2
    pos,resid=positions(len(tr),edges,prior=interp*.75,fps=a.fps)
    # The same rigid device carries both cameras. Only use a baseline when
    # Apple actually returned physical inter-camera factory calibration.
    center=CubicSpline(tr,pos,axis=0)(np.clip(tf,tr[0],tr[-1]))
    if 'rearToFrontMM' in a.meta:
        H=np.reshape(a.meta['rearToFrontMM'],(3,4))
        baseline=-H[:,:3].T@H[:,3]/1000
        if .0001<np.linalg.norm(baseline)<.25:
            center+=a.camera('rear',tf+delta)@Rotation.from_euler('z',a.rot['rear'],degrees=True).as_matrix()@baseline
    center-=center[0]
    print('Residual IMU offset',round(delta*1000,2),'ms')
    print('Median pair reprojection residual',round(float(np.median(np.array(quality)[:,3])),2),'pixels')
    print('Position, m',np.round(center[::30],3))
    np.savez_compressed(work/'camera.npz',R=Rf,T=center,K=a.k['front'],t=tf,backR=Rb,backT=pos,delta=delta,edges=np.array(quality),residual=resid)
    return Rf,center
if __name__=='__main__':solve(Take(sys.argv[1]),sys.argv[2])
