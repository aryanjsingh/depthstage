"""Constrain a handheld 6-DoF path using repeated views and inertial motion.

The scene is static only on the rear side. Revisit factors use the rear RGB-D
stream. Selfie background tracks can therefore validate the solution without
being used as position observations. Every position, including intervals
when depth is missing, is connected by a time-scaled acceleration prior.
"""
import json,time,sys,argparse
from pathlib import Path
import cv2 as cv
import numpy as np
from scipy import sparse
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation
from streams import Take,axis,near
from calibration import Lens
from loop_closure import place_pairs
import solve

def local_edges(a,cam,observations,cache=None):
    if cache and Path(cache).is_file():
        with np.load(cache) as v:
            if np.array_equal(v['R'],cam['backR']):return v['local']
    R=cam['backR'];rows=[]
    with np.load(observations) as data:
        for name in data.files:
            i,j=map(int,name.split('_'))
            d,err,s=solve.match_delta(data[name].astype(float),R[i],R[j])
            if not np.isfinite(d).all() or np.linalg.norm(d)>.12*(j-i) or s<5 or err>.025:continue
            conf=(min(s/45,1.)**.65)/(1+(err/.0045)**2)
            rows.append([i,j,*d,conf,s,err*a.k['rear'][i,0]])
    local=np.asarray(rows,dtype=float).reshape((-1,8))
    if cache:np.savez_compressed(cache,R=R,local=local)
    return local

def relocalizations(feats,R,lens_strength=1.):
    def points(obs,r):
        uv=obs[:,:2]+lens_strength*(obs[:,3:5]-obs[:,:2])
        return np.column_stack([uv,np.ones(len(uv))])@r.T*obs[:,2:3]
    out=[]
    for i,j,q in feats:
        if j-i<7:continue
        x=points(q[:,:5],R[i]);y=points(q[:,5:],R[j])
        delta=x-y
        mid=np.median(delta,axis=0)
        err=np.linalg.norm(delta-mid,axis=1)
        spread=np.median(err)
        if spread>.05 or np.linalg.norm(mid)>.081*(j-i):continue
        wt=1/(1+(err/max(.018,1.5*spread))**2)
        d=np.average(delta,weights=wt,axis=0)
        out.append([i,j,*d,min(1.,(len(q)/35)**.5)/(1.+(spread/.03)**2),len(q),spread])
    return np.array(out,dtype=float).reshape((-1,8))

def incidence(n,rows):
    a=np.arange(len(rows))
    return sparse.csr_matrix((np.tile([-1.,1.],len(a)),(a.repeat(2),rows[:,:2].astype(int).ravel())),shape=(len(a),n))

def acceleration(a,cam):
    motion=a.motion
    time=a.t['rear'];size=len(time)
    u=a.t['motion']
    query=time+float(cam['delta'])
    G=a.world@a.quat.as_matrix()
    measured=-9.80665*(G@motion[:,10:13,None])[:,:,0]
    # The second difference of position is a triangularly filtered
    # acceleration. Integrate the actual samples, including frame gaps.
    integral=CubicSpline(u,measured,axis=0).antiderivative(2)
    left,right=np.diff(time)[:-1],np.diff(time)[1:]
    factor=2./(left+right)
    D=sparse.diags([factor/left,-factor*(1./left+1./right),factor/right],[0,1,2],shape=(size-2,size),format='csr')
    forces=D@integral(query.clip(u[0]-.015,u[-1]+.015))
    body=cam['backR']@axis(a.rot['rear'],False).T
    arm=(D@body.reshape((size,9))).reshape((-1,3,3))
    bias=body[1:-1]
    speed=np.interp(query[1:-1],u,np.linalg.norm(motion[:,7:10],axis=1))
    return D,forces,arm,bias,speed

def optimize(a,cam,local,loops,imu_sigma=.32,loop_sigma=.023,vis_sigma=.0019):
    t=a.t['rear'];n=len(t)
    l,j=local[:,0].astype(int),local[:,1].astype(int)
    m,k=loops[:,0].astype(int),loops[:,1].astype(int)
    D,accel,arm,bias,speed=acceleration(a,cam)
    # Solve the optical centre jointly with a small centre-to-IMU offset,
    # accelerometer bias and gravity bias. These are fitted nuisance
    # parameters, never reported as Apple factory sensor calibration.
    eye=sparse.eye(3,format='csr')
    def visual_block(edges):
        base=sparse.kron(incidence(n,edges),eye,format='csr')
        return sparse.hstack([base,sparse.csr_matrix((base.shape[0],9))],format='csr')
    prior=sparse.hstack([sparse.kron(D,eye,format='csr'),-sparse.csr_matrix(arm.reshape((-1,3))),
                         -sparse.csr_matrix(bias.reshape((-1,3))),-sparse.vstack([eye]*(n-2))],format='csr')
    gauge=sparse.csr_matrix((np.ones(12),(np.arange(12),np.r_[0:3,3*n:3*n+9])),shape=(12,n*3+9))
    M=sparse.vstack([visual_block(local),visual_block(loops),prior,gauge],format='csr')
    y=np.vstack([local[:,2:5],loops[:,2:5],accel,np.zeros((4,3))])
    # Long-baseline point matches can share systematic calibration error.
    # Cap their contribution per keyframe to avoid bias in repeated views.
    support=np.bincount(np.r_[m,k],minlength=n)
    quality=loops[:,5]/np.maximum(1.,(support[m]+support[k])/24.)
    sdLocal=vis_sigma*(1+.21*(j-l-1))/np.sqrt(np.maximum(.003,local[:,5]))
    sdLoop=loop_sigma/np.sqrt(np.maximum(quality,1e-4))
    sdInertial=imu_sigma*(1.+.12*speed+np.minimum(.8,np.linalg.norm(arm,axis=(1,2))*.006))
    sd=np.r_[sdLocal,sdLoop,sdInertial,.0001,.05,.06,.045]
    conf=np.ones(len(sd))
    for it in range(9):
        scale=(conf/sd**2).repeat(3)
        A=M.T@sparse.diags(scale)
        x=spsolve((A@M).tocsc(),A@y.ravel())
        errors=np.linalg.norm((M@x).reshape(-1,3)-y,axis=1)
        e1,e2,e3=np.split(errors,[len(local),len(local)+len(loops)])
        conf[:len(local)]=1./(1.+(e1/(.003+.00095*(j-l)))**2)
        # Wide initial gate allows large accumulated drift to be corrected
        # before rejecting ambiguous repeated texture and mirror matches.
        conf[len(local):len(local)+len(loops)]=1./(1.+(e2/max(.028,.34*.54**it))**2)
        conf[len(local)+len(loops):-4]=1./np.sqrt(1.+(e3[:-4]/(3.*sdInertial))**2)
    p=x[:-9].reshape(-1,3)
    def mm(arr):
        return np.round(np.percentile(arr,[50,90])*1000,3).tolist() if len(arr) else []
    old=cam['backT']
    diag=dict(revisitPairs=len(loops),inlierRevisits=int(sum(e2<.06)),medianAndP90Mm=dict(
        local=mm(e1),revisitBefore=mm(np.linalg.norm(old[k]-old[m]-loops[:,2:5],axis=1)),revisit=mm(e2)),
        speedP99=float(np.percentile(np.linalg.norm(np.diff(p,axis=0),axis=1)/np.diff(t),99)),
        fittedIMUToCameraM=x[-9:-6].round(6).tolist(),fittedBodyBias=x[-6:-3].round(6).tolist(),
        fittedGravityBias=x[-3:].round(6).tolist(),medianInertialError=float(np.median(e3[:-4])))
    return p,diag

def front_centers(a,cam,p,baseline=None):
    tr,tf=a.t['rear'],a.t['front']
    if 'rearToFrontMM' in a.meta:
        H=np.reshape(a.meta['rearToFrontMM'],(3,4))
        b=-H[:,:3].T@H[:,3]/1000
        if .0001<np.linalg.norm(b)<.25:
            baseline=axis(a.rot['rear'],False)@Rotation.from_euler('z',a.rot['rear'],degrees=True).as_matrix()@b
    center=CubicSpline(tr,p,axis=0)(np.clip(tf,tr[0],tr[-1]))
    if baseline is not None:
        center+=(cam['R']@axis(a.rot['front'],True).T)@baseline
    return center-center[0],p-center[0]

def refine(a,source,out,work=None,**settings):
    cv.setNumThreads(2)
    source=Path(source);out=Path(out);work=Path(work or out)
    work.mkdir(exist_ok=True,parents=True);out.mkdir(exist_ok=True,parents=True)
    cam=dict(np.load(source/'camera.npz'))
    if not np.array_equal(cam['t'],a.t['front']):raise ValueError('Camera timing differs from take')
    local=local_edges(a,cam,source/'correspondences.npz',work/'odometry.npz')
    loops=relocalizations(place_pairs(a,work,cam),cam['backR'])
    position,diagnostics=optimize(a,cam,local,loops,**settings)
    cam['T'],cam['backT']=front_centers(a,cam,position)
    cam['refinement']=np.array('rear RGB-D revisits + inertial acceleration')
    np.savez_compressed(out/'camera.npz',**cam)
    (out/'path-check.json').write_text(json.dumps(diagnostics,indent=2)+'\n')
    print(diagnostics,flush=True)
    return cam

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('take');parser.add_argument('local');parser.add_argument('out');parser.add_argument('--work')
    args=parser.parse_args()
    refine(Take(args.take),args.local,args.out,args.work)
