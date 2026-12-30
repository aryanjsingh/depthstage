"""Independent selfie check for a rear-only DepthStage solve.

For each reliable 2D background point use the earlier TrueDepth sample and
predict its next position from the rear pose. Measure in native selfie pixels
against forward/backward-validated image tracks. Excludes matte and face.
"""
from pathlib import Path
import sys, json, cv2 as cv, numpy as np
from streams import Take,normalized
from solve import pixel_depth
from scipy.spatial.transform import Rotation

def front_features(a,work,offset=5):
    work=Path(work)
    sol=np.load(work/'camera.npz')
    R,T,K=[sol[k] for k in ('R','T','K')]
    points={}
    front_wall=[]
    w,h=a.size()
    scale=min(1.,1152/max(a.size()))
    opts=dict(winSize=(21,21),maxLevel=4,criteria=(cv.TERM_CRITERIA_EPS|cv.TERM_CRITERIA_COUNT,25,.012),minEigThreshold=.00004)
    ring={}
    for j,img in enumerate(a.frames('front',scale=scale,gray=True)):
        idx=a.fdepth[j]
        mask=cv.imread(str(work/'alpha'/f'{j:06}.png'),0)
        if mask is None:raise FileNotFoundError('Missing alpha')
        mask=cv.resize(mask,(img.shape[1],img.shape[0]),interpolation=cv.INTER_AREA)
        clear=cv.dilate(mask,cv.getStructuringElement(cv.MORPH_ELLIPSE,(31,31)))<10
        img=cv.GaussianBlur(img,(3,3),.6)
        z=a.z('TrueDepth',idx)
        if j%7==0:
            q=cv.resize(mask,z.shape[::-1],interpolation=cv.INTER_AREA)
            yy,xx=np.nonzero((q<=1)&(z>.63)&(z<3.8))
            xx=xx[::70];yy=yy[::70]
            uv=normalized(np.stack([xx,yy],axis=1),a.k['TrueDepth'][idx])
            p=(np.c_[uv,np.ones(len(uv))]*z[yy,xx,None])@R[j].T+T[j]
            front_wall.append(p)
        i=j-offset
        if i>=0:
            prev,keep=ring.pop(i)
            sel=cv.goodFeaturesToTrack(prev,400,.0025,11,mask=keep.astype('uint8'),blockSize=7)
            if sel is not None and len(sel)>2:
                p1=sel[:,0]
                p2,status,err=cv.calcOpticalFlowPyrLK(prev,img,p1[:,None],None,**opts)
                p3,s2,e2=cv.calcOpticalFlowPyrLK(img,prev,p2,None,**opts)
                p2=p2[:,0];p3=p3[:,0]
                x,y=np.rint(p2).astype(int).T
                ok=(status[:,0]!=0)&(s2[:,0]!=0)&(np.linalg.norm(p3-p1,axis=1)<.68)&(err[:,0]<18)
                ok&=(x>=12)&(x<img.shape[1]-12)&(y>=12)&(y<img.shape[0]-12)
                ok&=clear[y.clip(0,img.shape[0]-1),x.clip(0,img.shape[1]-1)]
                idx0=a.fdepth[i]
                rays=normalized(p1/scale,K[i])
                d,good=pixel_depth(a.z('TrueDepth',idx0),rays,a.k['TrueDepth'][idx0])
                d2,good2=pixel_depth(z,normalized(p2/scale,K[j]),a.k['TrueDepth'][idx])
                ok&=good&good2&(d>.60)&(d2>.60)&(d<4)&(d2<4)
                if np.any(ok):
                    points[j]=np.column_stack((p1[ok]/scale,p2[ok]/scale,d[ok],d2[ok],err[ok,0]))
        ring[j]=(img,clear)
        if j%120==0:print('Checking front image',j,flush=True)
    if not points:raise ValueError('No repeatable background features in the front camera.')
    rows=np.vstack([np.c_[np.full(len(row),j-offset),np.full(len(row),j),row] for j,row in points.items()])
    np.savez_compressed(work/'selfie-matches.npz',pairs=rows,surfaces=np.vstack(front_wall))

def calculate(rows,R,T,K):
    i,j=rows[:,:2].astype('int32').T
    p=(rows[:,2:4]-K[i,2:])/K[i,:2]
    rays=np.column_stack((p,np.ones(len(p))))*rows[:,6:7]
    x=R[i]@rays[:,:,None]
    r2=R[j].transpose(0,2,1)
    pR=(r2@x)[:,:,0]
    p6=pR+(r2@(T[i]-T[j])[:,:,None])[:,:,0]
    def proj(X):return X[:,:2]/np.maximum(X[:,2:],.10)*K[j,:2]+K[j,2:]
    return proj(pR),proj(p6)
def stats(rows,R,T,K):
    pR,p6=calculate(rows,R,T,K)
    m=np.linalg.norm(rows[:,4:6]-p6,axis=1)
    r=np.linalg.norm(rows[:,4:6]-pR,axis=1)
    raw=np.linalg.norm(rows[:,4:6]-rows[:,2:4],axis=1)
    def describe(x):
        return dict(zip(['median','p90','p95'],np.percentile(x,[50,90,95]).round(3).tolist()))
    return dict(tracks=len(rows),spanFrames=int(rows[0,1]-rows[0,0]),coveredFrames=len(np.unique(rows[:,1])),
                observedDisplacementPx=describe(raw),rotationOnlyPx=describe(r),rearSolvePx=describe(m))

def report(a,work):
    with np.load(work/'camera.npz') as data:R,T,K=[data[k] for k in ('R','T','K')]
    with np.load(work/'selfie-matches.npz') as data:rows=data['pairs']
    result=stats(rows,R,T,K)
    print(result,flush=True)
    (work/'independent-check.json').write_text(json.dumps(result,indent=2)+'\n')
    return result

if __name__=='__main__':
    a=Take(sys.argv[1]);work=Path(sys.argv[2])
    front_features(a,work)
    report(a,work)
