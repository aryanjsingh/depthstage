"""Build and check a partial, metric, rear-room model from a dual-sensor take.

Every new LiDAR measurement is evaluated at its own hardware timestamp. No
RGB is used as surface colour. Exclude a subset of depth maps from TSDF fusion
for a consistency check. Their underlying video and inertial measurements may
also have contributed to the camera path, so this is not a ground-truth test.
"""
from pathlib import Path
import argparse,json,time
import numpy as np
import cv2 as cv
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation,Slerp
from streams import Take,near,Kmat
from calibration import Lens
from reconstruct import GL,prepared,save_model,tidy

def poses(a,camera):
    tr,tl=a.t['rear'],a.t['LiDAR']
    tq=tl.clip(min=tr[0],max=tr[-1])
    if len(camera['backR'])!=len(tr):raise ValueError('Camera file and rear stream have different lengths')
    r=Slerp(tr,Rotation.from_matrix(camera['backR']))(tq).as_matrix()
    p=CubicSpline(tr,camera['backT'],axis=0)(tq)
    return r,p

def camera_view(r,p):
    return GL@p,np.diag([1.,-1.,1.])@r.T@GL

def map_depth(a,i,lens,far=4.2,rectify=True,clean=True):
    z=a.z('LiDAR',i)
    if clean:
        z=prepared(z,far,.20,.020)
        # No quads across a missing return or a strong occluding edge.
        span=cv.dilate(z,None)-cv.erode(z,None)
        z[span>.11+.075*z]=0
    else:
        z[(z<.2)|(z>far)]=0
    if rectify:z=lens.remap(z)
    return z

def select(a,r,p,start=0,end=1.e6,stride=5):
    tt=a.t['LiDAR']
    j=near(a.t['rear'],tt)
    ok=(abs(tt-a.t['rear'][j])<.50/a.fps)&(tt>=start)&(tt<=end)
    rotating=np.linalg.norm(Rotation.from_matrix(r[:-1].transpose(0,2,1)@r[1:]).as_rotvec(),axis=1)/np.diff(tt)
    speed=np.maximum(np.r_[rotating[0],rotating],np.r_[rotating,rotating[-1]])
    # Hold back regularly spaced maps. Prefer slow exposures within each
    # local block while still sampling more often during a fast sweep.
    test=np.arange(2,len(tt),19)
    test=test[ok[test]]
    ok[test]=False
    used=[]
    i=0
    while i<len(tt):
        length=max(1,int(np.round(stride/max(1.,speed[i]/.72))))
        ids=np.flatnonzero(ok[i:i+length])+i
        if len(ids):
            score=speed[ids]+.06*abs(ids-i-.5*(length-1))
            idx=int(ids[np.argmin(score)])
            if speed[idx]<3.8:used.append(idx)
        i+=length
    if not used:raise ValueError('No matched, usable LiDAR exposures in this interval')
    return used,test

def fuse(a,camera,voxel=.016,far=4.2,start=0,end=1e6,stride=5,rectify=True,threshold=250):
    import open3d as o3d
    t0=time.monotonic()
    r,p=poses(a,camera)
    lens=Lens(a,'LiDAR')
    # Use the tensor implementation so each voxel has an explicit weight.
    # The legacy ScalableTSDFVolume on some arm64 builds returns an empty
    # surface even for a constant depth plane. Test the actual fusion path.
    core,geom=o3d.core,o3d.t.geometry
    tsdf=geom.VoxelBlockGrid(attr_names=('tsdf','weight'),attr_dtypes=(core.float32,core.float32),
        attr_channels=((1,),(1,)),voxel_size=voxel,block_resolution=8,block_count=12000,
        device=core.Device('CPU:0'))
    w,h=a.size('LiDAR')
    ids,test=select(a,r,p,start,end,stride)
    used=[]
    for i in ids:
        z=map_depth(a,i,lens,far,rectify)
        if np.count_nonzero(z)<.13*w*h:continue
        depth=geom.Image(core.Tensor(np.ascontiguousarray(z,np.float32),dtype=core.float32))
        k=a.k['LiDAR'][i].copy()
        k[2:]-=.5
        intr=core.Tensor(Kmat(k),dtype=core.float64)
        mat=np.eye(4)
        mat[:3,:3]=r[i].T
        mat[:3,3]=-r[i].T@p[i]
        ext=core.Tensor(mat,dtype=core.float64)
        blocks=tsdf.compute_unique_block_coordinates(depth,intr,ext,1.,far,3.5)
        tsdf.integrate(blocks,depth,intr,ext,1.,far,3.5)
        used.append(int(i))
        if len(used)%100==0:print('Fused',len(used),'of',len(ids),round(time.monotonic()-t0,1),'s',flush=True)
    mesh=tsdf.extract_triangle_mesh(weight_threshold=1.5 if len(used)>10 else .5).to_legacy()
    del tsdf
    mesh.rotate(GL,center=np.zeros(3))
    mesh=tidy(mesh,threshold)
    # Taubin smoothing reduces voxel quantisation with little volume loss.
    mesh=mesh.filter_smooth_taubin(number_of_iterations=3)
    mesh.compute_vertex_normals()
    xyz,n=np.asarray(mesh.vertices),np.asarray(mesh.vertex_normals)
    t=np.clip((xyz[:,1]-.1)*.7,-1.,1.)[:,None]
    color=np.array([.64,.79,.81])+np.array([.18,.07,.03])*t
    mesh.vertex_colors=o3d.utility.Vector3dVector(np.clip(color,0.,1.))
    print('Surface',len(xyz),len(mesh.triangles),round(time.monotonic()-t0,1),'s',flush=True)
    return mesh,used,test,r,p

def check(a,mesh,test,r,p,far,rectify):
    from view3d import viewport
    lens=Lens(a,'LiDAR')
    m=[np.ascontiguousarray(x,dtype=d) for x,d in zip((mesh.vertices,mesh.vertex_colors,mesh.vertex_normals,mesh.triangles),('f','f','f','i'))]
    rows=[];allerr=[];total=0
    for i in test:
        measured=map_depth(a,i,lens,far,rectify,clean=False)
        img=np.zeros((*measured.shape,3),np.uint8)
        pred=viewport(img,camera_view(r[i],p[i]),a.k['LiDAR'][i],m,light=0.)
        valid=measured>0
        n=valid.sum()
        err=np.abs(pred-measured)[valid&(pred<1e4)]
        total+=n
        if not len(err):continue
        allerr.append(err)
        rows.append([int(i),round(float(a.t['LiDAR'][i]),3),round(len(err)/max(1,int(n)),4),*np.percentile(err*1000,[50,90]).round(2).tolist()])
    if not allerr:raise RuntimeError('Model did not project into any holdout frame.')
    err=np.concatenate(allerr)
    metric=dict(maps=len(rows),pixels=len(err),coverage=round(len(err)/int(total),5),
        medianMm=round(float(np.median(err)*1000),2),p90Mm=round(float(np.percentile(err,90)*1000),2),
        within5cm=round(float(np.mean(err<.05)),4))
    print('Fusion consistency',metric,flush=True)
    metric['fields']=['depthIndex','seconds','coverage','medianMm','p90Mm']
    metric['perMap']=rows
    return metric

def room(a,camera,dest,preview=False,**kwargs):
    import open3d as o3d
    dest=Path(dest);dest.mkdir(exist_ok=True,parents=True)
    mesh,used,test,r,p=fuse(a,camera,**kwargs)
    metrics=check(a,mesh,test,r,p,kwargs.get('far',4.2),kwargs.get('rectify',True))
    if preview:
        if not o3d.io.write_triangle_mesh(str(dest/'LiDAR.ply'),mesh):raise ValueError('PLY write failed')
        out=dict(vertices=len(mesh.vertices),triangles=len(mesh.triangles))
    else:
        out=save_model(mesh,dest,'LiDAR')
    out.update(depthMaps=len(used),available=len(a.t['LiDAR']),options=kwargs,integratedDepthIndices=used,consistency=metrics,
        description='Partial static surfaces in metres, fused from the rear LiDAR. Preview colours show height. No rear RGB is included. No exterior, unseen walls or backs of surfaces are filled in.',
        consistencyNote='Rendered mesh depth versus valid rear depths omitted from fusion. Camera pose estimation can still use those timestamps. Agreement is not a measurement of absolute accuracy.')
    (dest/'LiDAR.json').write_text(json.dumps(out,indent=2)+'\n')
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('take',type=Path);p.add_argument('camera',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--start',type=float,default=0.);p.add_argument('--end',type=float)
    p.add_argument('--stride',type=int,default=5);p.add_argument('--voxel',type=float,default=.016)
    p.add_argument('--far',type=float,default=4.2);p.add_argument('--threshold',type=int,default=250)
    p.add_argument('--preview',action='store_true');p.add_argument('--no-rectify',action='store_true')
    opts=p.parse_args()
    a=Take(opts.take)
    with np.load(opts.camera) as f:
        room(a,dict(f),opts.out,preview=opts.preview,start=opts.start,end=float(a.t['LiDAR'][-1]) if opts.end is None else opts.end,stride=opts.stride,voxel=opts.voxel,far=opts.far,rectify=not opts.no_rectify,threshold=opts.threshold)
