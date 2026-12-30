"""Local metric reconstruction of DepthStage captures.

TrueDepth is dynamic. Build one discontinuity-aware surface per exposure.
The rear room is static where observed. Fuse rectified LiDAR keyframes in a
sparse TSDF, with an explicit map-to-camera pose at each sensor timestamp.
No rear RGB is exported. All geometry has metre units, with +Y up, -Z forward.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS','3')
import sys, json, argparse, time, tempfile
from pathlib import Path
import numpy as np
import cv2 as cv
from scipy.spatial.transform import Rotation, Slerp
from scipy.interpolate import CubicSpline
from streams import Take,near
from calibration import Lens

GL=np.diag([1.,-1.,-1.])
def prepared(z,maximum,minimum=.1,noise=.009):
    valid=(z>=minimum)&(z<=maximum)&np.isfinite(z)
    z=np.where(valid,z,0.).astype(np.float32)
    med=cv.medianBlur(z,3)
    ok=valid&((med==0)|(abs(med-z)<.022+.018*z))
    z=cv.bilateralFilter(z,5,noise,1.5)
    z[~ok]=0
    return z

def face_geometry(a,i,im,limit=.65,alpha=None,rectify=True,depth=None):
    import open3d as o3d
    j=a.fdepth[i];z=prepared(a.z('TrueDepth',j),limit) if depth is None else depth.copy()
    h,w=z.shape
    if alpha is not None:
        coverage=cv.resize(alpha,(w,h),interpolation=cv.INTER_AREA)
        z[coverage<110]=0
    lens=Lens(a,'TrueDepth')
    k=a.k['TrueDepth'][j]
    y,x=np.nonzero(z>0)
    if len(y)<80:raise ValueError(f'No close surface at frame {i}')
    xy=np.stack([x+.5,y+.5],axis=-1)
    uv=(lens.correct(xy) if rectify else xy)
    xyz=np.column_stack([(uv-k[2:])/k[:2],np.ones(len(x))])*z[y,x,None]
    # For every 2 x 2 cell choose the shorter valid diagonal. Do not connect
    # silhouettes, fingertips or background across an infrared shadow.
    ids=np.full_like(z,-1,dtype=np.int32)
    ids[y,x]=np.arange(len(x))
    tl,tr,bl,br=[u.ravel() for u in (ids[:-1,:-1],ids[:-1,1:],ids[1:,:-1],ids[1:,1:])]
    def gap(i0,i1):
        return np.where((i0>=0)&(i1>=0),abs(xyz[i0,2]-xyz[i1,2]),np.inf)
    main=gap(tl,br)<=gap(bl,tr)
    faces=np.vstack([np.column_stack((tl[main],br[main],tr[main])),np.column_stack((tl[main],bl[main],br[main])),
                     np.column_stack((tl[~main],bl[~main],tr[~main])),np.column_stack((tr[~main],bl[~main],br[~main]))])
    faces=faces[(faces>=0).all(1)]
    depths=xyz[faces,2]
    # Scale the threshold to both range and native angular resolution.
    good=np.ptp(depths,axis=1)<(.0035+np.mean(depths,axis=1)*.019)
    faces=faces[good]
    rgb=cv.cvtColor(cv.resize(im,(w,h),interpolation=cv.INTER_AREA),cv.COLOR_BGR2RGB)
    mesh=o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(xyz@GL),o3d.utility.Vector3iVector(faces.astype('int32')))
    mesh.vertex_colors=o3d.utility.Vector3dVector(rgb[y,x].astype(float)/255)
    return tidy(mesh,85)

def tidy(mesh,min_faces=100):
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    label,count,area=mesh.cluster_connected_triangles()
    if len(count):
        remove=np.asarray(count)[np.asarray(label)]<min(min_faces,max(count))
        mesh.remove_triangles_by_mask(remove)
    mesh.remove_unreferenced_vertices()
    if len(mesh.triangles)==0:raise ValueError('No connected surface could be recovered.')
    mesh.compute_vertex_normals()
    return mesh

def save_usdz(dst,xyz,tri,normals,color_linear):
    from pxr import Usd,UsdGeom,UsdUtils,Vt,Sdf,Gf,UsdShade
    # Package a binary USD mesh with no texture or filesystem dependencies.
    with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
        usdc=Path(tmp)/'surface.usdc'
        stage=Usd.Stage.CreateNew(str(usdc.resolve()))
        UsdGeom.SetStageUpAxis(stage,UsdGeom.Tokens.y)
        UsdGeom.SetStageMetersPerUnit(stage,1.)
        root=UsdGeom.Xform.Define(stage,'/DepthStage')
        stage.SetDefaultPrim(root.GetPrim())
        surf=UsdGeom.Mesh.Define(stage,'/DepthStage/Scan')
        surf.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(xyz,dtype=np.float32)))
        surf.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(tri),3,np.int32)))
        surf.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.ascontiguousarray(tri.ravel(),dtype=np.int32)))
        surf.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(normals,dtype=np.float32)))
        surf.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        surf.CreateSubdivisionSchemeAttr('none')
        surf.CreateDoubleSidedAttr(True)
        surf.CreateExtentAttr([Gf.Vec3f(*map(float,xyz.min(axis=0))),Gf.Vec3f(*map(float,xyz.max(axis=0)))])
        prim=surf.CreateDisplayColorPrimvar(UsdGeom.Tokens.vertex)
        prim.Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(color_linear,dtype=np.float32)))
        mat=UsdShade.Material.Define(stage,'/DepthStage/Surface')
        reader=UsdShade.Shader.Define(stage,'/DepthStage/Surface/Albedo')
        reader.CreateIdAttr('UsdPrimvarReader_float3')
        reader.CreateInput('varname',Sdf.ValueTypeNames.String).Set('displayColor')
        sh=UsdShade.Shader.Define(stage,'/DepthStage/Surface/Material')
        sh.CreateIdAttr('UsdPreviewSurface')
        sh.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(.88)
        sh.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).ConnectToSource(reader.ConnectableAPI(),'result')
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(),'surface')
        UsdShade.MaterialBindingAPI.Apply(surf.GetPrim()).Bind(mat)
        stage.GetRootLayer().Save()
        if not UsdUtils.CreateNewUsdzPackage(Sdf.AssetPath(str(usdc.resolve())),str(dst.resolve())):
            raise IOError('Unable to package '+dst.name)

def save_model(mesh,dest,file,usdz=True,ply=True,center=True):
    import trimesh,open3d as o3d
    dest=Path(dest);dest.mkdir(parents=True,exist_ok=True)
    xyz=np.asarray(mesh.vertices).copy()
    offset=(xyz.min(axis=0)+xyz.max(axis=0))/2 if center else np.zeros(3)
    xyz-=offset
    tri=np.asarray(mesh.triangles)
    col=np.clip(np.asarray(mesh.vertex_colors),0.,1.)
    if not len(col):col=np.full_like(xyz,.72)
    normals=np.asarray(mesh.vertex_normals)
    linear=np.where(col<=.04045,col/12.92,((col+.055)/1.055)**2.4)
    colors=np.rint(np.clip(linear,0,1)*255.).astype('uint8')
    m=trimesh.Trimesh(vertices=xyz,faces=tri,vertex_colors=colors,vertex_normals=normals,process=False)
    # The captured surface is open, so make it visible when viewed from behind.
    def sides(document):
        document.setdefault('materials',[]).append({'name':'Diffuse','doubleSided':True,'pbrMetallicRoughness':{'metallicFactor':0,'roughnessFactor':.85}})
        for part in document['meshes']:
            for prim in part['primitives']:prim['material']=len(document['materials'])-1
    out=dest/(file+'.glb')
    out.write_bytes(trimesh.exchange.gltf.export_glb(m,tree_postprocessor=sides,include_normals=True))
    if ply:
        if not o3d.io.write_triangle_mesh(str(dest/(file+'.ply')),mesh):raise IOError('Could not write mesh')
    if usdz:save_usdz(dest/(file+'.usdz'),xyz,tri,normals,linear)
    loaded=trimesh.load(out,force='mesh',process=False)
    if len(loaded.faces)!=len(tri) or not np.isfinite(loaded.vertices).all():raise ValueError('Invalid GLB export')
    return dict(vertices=len(xyz),triangles=len(tri),spanMetres=np.ptp(xyz,axis=0).round(5).tolist(),centreShift=offset.round(6).tolist())

def single_person(a,dest,index,limit=.65,work=None):
    from surface_filter import temporal_depth
    image,depth,weight=temporal_depth(a,index,limit)
    mpath=Path(work)/'alpha'/f'{index:06d}.png' if work else None
    m=cv.imread(str(mpath),0) if mpath and mpath.is_file() else None
    mesh=face_geometry(a,index,image,limit,m,depth=depth)
    report=save_model(mesh,dest,'TrueDepth')
    report.update(frame=index,time=float(a.t['front'][index]),depthIndex=int(a.fdepth[index]),maximumMetres=limit,
                  description='One visible surface, denoised with up to five registered exposures on each side. Original RGB vertex colors. Unseen areas have no geometry.')
    (Path(dest)/'TrueDepth.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report,flush=True)
    return mesh
