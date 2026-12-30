"""A local moving inspection of a DepthStage scan. Requires no rear RGB export.

The first orbit freezes a selected exposure. The side view resumes the
synchronised sensor sequence. The room view replays the recovered trajectory
at higher speed, with points and triangles from the same fused PLY. Labels
report the actual sample counts. Decorative grid lines are never added to
the scan. No invented back faces and no depth inpainting.
"""
from pathlib import Path
from functools import lru_cache
import argparse,json,time,math
import numpy as np
import cv2 as cv
from PIL import Image,ImageDraw
from scipy.spatial.transform import Rotation,Slerp
from streams import Take,Movie,near
from calibration import Lens
from reconstruct import GL
from view3d import read_mesh,viewport,look,project,orbit,shade_cloud
from sensors import depthview,font,mono
from surface_filter import spatial_depth
from room_scan import poses

W,H=1920,1080
F=30
CYAN=(146,223,252)
GOLD=(255,198,129)
WHITE=(242,245,244)
COLD=(159,177,193)
def smooth(t,start=0,end=1):
    t=max(0.,min(1.,float(t-start)/float(end-start)))
    return t*t*(3.-2.*t)
def mix(a,b,t):
    return a+(b-a)*t
def blend(a,b,t):
    if t<=0:return a
    if t>=1:return b
    return cv.addWeighted(a,1.-t,b,t,0.)

def wipe(a,b,amount,angle=.12,color=(215,238,239),width=3):
    """Soft-edged diagonal comparison, moving left to right."""
    if amount<=0:return a
    if amount>=1:return b
    h,w=a.shape[:2]
    center=amount*(w+abs(angle)*h+16)-abs(angle)*h/2-8
    x1=int(round(center+angle*h*.5));x2=int(round(center-angle*h*.5))
    buf=a.copy()
    mask=np.zeros((h,w),np.uint8)
    cv.fillConvexPoly(mask,np.int32([[-w,0],[x1,0],[x2,h],[-w,h]]),255)
    cv.copyTo(b,mask,buf)
    cv.line(buf,(x1,0),(x2,h),color[::-1],width,cv.LINE_AA)
    return buf

def backdrop(w=W,h=H):
    y,x=np.ogrid[-1.:1.:complex(h),-1.:1.:complex(w)]
    alpha=np.exp(-(x*x*.8+y*y)*1.6)
    buf=np.uint8(np.array([12,8,6])+alpha[...,None]*np.array([15,11,7]))
    return np.ascontiguousarray(buf)

def label(buf,xy,txt,size=24,ink=WHITE,kind='mono',right=False,shadow=False):
    f=mono(size) if kind=='mono' else font(size,1 if kind=='bold' else 0)
    box=f.getbbox(txt,anchor='lt')
    w,h=box[2]-box[0]+10,box[3]-box[1]+10
    x,y=xy;x=round(x-(w-5 if right else 5));y=round(y-h*.5)
    if x<0 or y<0 or x+w>buf.shape[1] or y+h>buf.shape[0]:raise ValueError((txt,(x,y,w,h)))
    row=buf[y:y+h,x:x+w]
    tile=Image.fromarray(row[:,:,::-1])
    draw=ImageDraw.Draw(tile)
    draw.text((5,5),txt,font=f,fill=ink,anchor='lt',stroke_width=int(shadow),stroke_fill=(9,12,15))
    row[:]=np.asarray(tile)[:,:,::-1]

def captions(img,index,title,aside,sub='',accent=CYAN,reverse=None):
    h,w=img.shape[:2]
    fade=183
    for ib,patch in enumerate([img[:fade],img[-fade:][::-1]]):
        k=np.linspace(0,1,fade,dtype='float32').reshape(-1,1,1)
        patch[:]=(patch*(.20+.80*(1.-(1.-k)**2))).astype(np.uint8)
    cv.line(img,(54,59),(78,59),accent[::-1],5,cv.LINE_AA)
    cv.line(img,(66,47),(66,71),accent[::-1],5,cv.LINE_AA)
    label(img,(96,59),'DepthStage',30,WHITE,'bold')
    label(img,(w-55,59),aside,23,WHITE,right=True)
    label(img,(57,h-86),'%02d'%index,23,accent)
    cv.line(img,(113,h-103),(113,h-69),(105,105,105),1,cv.LINE_AA)
    label(img,(143,h-86),title,39,WHITE,'bold')
    if sub:label(img,(144,h-41),sub,25,(191,204,215),'sans')
    if reverse:label(img,(w-54,h-73),reverse,23,accent,right=True)
    return img

def pin(pose,K,origin,R,intr,size,d=.14):
    w,h=size
    x=(np.array([0,w,w,0])-intr[2])/intr[0]
    y=(np.array([0,0,h,h])-intr[3])/intr[1]
    v=np.column_stack([x,y,np.ones(4)])*d
    pts=np.vstack([origin,origin+v@R.T])
    return project(pts,pose,K)

def frustum(dst,q,color,opacity=1.,thickness=2):
    if opacity<=.01 or not np.isfinite(q).all() or np.max(abs(q))>12000:return
    x0,y0=np.maximum(0,np.floor(q.min(0)).astype(int)-8)
    x1,y1=np.minimum(dst.shape[:2][::-1],np.ceil(q.max(0)).astype(int)+9)
    if x0>=x1 or y0>=y1:return
    patch=dst[y0:y1,x0:x1]
    tmp=patch.copy()
    q=np.int32(np.round((q-[x0,y0])*16))
    for e in q[1:]:cv.line(tmp,tuple(q[0]),tuple(e),color[::-1],thickness,cv.LINE_AA,4)
    cv.polylines(tmp,[q[1:]],True,color[::-1],thickness,cv.LINE_AA,4)
    cv.circle(tmp,tuple(q[0]),4*16,WHITE[::-1],-1,cv.LINE_AA,4)
    cv.addWeighted(tmp,opacity,patch,1-opacity,0.,dst=patch)

def guide_floor(canvas,pose,K,centre=(0.,0.,0.),size=3.5,step=.50,brightness=1.):
    p=np.asarray(centre)
    for a in np.arange(-size,size+.001,step):
        c=(np.array([34,26,20]) if abs(a)>.01 else np.array([58,48,34]))*brightness
        for x,y in (([a,0,-size],[a,0,size]),([-size,0,a],[size,0,a])):
            pt=p+np.stack([x,y])
            if np.any((pt-pose[0])@pose[1][2]<.1):continue
            line=np.int32(project(pt,pose,K)*16)
            cv.line(canvas,tuple(line[0]),tuple(line[1]),tuple(map(int,c)),1,cv.LINE_AA,4)

def fr_label(a,i):
    return f"{a.t['front'][i]:06.3f} s"

class Film:
    length=435
    def __init__(self,a,work,scans,subject='TrueDepth',room='LiDAR'):
        self.a=a
        self.bg=backdrop()
        self.cam=dict(np.load(Path(work)/'camera.npz'))
        self.face=read_mesh(Path(scans)/(subject+'.ply'))
        self.room=read_mesh(Path(scans)/(room+'.ply'))
        self.rdoc=json.loads((Path(scans)/(room+'.json')).read_text())
        self.fdoc=json.loads((Path(scans)/(subject+'.json')).read_text())
        self.f=self.fdoc['frame']
        self.limit=self.fdoc['maximumMetres']
        if not(40<=self.f<a.n-80):raise ValueError('Choose an exposure with 40 preceding and 80 subsequent images')
        self.depth_lens=Lens(a,'TrueDepth')
        self.lidar_lens=Lens(a,'LiDAR')
        self.br,self.bt=poses(a,self.cam)
        self.bK=a.k['LiDAR']
        self.fK=a.k['TrueDepth']
        self.bs=a.size('LiDAR');self.fs=a.size('TrueDepth')
        self.Ft=self.cam['T'];self.Fr=self.cam['R']
        self.center=.5*(np.min(self.face[0],axis=0)+np.max(self.face[0],axis=0))
        self.center[2]=np.quantile(self.face[0][:,2],.6)
        self.room_center=.5*(np.percentile(self.room[0],3,axis=0)+np.percentile(self.room[0],97,axis=0))
        self.room_center[1]=-.24
        self.room_c=shade_cloud(self.room[0],self.room[2],'rear')
        self.current=-1
        self.stream=a.frames()
        self.room_color=np.array([.91,1.,1.])*self.room[1]
        self.room_color=np.ascontiguousarray(self.room_color,dtype='f')
        self.duration=float(a.t['front'][-1])
    def image(self,i):
        if self.current>i:self.current=-1;self.stream=self.a.frames()
        while self.current<i:self.rgb=next(self.stream);self.current+=1
        return self.rgb
    def dual_pose(self,i):
        a=self.a
        j=int(a.back[i])
        G=GL@self.Fr[i].T
        return j,G@self.br[j],G@(self.bt[j]-self.Ft[i])
    def side(self,t):
        # Ease the frozen face out into a registered, live pair of clouds.
        a=self.a;f=self.f;i=f+max(0,t-136)
        z=a.z('TrueDepth',a.fdepth[i])
        front=self.image(i)
        if t<41:
            im=cv.resize(front,(W,H),interpolation=cv.INTER_AREA)
            return im
        m=self.face
        if t>136:
            clean=spatial_depth(z,self.limit)
            xyz,iy,ix=self.depth_lens.unproject(clean,self.fK[a.fdepth[i]])
            color=cv.resize(front,self.fs,interpolation=cv.INTER_AREA)[iy,ix,::-1].astype('f')
            m=((xyz@GL).astype('f'),color,None,None)
        p,col,n,tri=m
        q=smooth(t,43,121)
        u=smooth(t,108,160)
        az=mix(-3.,35.,q)+u*55.+7.*smooth(t,160,212)
        el=mix(1.,9.,q)+u*4.
        # Start at the captured pinhole, then compose an orbit around the
        # visible facial surface. Do not expand the back of the head.
        centre=mix(self.center,np.array([0.,-.012,.139]),u)
        d=.365+.43*q+u*1.43
        pose=orbit(centre,az,el,d)
        enter=smooth(t,41,72)
        eye=pose[0]*enter
        rot=Rotation.from_matrix(np.diag([1,1,-1])@pose[1])
        basis=np.diag([1,1,-1])@Rotation.from_rotvec(rot.as_rotvec()*enter).as_matrix()
        pose=(eye,basis)
        k0=a.k['front'][f]*np.array([W/a.size()[0],H/a.size()[1]]*2)
        k=mix(k0,np.array([2110.,2110.,W*.5,H*.506]),enter)
        k[0:2]=mix(k[0:2],np.array([2270.,2270.]),u)
        b=self.bg.copy()
        j,Rb,Tb=self.dual_pose(i)
        rear_count=0
        if t>=121:
            zr=a.z('LiDAR',j)
            xyz,iy,ix=self.lidar_lens.unproject(zr,self.bK[j],keep=(zr>.19)&(zr<4.2))
            rear_count=len(xyz)
            rotp=xyz@Rb.T+Tb
            rgb=np.array([134,209,250])-np.minimum(1,np.maximum(0.,(xyz[:,2:]-0.32)*.65))*np.array([81,83,80])
            viewport(b,pose,k,(rotp,rgb,None,None),radius=1.68,light=0.,alpha=smooth(t,121,153)*.95)
        if t<143:
            # Surface shading and the point pass are the same measured mesh.
            tex=b.copy()
            if t<84:viewport(tex,pose,k,m,light=.10)
            if t<118:
                clay=b.copy()
                viewport(clay,pose,k,(p,shade_cloud(p,n),n,tri),light=.96)
                if t<83:
                    tex=wipe(tex,clay,smooth(t,58,85))
                else:tex=clay
            if t>=86:
                pts=b.copy()
                color=np.minimum(255.,col*1.14+20.).astype('f')
                viewport(pts,pose,k,(p,color,n,tri),radius=1.18,light=.09)
                tex=wipe(tex,pts,smooth(t,88,118),angle=-.12)
            b=tex
        else:
            viewport(b,pose,k,(p,np.minimum(255.,col*1.14+20.),None,None),radius=1.21,light=0.)
        if t>=119:
            q1=pin(pose,k,np.zeros(3),GL,self.fK[a.fdepth[i]],self.fs,.154)
            q2=pin(pose,k,Tb,Rb,self.bK[j],self.bs,.19)
            frustum(b,q1,GOLD,smooth(t,119,145)*.9)
            frustum(b,q2,CYAN,smooth(t,125,151)*.9)
        if t<67:
            im=cv.resize(depthview(z,True),(W,H),interpolation=cv.INTER_LINEAR)
            b=wipe(im,b,smooth(t,40,61),angle=-.13)
        return b,i,len(p),rear_count
    def overview(self,t):
        a=self.a
        q=smooth(t,205,434)
        u=smooth(t,252,327)
        pos=orbit(self.room_center,mix(166.,239.,q),mix(16.,41.,q)-16.*smooth(t,366,434),mix(7.65,8.55,q)-1.08*smooth(t,370,434))
        k=np.array([1840.,1840.,W*.5,H*.481])
        cloud=self.bg.copy()
        guide_floor(cloud,pos,k,(self.room_center[0],np.percentile(self.room[0][:,1],.2),self.room_center[2]),size=3.0)
        p,c,n,tri=self.room
        if u<1.:
            mask=np.sum(n*(pos[0]-p),axis=1)>0
            viewport(cloud,pos,k,(p[mask],self.room_c[mask],n[mask],None),radius=1.26,light=.29)
        if u>0:
            b=self.bg.copy()
            guide_floor(b,pos,k,(self.room_center[0],np.percentile(self.room[0][:,1],.2),self.room_center[2]),size=3.)
            viewport(b,pos,k,(p,self.room_color,n,tri),light=.98,cull=True)
            b=wipe(cloud,b,u,angle=.145,width=3)
        else:b=cloud
        pct=np.clip((t-217)/182.,0,1)
        i=round(pct*(a.n-1))
        j=near(a.t['LiDAR'],a.t['front'][i])
        o=GL@self.Ft[i]
        back=GL@self.bt[j]
        route=project(self.Ft[:i+1]@GL,pos,k)
        if i>0:
            cv.polylines(b,[np.round(route*16).astype('int32')],False,(42,50,63),5,cv.LINE_AA,4)
            cv.polylines(b,[np.round(route*16).astype('int32')],False,GOLD[::-1],2,cv.LINE_AA,4)
        for origin,r,sz,ik,col,d in [(o,GL@self.Fr[i],self.fs,self.fK[a.fdepth[i]],GOLD,.33),
                                     (back,GL@self.br[j],self.bs,self.bK[j],CYAN,.445)]:
            frustum(b,pin(pos,k,origin,r,ik,sz,d),col,.94,2)
        return b,i
    def frame(self,t):
        a=self.a
        if t<=40:
            i=self.f+t-40
            img=cv.resize(self.image(i),(W,H),interpolation=cv.INTER_AREA)
            if t>=15:
                z=a.z('TrueDepth',a.fdepth[i])
                physical=cv.resize(depthview(z,True),(W,H),interpolation=cv.INTER_LINEAR)
                img=wipe(img,physical,smooth(t,15,40))
            return captions(img,1,'TrueDepth','FRONT    /    '+fr_label(a,i),
                'Selfie camera and measured depth',GOLD,'%d × %d DEPTH'%self.fs)
        if t<218:
            img,i,count,back=self.side(t)
            if t<=128:
                title='Visible surface' if t<99 else 'Measured points'
                sub='Neighboring depth maps aligned to this frame'
                return captions(img,2,title,'ORBIT    /    '+fr_label(a,self.f),sub,GOLD,f'{count:,} SAMPLES')
            else:
                j=int(a.back[i])
                dt=abs(float(a.t['TrueDepth'][a.fdepth[i]]-a.t['LiDAR'][j]))*1000
                img=captions(img,3,'LiDAR  /  TrueDepth','PAIRED VIEW    /    '+fr_label(a,i),
                    'Rear geometry in blue  ·  Front subject in camera color',CYAN,'%.1f ms BETWEEN MAPS'%dt)
                if t>204:
                    b,k=self.overview(t)
                    img=blend(img,self.overview_titles(b,k,t),smooth(t,204,217))
                return img
        b,k=self.overview(t)
        return self.overview_titles(b,k,t)
    def overview_titles(self,b,i,t):
        if t<308:
            return captions(b,4,'Camera path','6-DOF    /    '+fr_label(self.a,i),
                            'Accelerated replay of the handheld move',GOLD,'REAR RGB-D   +   MOTION')
        return captions(b,5,'Room mesh','REAR    /    '+fr_label(self.a,i),
                        'Partial scan  ·  %d LiDAR maps fused'%self.rdoc['depthMaps'],CYAN,f'{len(self.room[3]):,} TRIANGLES')

def main():
    pa=argparse.ArgumentParser(description=__doc__)
    pa.add_argument('take');pa.add_argument('work');pa.add_argument('scans');pa.add_argument('dest',type=Path)
    pa.add_argument('--subject',default='TrueDepth');pa.add_argument('--room',default='LiDAR')
    pa.add_argument('--check',action='store_true')
    args=pa.parse_args();cv.setNumThreads(2)
    a=Take(args.take);film=Film(a,args.work,args.scans,args.subject,args.room)
    args.dest.parent.mkdir(parents=True,exist_ok=True)
    if args.check:
        frames=[0,33,55,81,97,115,134,150,170,203,237,288,323,352,388,434]
        thumbs=[cv.resize(film.frame(t),(448,252),interpolation=cv.INTER_AREA) for t in frames]
        cv.imwrite(str(args.dest),np.vstack([np.hstack(thumbs[k:k+4]) for k in range(0,len(thumbs),4)]),[1,93])
        return
    start=time.monotonic()
    with Movie(args.dest,(W,H),a,crf=15,audio=False,preset='fast',fps=F,frames=film.length) as movie:
        for t in range(film.length):
            movie.add(film.frame(t))
            if t%45==0:print(t,'of',film.length,round(time.monotonic()-start,1),'s',flush=True)
if __name__=='__main__':main()
