"""Reader for local DepthStage/1 captures. All camera timestamps are host seconds."""
import json, os, subprocess, shutil, math
from collections import defaultdict
from pathlib import Path
import numpy as np
import cv2 as cv
from scipy.spatial.transform import Rotation,Slerp
cv.setNumThreads(3)
def near(times, target):
    r=np.clip(np.searchsorted(times,target),0,len(times)-1)
    l=np.maximum(r-1,0)
    return np.where(abs(times[l]-target)<abs(times[r]-target),l,r)
def turned(a,angle):
    return np.ascontiguousarray(np.rot90(a,-(angle//90)%4)) if angle else a
def pinhole(row,angle,scale=1.):
    w,h=row['w'],row['h']
    f,g,x,y=row['K']
    if angle==90: f,g,x,y=g,f,h-y,x
    elif angle==180: x,y=w-x,h-y
    elif angle==270:f,g,x,y=g,f,y,w-x
    return np.array([f,g,x,y],float)*scale
def axis(angle,front):
    # After a 90° clockwise display rotation, an upright landscape sensor
    # has become a portrait pinhole. Core Motion is always in phone axes.
    C=np.diag([-1.,-1.,1.]) if front else np.diag([1.,-1.,-1.])
    return C @ Rotation.from_euler('z',90-angle,degrees=True).as_matrix()
def Kmat(k):
    fx,fy,cx,cy=k
    return np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]],float)
def normalized(xy,k):
    return (xy-k[2:])/k[:2]
class Take:
    def __init__(self,folder):
        self.folder=Path(folder)
        self.meta=json.loads((self.folder/'take.json').read_text())
        if self.meta.get('format') not in ('DepthStage/1','RoomTake/1'):raise ValueError('Select a DepthStage folder, with take.json and both depth streams.')
        self.e=defaultdict(list)
        with (self.folder/'events.jsonl').open() as log:
            for row in log:
                a=json.loads(row);self.e[a['kind']].append(a)
        self.t0=self.meta['t0']
        self.t={k:np.array([r['t'] for r in v])-self.t0 for k,v in self.e.items()}
        self.fps=self.meta['targetFPS']
        self.n=len(self.e['front'])
        for k in ['front','rear','TrueDepth','LiDAR','motion']:
            if len(self.e[k])<2 or not np.all(np.diff(self.t[k])>0):raise ValueError('No usable '+k+' stream. Check the sensor report.')
        self.rot={k:self.meta[k]['rotateCW'] for k in ('front','rear')}
        self.rot.update(TrueDepth=self.rot['front'],LiDAR=self.rot['rear'])
        self.native={}
        for name in ('TrueDepth','LiDAR'):
            raw=np.memmap(self.folder/(name+'.f16'),dtype='<f2',mode='r')
            self.native[name]=raw
            offset=0
            for r in self.e[name]:
                if r['offset']!=offset:raise ValueError('Non-contiguous '+name+' samples.')
                offset+=2*r['w']*r['h']
            if offset!=raw.nbytes:raise ValueError('Incomplete '+name+' transfer.')
        self.fdepth=near(self.t['TrueDepth'],self.t['front'])
        self.rdepth=near(self.t['LiDAR'],self.t['rear'])
        self.back=near(self.t['LiDAR'],self.t['front'])
        self.k={}
        for name in ('front','rear','TrueDepth','LiDAR'):
            lens='front' if name in ('front','TrueDepth') else 'rear'
            base=self.meta[lens]['fov']
            a=[]
            for r in self.e[name]:
                if not r.get('K'):
                    f=r['w']*.5/np.tan(np.deg2rad(base/2))
                    r['K']=[f,f,r['w']*.5,r['h']*.5]
                a.append(pinhole(r,self.rot[name]))
            self.k[name]=np.array(a)
        # Z-up IMU orientation to a gravity-level camera world, +x right,
        # +y down and +z in the horizontal direction of the first selfie.
        m=np.array([x['v'] for x in self.e['motion']])
        self.motion=m
        self.quat=Rotation.from_quat(m[:,:4])
        self.attitude=Slerp(self.t['motion'],self.quat)
        aim=self.quat[0].apply([0.,0.,1.]);aim[2]=0
        if np.linalg.norm(aim)<1.e-5:aim=np.array([0.,1.,0.])
        aim/=np.linalg.norm(aim)
        down=np.array([0.,0.,-1.])
        self.world=np.vstack((np.cross(down,aim),down,aim))
    def camera(self,k,ts=None):
        if ts is None:ts=self.t[k]
        return self.world@self.attitude(np.clip(ts,self.t['motion'][0],self.t['motion'][-1])).as_matrix()@axis(self.rot[k],k=='front')
    def z(self,k,j,orient=True):
        r=self.e[k][j]
        idx=r['offset']//2
        depth=self.native[k][idx:idx+r['w']*r['h']].reshape((r['h'],r['w'])).astype('float32')
        depth[~np.isfinite(depth)|(depth<.02)|(depth>20)]=0
        return turned(depth,self.rot[k]) if orient else depth
    def size(self,k='front'):
        v=self.e[k][0]
        wh=v['w'],v['h']
        return wh[::-1] if self.rot[k] in (90,270) else wh
    def frames(self,name='front',scale=1.,gray=False):
        video=cv.VideoCapture(str(self.folder/(name+'.mov')),cv.CAP_FFMPEG)
        if not video.isOpened():raise OSError('Cannot decode '+name+'.mov')
        video.set(cv.CAP_PROP_ORIENTATION_AUTO,0)
        count=int(video.get(cv.CAP_PROP_FRAME_COUNT))
        if count and count!=len(self.t[name]):raise ValueError(f'{name} movie has {count} frames, but there are {len(self.t[name])} indexed timestamps.')
        try:
            for j in range(len(self.t[name])):
                ok,frame=video.read()
                if not ok:raise ValueError('Missing frame '+str(j)+' in '+name)
                if gray:frame=cv.cvtColor(frame,cv.COLOR_BGR2GRAY)
                if scale!=1:frame=cv.resize(frame,None,fx=scale,fy=scale,interpolation=cv.INTER_AREA)
                yield turned(frame,self.rot[name])
        finally:video.release()
    def sample_frames(self,indices,name='front'):
        picks=set(indices)
        for i,frame in enumerate(self.frames(name)):
            if i in picks: yield i,frame
            if i>=max(picks): break
    def timeline(self):
        """Nearest captured image for every output tick. Preserve sync on drops."""
        pts=np.array([r['pts'] for r in self.e['front']])
        if not np.all(np.diff(pts)>0):raise ValueError('Invalid movie timestamps.')
        length=int(round((pts[-1]-pts[0])*self.fps))+1
        if length>self.n*2:raise ValueError('More than half of the front frames are missing.')
        return near(pts,np.arange(length)/self.fps+pts[0])
    def timing(self):
        def check(video,dep,nn):
            dt=np.abs(self.t[video]-self.t[dep][nn])*1000
            return dict(medianMS=float(np.median(dt)),maxMS=float(np.max(dt)),overHalfFrame=int(sum(dt>500/self.fps)))
        return dict(front=check('front','TrueDepth',self.fdepth),rear=check('rear','LiDAR',self.rdepth),samples={k:len(v) for k,v in self.e.items()})

class Movie:
    def __init__(self,filename,wh,take,crf=16,audio=True,preset='fast',fps=None,frames=None):
        self.filename=Path(filename);self.filename.parent.mkdir(exist_ok=True,parents=True)
        self.tmp=self.filename.with_name('.'+self.filename.stem+'.writing.mp4')
        self.shape=(wh[1],wh[0],3)
        self.n=0;self.expected=frames or take.n
        # Keep sound in sync through dropped camera frames. Only standard
        # exports use this map. A custom-rate writer is fed explicit frames.
        self.repeats=np.ones(self.expected,dtype=int) if frames or fps else np.bincount(take.timeline(),minlength=take.n)
        self.written=0
        rate=fps or take.fps
        ff=shutil.which('ffmpeg') or '/opt/homebrew/bin/ffmpeg'
        args=[ff,'-hide_banner','-loglevel','error','-nostdin','-y','-f','rawvideo','-pixel_format','bgr24','-video_size',f'{wh[0]}x{wh[1]}','-framerate',str(rate),'-i','pipe:0']
        if audio:args+=['-i',str(take.folder/'front.mov'),'-map','0:v:0','-map','1:a:0?','-c:a','copy']
        else:args+=['-an']
        args+=['-map_metadata','-1','-map_chapters','-1','-vf','scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709','-c:v','libx264','-preset',preset,'-threads','4','-crf',str(crf),'-color_primaries','bt709','-color_trc','bt709','-colorspace','bt709','-color_range','tv','-movflags','+faststart',str(self.tmp)]
        self.proc=subprocess.Popen(args,stdin=subprocess.PIPE)
    def add(self,bgr):
        assert bgr.shape==self.shape and bgr.dtype==np.uint8
        data=np.ascontiguousarray(bgr).data
        for _ in range(self.repeats[self.n]):
            self.proc.stdin.write(data)
            self.written+=1
        self.n+=1
    def __enter__(self):return self
    def __exit__(self,typ,exc,tb):
        try:
            self.proc.stdin.close()
        except BrokenPipeError:
            pass
        code=self.proc.wait()
        if typ is not None:
            self.tmp.unlink(missing_ok=True)
            return False
        if code!=0 or self.n!=self.expected or self.written!=self.repeats.sum():
            self.tmp.unlink(missing_ok=True)
            raise ValueError(f'Encoding failed for {self.filename} ({self.n}/{self.expected}, status {code})')
        self.tmp.replace(self.filename)
