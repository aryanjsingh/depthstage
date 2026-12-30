"""A local review movie. Never includes rear RGB."""
from streams import *
from PIL import Image,ImageDraw,ImageFont
import sys,time
from functools import lru_cache
@lru_cache(None)
def font(size,weight=0):
    return ImageFont.truetype('/System/Library/Fonts/HelveticaNeue.ttc',size=size,index=weight)
@lru_cache(None)
def mono(size):
    return ImageFont.truetype('/System/Library/Fonts/SFNSMono.ttf',size=size)
def palette(rows):
    scale=np.linspace(0,1,256)
    return np.stack([np.interp(scale,[r[0] for r in rows],[r[j] for r in rows]) for j in [3,2,1]],axis=1).astype('uint8')
frontlut=palette([(0,15,21,32),(.25,25,66,84),(.58,41,137,141),(.8,93,219,178),(1,236,254,166)])
backlut=palette([(0,11,19,36),(.2,36,48,88),(.48,86,93,169),(.75,96,176,222),(1,192,248,246)])
def depthview(z,front):
    if front:
        level=np.interp(z,[.15,.28,.38,.55,.82,1.4,2],[1,.9,.79,.60,.32,.12,0])
    else:level=np.clip((3.2-z)/3.05,0,1)
    col=(frontlut if front else backlut)[(level*255).astype('uint8')]
    col[z==0]=[10,10,9]
    return col
def template(w,h,cols,cell,top,height,labels,eyebrow):
    b=Image.new('RGB',(w,h),(13,15,17));d=ImageDraw.Draw(b)
    d.ellipse((33,33,46,46),fill='#c7f992')
    d.text((58,39),'DepthStage',font=font(25,1),fill='#f6f6f2',anchor='lm')
    d.line((196,26,196,51),fill='#44484c',width=2)
    d.text((218,40),eyebrow,font=font(22,10),fill='#aab2b8',anchor='lm')
    for i,x in enumerate(cols):
        title,side,color=labels[i]
        d.text((x,top+height+30),title,font=font(23,10),fill=color,anchor='lm')
        d.text((x+cell,top+height+31),side,font=mono(16),fill='#a9adb5',anchor='rm')
    d.line((34,h-59,w-34,h-59),fill='#373f43',width=1)
    return np.asarray(b)[:,:,::-1].copy()
def base(a,after=False):
    aw,ah=a.size()
    cell,hh=(468,832) if ah>aw else (544,306)
    cols=[34,34+cell+18,34+(cell+18)*2]
    w=cols[-1]+cell+34;top=79;h=top+hh+135
    labels=[('Camera','FRONT','#f1f2ee'),('TrueDepth','FRONT  /  m','#bff299'),('LiDAR','REAR  /  m','#8dd3fb')]
    if after:labels=[('Camera','ORIGINAL','#f1f2ee'),('Foreground','MATTE','#bff299'),('Virtual set','FINAL','#f1f2ee')]
    b=template(w,h,cols,cell,top,hh,labels,'Sensor check' if not after else 'Composite')
    return b,cols,cell,top,hh
def render(a,out):
    bg,cols,cell,top,hh=base(a);h,w=bg.shape[:2]
    angles=Rotation.from_matrix(a.camera('front')).as_euler('YXZ',degrees=True)
    label=np.array(a.e['motion'][0]['v'])
    freq=round(1/np.median(np.diff(a.t['motion'])))
    k=near(a.t['motion'],a.t['front'])
    started=time.time()
    with Movie(out,(w,h),a,crf=18,preset='veryfast') as writer:
        for i,frame in enumerate(a.frames()):
            canvas=bg.copy()
            fz=a.z('TrueDepth',a.fdepth[i])
            rz=a.z('LiDAR',a.back[i])
            for x,b in zip(cols,[frame,depthview(fz,True),depthview(rz,False)]):
                canvas[top:top+hh,x:x+cell]=cv.resize(b,(cell,hh),interpolation=cv.INTER_AREA if b.shape[1]>cell else cv.INTER_LINEAR)
            def label(text,x,y,align='lm',color='#cdd4d9'):
                width=round(len(text)*13.2)+28
                crop=Image.new('RGB',(width,38),(13,15,17));d=ImageDraw.Draw(crop)
                d.text((0 if align=='lm' else width-1,18),text,font=mono(18),fill=color,anchor=align)
                if align=='rm':x-=width
                canvas[y-19:y+19,x:x+width]=np.array(crop)[:,:,::-1]
            label('00:%02d:%02d  /  %d FPS'%(i//a.fps,i%a.fps,a.fps),w-34,39,'rm')
            label('IMU   %d Hz     YAW %+.1f°    PITCH %+.1f°    ROLL %+.1f°'%(freq,*angles[i]),34,h-30)
            label('Near   →   far',w-34,h-30,'rm','#c0c6cc')
            for k2,lut in enumerate([frontlut,backlut]):
                bx=w-420
                canvas[h-39+k2*11:h-32+k2*11,bx:bx+200]=lut[np.linspace(255,0,200).astype(int)][None]
            writer.add(canvas)
            if i%120==0: print(i,round(time.time()-started,2),flush=True)
if __name__=='__main__':render(Take(sys.argv[1]),sys.argv[2])
