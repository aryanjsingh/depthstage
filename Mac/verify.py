"""Check the local output, including audio packet identity and decoded frames."""
from pathlib import Path
import subprocess,json,sys,shutil
import numpy as np
import cv2 as cv
from streams import Take

def probe(f):
    return json.loads(subprocess.check_output([shutil.which('ffprobe') or '/opt/homebrew/bin/ffprobe','-v','error','-show_entries','stream=codec_type,codec_name,width,height,duration,nb_frames,avg_frame_rate,color_space:stream_side_data=rotation','-of','json',str(f)]))['streams']
def checksum(f):
    return subprocess.check_output([shutil.which('ffmpeg') or '/opt/homebrew/bin/ffmpeg','-v','error','-i',str(f),'-map','0:a:0','-c:a','copy','-f','hash','-hash','sha256','-'])
def validate(a,f,full=False):
    streams=probe(f)
    front=a.folder/'front.mov'
    video=[v for v in streams if v['codec_type']=='video']
    audio=[v for v in streams if v['codec_type']=='audio']
    assert len(video)==1, 'Expected a single video track'
    v=video[0]
    total=len(a.timeline())
    assert int(v['nb_frames'])==total, 'Incorrect output duration'
    assert abs(float(v['duration'])-total/a.fps)<.01
    expected_audio=any(x['codec_type']=='audio' for x in probe(front))
    assert len(audio)==int(expected_audio)
    if audio:assert checksum(f)==checksum(front), 'Encoded audio packet check failed'
    if full:
        src=cv.VideoCapture(str(f),cv.CAP_FFMPEG)
        i=0
        while True:
            ok,bgr=src.read()
            if not ok:break
            assert bgr.shape==(v['height'],v['width'],3)
            assert bgr[::20,::20].std()>1.,f'Blank frame at {i}'
            i+=1
        src.release()
        assert i==total
    print(f.name,str(v['width'])+'×'+str(v['height']),total,'frames',v['duration'],'seconds','original AAC intact' if audio else 'silent',flush=True)
    return v
if __name__=='__main__':
    a=Take(sys.argv[1])
    for f in sys.argv[2:]:validate(a,Path(f),True)
