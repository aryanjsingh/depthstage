"""Join wireframe, clay and beauty plates of the same camera move into one reel.

    python demo/set_reel.py <plates folder> docs/set-reel.mp4

Expects Wireframe/, Clay/ and Studio3D/ inside the plates folder. There is no
person in these plates: they are what the solved camera sees of the virtual set.
"""
import subprocess
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

plates, out = Path(sys.argv[1]), Path(sys.argv[2])
START, WIRE_CLAY, CLAY_BEAUTY, END = 440, (480, 500), (521, 543), 700


def read(kind, i):
    im = cv.imread(str(plates / kind / f'{i:06d}.png'))
    if im is None:
        raise SystemExit(f'Missing {kind} frame {i}')
    return cv.resize(im, (960, 540), interpolation=cv.INTER_AREA)


def wipe(a, b, t):
    """Diagonal sweep from a to b."""
    h, w = a.shape[:2]
    y, x = np.mgrid[0:h, 0:w]
    edge = -0.35 * h + t * (w + 0.7 * h)
    m = np.clip((edge - (x + .35 * (y - h / 2))) / 3 + .5, 0, 1)[..., None]
    return (b * m + a * (1 - m)).astype(np.uint8)


enc = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', '960x540',
                        '-r', '30', '-i', '-', '-c:v', 'libx264', '-crf', '20', '-pix_fmt', 'yuv420p',
                        '-movflags', '+faststart', str(out)], stdin=subprocess.PIPE)
for i in range(START, END):
    if i < WIRE_CLAY[0]:
        im, name = read('Wireframe', i), 'Solved camera + 0.5 m grid'
    elif i < WIRE_CLAY[1]:
        t = (i - WIRE_CLAY[0]) / (WIRE_CLAY[1] - WIRE_CLAY[0])
        im, name = wipe(read('Wireframe', i), read('Clay', i), t), 'Clay'
    elif i < CLAY_BEAUTY[0]:
        im, name = read('Clay', i), 'Clay'
    elif i < CLAY_BEAUTY[1]:
        t = (i - CLAY_BEAUTY[0]) / (CLAY_BEAUTY[1] - CLAY_BEAUTY[0])
        im, name = wipe(read('Clay', i), read('Studio3D', i), t), 'Cycles render'
    else:
        im, name = read('Studio3D', i), 'Cycles render'
    w = cv.getTextSize(name, cv.FONT_HERSHEY_SIMPLEX, .55, 1)[0][0]
    cv.rectangle(im, (20, 492), (44 + w, 522), (24, 22, 20), -1)
    cv.putText(im, name, (32, 512), cv.FONT_HERSHEY_SIMPLEX, .55, (240, 240, 240), 1, cv.LINE_AA)
    enc.stdin.write(im.tobytes())
enc.stdin.close()
raise SystemExit(enc.wait())
