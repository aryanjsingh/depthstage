"""Hair-edge demo on a synthetic subject, so no real person's footage is needed.

Draws a dark "head" with loose strands, photographs it against a bright wall
(ground-truth alpha is known), degrades the mask the way a matting model would,
then moves the subject onto a studio plate twice: once with a plain alpha
composite and once through finish.Decontaminator.

    python demo/edge_demo.py [plate.png]
"""
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'Mac'))
import finish

W, H, SS = 640, 640, 4


def subject(seed=4):
    """Alpha and colour of a head-and-shoulders shape with curved, individually coloured strands."""
    rng = np.random.default_rng(seed)
    a = np.zeros((H * SS, W * SS), np.uint8)
    col = np.full((H * SS, W * SS, 3), (34, 38, 50), np.uint8)
    c = (W * SS // 2, int(H * SS * .50))
    ax = (int(W * SS * .19), int(H * SS * .25))
    cv.ellipse(a, c, ax, 0, 0, 360, 255, -1)
    cv.ellipse(a, (c[0], int(H * SS * 1.12)), (int(W * SS * .40), int(H * SS * .34)), 0, 0, 360, 255, -1)
    cv.rectangle(a, (c[0] - 60 * SS, c[1]), (c[0] + 60 * SS, int(H * SS * .9)), 255, -1)
    for _ in range(420):
        th = rng.uniform(np.pi * 1.02, np.pi * 1.98)
        p = np.array([c[0] + ax[0] * .95 * np.cos(th), c[1] + ax[1] * .95 * np.sin(th)])
        d = th + rng.normal(0, .35)
        bend, pts = rng.normal(0, .07), [p.copy()]
        for _ in range(int(rng.integers(8, 20))):
            d += bend
            p = p + np.array([np.cos(d), np.sin(d)]) * 5 * SS
            pts.append(p.copy())
        width = int(rng.integers(2, 6))
        tone = np.array([34, 42, 62]) * rng.uniform(.5, 2.1)
        cv.polylines(a, [np.int32(pts)], False, 255, width, cv.LINE_AA)
        cv.polylines(col, [np.int32(pts)], False, tone.tolist(), width + 4 * SS)
    cv.ellipse(col, c, (ax[0] - 4 * SS, ax[1] - 4 * SS), 0, 0, 360, (34, 38, 50), -1)
    return cv.resize(a, (W, H), interpolation=cv.INTER_AREA), cv.resize(col, (W, H), interpolation=cv.INTER_AREA)


def over(fg, alpha, bg):
    """Linear-light alpha composite of sRGB uint8 images."""
    af = alpha[..., None].astype(np.float32) / 255
    lin = finish._srgb_to_linear_np(fg.astype(np.float32) / 255) * af
    lin += finish._srgb_to_linear_np(bg.astype(np.float32) / 255) * (1 - af)
    return np.rint(finish._linear_to_srgb_np(lin) * 255).clip(0, 255).astype(np.uint8)


def label(im, text):
    im = im.copy()
    cv.rectangle(im, (0, H - 44), (W, H), (24, 22, 20), -1)
    cv.putText(im, text, (16, H - 16), cv.FONT_HERSHEY_SIMPLEX, .6, (240, 240, 240), 1, cv.LINE_AA)
    return im


def main():
    alpha, hair = subject()
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    shade = 232 - 38 * x / W - 16 * y / H + 5 * np.sin(x / 23) * np.sin(y / 31)   # unevenly lit wall
    wall = np.clip(shade[..., None] * np.array([.96, .99, 1.0]), 0, 255).astype(np.uint8)
    if len(sys.argv) > 1:
        plate = cv.imread(sys.argv[1])
        s = max(W / plate.shape[1], H / plate.shape[0])
        plate = cv.resize(plate, None, fx=s, fy=s, interpolation=cv.INTER_CUBIC)[:H, :W]
    else:
        plate = np.full((H, W, 3), (52, 60, 72), np.uint8)

    shot = over(hair, alpha, wall)                    # what the camera sees
    truth = over(hair, alpha, plate)                  # what the shot should look like
    # Matting models are never exact: soften the mask and add noise before using it.
    noise = np.random.default_rng(9).normal(0, 7, alpha.shape)
    soft = cv.GaussianBlur(alpha, (0, 0), .7).astype(np.float32)
    mask = np.where((soft > 3) & (soft < 252), soft + noise, soft).clip(0, 255).astype(np.uint8)

    naive = over(shot, mask, plate)                   # mask only: wall colour rides along
    clean_fg, clean_alpha = finish.Decontaminator()(shot, mask)
    clean = over(clean_fg, clean_alpha, plate)

    edge = (alpha > 8) & (alpha < 247)
    err = {k: float(np.abs(v[edge].astype(np.float32) - truth[edge]).mean()) for k, v in
           {'naive': naive, 'clean': clean}.items()}
    print(f"edge error vs ground truth (0-255): plain {err['naive']:.2f}  DepthStage {err['clean']:.2f}  "
          f"({100 * (1 - err['clean'] / err['naive']):.0f}% lower, {int(edge.sum())} edge pixels)")
    out = ROOT / 'docs' / 'edge-demo.png'
    cv.imwrite(str(out), np.hstack([label(shot, 'Input: bright wall'), label(naive, 'Plain alpha composite'),
                                    label(clean, 'DepthStage edge cleanup')]))
    print(out)


if __name__ == '__main__':
    main()
