"""Synchronized VFX layer breakdown reel for DepthStage captures.

Combines real measured streams (Raw RGB, TrueDepth colorized depth, Alpha Matte)
with exact camera-matched 3D Blender passes (Wireframe + Metric 6-DoF Grid,
AO Clay, and Final Raytraced 3D Studio Composite) using smooth diagonal wipes,
minimal cinema telemetry, and original synchronized audio per clip.
"""
from pathlib import Path
import argparse
import json
import subprocess
import tempfile
import time

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from streams import Take
from sensors import depthview, font, mono
import finish
from finish import Finish, Decontaminator
import relight

W, H = 1920, 1080
CYAN = (146, 223, 252)
SIGNAL = (201, 247, 140)
WHITE = (244, 247, 246)
MUTED = (186, 198, 208)


def smoothstep(t, a, b):
    if b <= a:
        return 1.0 if t >= b else 0.0
    u = max(0.0, min(1.0, (t - a) / float(b - a)))
    return u * u * (3.0 - 2.0 * u)


def diag_wipe(img_a, img_b, amount, slope=0.14, line_color=(212, 242, 248)):
    """Left-to-right crisp diagonal wipe revealing img_b over img_a."""
    if amount <= 0.001:
        return img_a
    if amount >= 0.999:
        return img_b
    h, w = img_a.shape[:2]
    pad = abs(slope) * h + 18.0
    cx = amount * (w + pad) - 0.5 * pad
    x_top = int(round(cx + 0.5 * slope * h))
    x_bot = int(round(cx - 0.5 * slope * h))
    out = img_a.copy()
    mask = np.zeros((h, w), dtype=np.uint8)
    cv.fillConvexPoly(mask, np.int32([[-w, 0], [x_top, 0], [x_bot, h], [-w, h]]), 255)
    cv.copyTo(img_b, mask, out)
    cv.line(out, (x_top, 0), (x_bot, h), line_color[::-1], 3, cv.LINE_AA)
    return out


def linear_over(fg_u8, bg_u8, af):
    """True 32-bit linear-light over-compositing for wireframe/clay breakdown passes."""
    fg_lin = finish._SRGB_U8_TO_LIN[fg_u8]
    bg_lin = finish._SRGB_U8_TO_LIN[bg_u8]
    return finish._lin_to_srgb_u8_fast(fg_lin * af + bg_lin * (1.0 - af))


def load_plate(plate_dir, idx, wh=(W, H)):
    p = Path(plate_dir) / f'{idx:06d}.png'
    im = cv.imread(str(p), cv.IMREAD_COLOR)
    if im is None:
        raise FileNotFoundError(f'Missing plate {p}')
    if (im.shape[1], im.shape[0]) != wh:
        im = cv.resize(im, wh, interpolation=cv.INTER_CUBIC)
    return im


def _pill(draw, box, radius=14, fill=(10, 14, 20, 224), outline=(255, 255, 255, 42)):
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=1)


def draw_hud(img, take, cam_frames, idx, act_num, badge_text, subtitle):
    h, w = img.shape[:2]
    base = Image.fromarray(img[:, :, ::-1]).convert('RGBA')
    overlay = Image.new('RGBA', (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    f_brand = font(24, 1)
    f_badge = mono(20)
    f_tc = mono(19)
    f_act = mono(21)
    f_sub = font(25, 1)
    f_pose = mono(17)

    # Top-left pill: brand dot + DepthStage + active layer badge (100% legible over white alpha!)
    b_box = f_badge.getbbox(f'·  {badge_text}')
    tl_w = 210 + (b_box[2] - b_box[0]) + 28
    _pill(draw, (30, 20, 30 + tl_w, 68), radius=14)
    draw.ellipse((48, 37, 62, 51), fill=SIGNAL + (255,))
    draw.text((74, 44), 'DepthStage', font=f_brand, fill=WHITE + (255,), anchor='lm')
    draw.text((224, 44), f'·  {badge_text}', font=f_badge, fill=CYAN + (255,), anchor='lm')

    # Top-right pill: timecode + camera shutter/ISO
    ev = take.e['front'][idx]
    shutter = ev.get('exposure', 1.0 / 30.0)
    shutter_str = f'1/{int(round(1.0 / max(shutter, 1e-4)))}s' if shutter > 0 else 'AUTO'
    iso_str = f'ISO {int(round(ev.get("iso", 0)))}'
    tc = f'{take.t["front"][idx]:05.2f}s  |  {shutter_str}  {iso_str}'
    tc_box = f_tc.getbbox(tc)
    tr_w = (tc_box[2] - tc_box[0]) + 36
    _pill(draw, (w - 30 - tr_w, 20, w - 30, 68), radius=14)
    draw.text((w - 48, 44), tc, font=f_tc, fill=WHITE + (255,), anchor='rm')

    # Bottom-left pill: act number + subtitle
    sub_box = f_sub.getbbox(subtitle)
    bl_w = 100 + (sub_box[2] - sub_box[0]) + 32
    _pill(draw, (30, h - 82, 30 + bl_w, h - 26), radius=14)
    draw.text((52, h - 54), f'{act_num:02d}', font=f_act, fill=SIGNAL + (255,), anchor='lm')
    draw.line((92, h - 68, 92, h - 40), fill=(130, 145, 160, 180), width=2)
    draw.text((112, h - 54), subtitle, font=f_sub, fill=WHITE + (255,), anchor='lm')

    # Bottom-right pill: live 6-DoF telemetry
    fd = cam_frames[idx]
    R = np.asarray(fd['R'], dtype=np.float64)
    T = np.asarray(fd['T'], dtype=np.float64)
    yaw, pitch, roll = Rotation.from_matrix(R).as_euler('YXZ', degrees=True)
    pose_str = f'6-DoF  XYZ {T[0]:+.2f} {T[1]:+.2f} {T[2]:+.2f} m   YPR {yaw:+5.1f}° {pitch:+4.1f}° {roll:+4.1f}°'
    p_box = f_pose.getbbox(pose_str)
    br_w = (p_box[2] - p_box[0]) + 34
    _pill(draw, (w - 30 - br_w, h - 72, w - 30, h - 26), radius=12)
    draw.text((w - 47, h - 49), pose_str, font=f_pose, fill=MUTED + (255,), anchor='rm')

    comp = Image.alpha_composite(base, overlay).convert('RGB')
    return np.asarray(comp)[:, :, ::-1].copy()


def quad_grid(raw, depth_img, alpha_u8, final_img):
    hw, hh = W // 2, H // 2
    alpha_bgr = cv.cvtColor(alpha_u8, cv.COLOR_GRAY2BGR)
    panels = [
        ('RAW PLATE', raw),
        ('TRUEDEPTH 3D NORMALS', depth_img),
        ('ALPHA MATTE', alpha_bgr),
        ('FINAL RELIT 3D STUDIO', final_img),
    ]
    tiles = []
    for title, im in panels:
        t = cv.resize(im, (hw, hh), interpolation=cv.INTER_AREA)
        (tw, th), _ = cv.getTextSize(title, cv.FONT_HERSHEY_SIMPLEX, 0.70, 2)
        cv.rectangle(t, (14, 14), (14 + tw + 22, 14 + th + 18), (12, 16, 22), -1)
        cv.rectangle(t, (14, 14), (14 + tw + 22, 14 + th + 18), (64, 76, 90), 1)
        cv.putText(t, title, (25, 14 + th + 9), cv.FONT_HERSHEY_SIMPLEX, 0.70, (240, 246, 248), 2, cv.LINE_AA)
        tiles.append(t)
    top = np.hstack([tiles[0], tiles[1]])
    bot = np.hstack([tiles[2], tiles[3]])
    canvas = np.vstack([top, bot])
    cv.line(canvas, (hw, 0), (hw, H), (28, 36, 46), 3)
    cv.line(canvas, (0, hh), (W, hh), (28, 36, 46), 3)
    return canvas


def build_breakdown(take_dir, work_dir, cam_json, beauty_dir, clay_dir, wire_dir, out_mp4,
                    evening_dir='', heading=None):
    take = Take(take_dir)
    work = Path(work_dir)
    cam_doc = json.loads(Path(cam_json).read_text())
    cam_frames = cam_doc['frames']
    cam_R = np.array([fd['R'] for fd in cam_frames], dtype=np.float64)

    lighting_path = work / 'Lighting.json'
    lighting_doc = json.loads(lighting_path.read_text()) if lighting_path.is_file() else {}
    eff_heading = float(heading) if heading is not None else float(lighting_doc.get('autoStudioHeadingDeg', 0.0))

    real_env = np.load(work / 'RealEnv.npy') if (work / 'RealEnv.npy').is_file() else None
    beauty_env_p = Path(beauty_dir) / 'StudioEnv.exr'
    rel_day = None
    if real_env is not None and (beauty_env_p.is_file() or beauty_env_p.with_suffix('.npy').is_file()):
        rel_day = relight.TrueDepthRelighter(
            take, real_env, relight.load_studio_env(beauty_env_p), cam_R,
            heading_deg=eff_heading, strength=0.48, rim_strength=0.14,
        )
    rel_eve = None
    fin_eve = None
    if evening_dir:
        eve_env_p = Path(evening_dir) / 'StudioEnv.exr'
        if real_env is not None and (eve_env_p.is_file() or eve_env_p.with_suffix('.npy').is_file()):
            rel_eve = relight.TrueDepthRelighter(
                take, real_env, relight.load_studio_env(eve_env_p), cam_R,
                heading_deg=eff_heading, strength=0.78, rim_strength=0.22,
            )
        fin_eve = Finish(take, 'Studio3D-Evening', grade=True, wrap=0.16, relighter=rel_eve)

    fin = Finish(take, 'Studio3D', grade=True, wrap=0.14, relighter=rel_day)
    fin_ungr = Finish(take, 'Studio3D', grade=True, wrap=0.14, relighter=None)
    fin_eve_ungr = Finish(take, 'Studio3D-Evening', grade=True, wrap=0.16, relighter=None)
    decontam = Decontaminator()

    # 5 curated showcase acts (Act 4 centered precisely on mirror frames 649-682; clamped for shorter takes)
    default_acts = [
        (1, 60, 175, 'TrueDepth + 3D Studio Build'),
        (2, 195, 270, 'Foreground Separation Over Bed'),
        (3, 415, 545, '6-DoF Spin Into Sunlit Window'),
        (4, 636, 706, 'Mirror Rejection + Close Finger'),
        (5, 1170, 1340, '360° Studio Final & Quad Split'),
    ]
    acts = [(num, s, min(e, take.n), sub) for num, s, e, sub in default_acts if s < take.n - 10]
    if not acts:
        acts = [(1, 0, min(115, take.n), 'TrueDepth + 3D Studio Build')]
    needed = set()
    for _, s, e, _ in acts:
        needed.update(range(s, e))
    needed_sorted = sorted(needed)

    # Pre-decode only the needed frames once in sequential stream order
    print(f'Decoding {len(needed_sorted)} breakdown frames from {take.folder.name}...', flush=True)
    raw_cache = {}
    for idx, bgr in take.sample_frames(needed_sorted):
        if (bgr.shape[1], bgr.shape[0]) != (W, H):
            bgr = cv.resize(bgr, (W, H), interpolation=cv.INTER_AREA)
        raw_cache[idx] = bgr

    out_mp4 = Path(out_mp4)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=out_mp4.parent) as tmp:
        tmp = Path(tmp)
        video_only = tmp / 'video.mp4'
        cmd = [
            'ffmpeg', '-y', '-loglevel', 'error',
            '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}', '-r', str(take.fps), '-i', '-',
            '-vf', 'scale=in_color_matrix=bt709:out_color_matrix=bt709',
            '-c:v', 'libx264', '-preset', 'medium', '-crf', '16', '-pix_fmt', 'yuv420p',
            '-x264-params', 'colorprim=bt709:transfer=bt709:colormatrix=bt709',
            '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-color_range', 'tv',
            '-movflags', '+faststart', str(video_only),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        t0 = time.monotonic()
        written = 0

        for act_num, s, e, subtitle in acts:
            for k, i in enumerate(range(s, e)):
                raw = raw_cache[i]
                alpha_u8 = cv.imread(str(work / 'alpha' / f'{i:06d}.png'), cv.IMREAD_GRAYSCALE)
                if alpha_u8 is None:
                    raise FileNotFoundError(f'Missing alpha {i:06d}.png')
                if (alpha_u8.shape[1], alpha_u8.shape[0]) != (W, H):
                    alpha_u8 = cv.resize(alpha_u8, (W, H), interpolation=cv.INTER_LINEAR)
                fg, alpha_u8 = decontam(raw, alpha_u8)
                beauty_bg = load_plate(beauty_dir, i, (W, H))
                final_comp = fin.result(i, fg, alpha_u8, beauty_bg)
                af = alpha_u8.astype(np.float32)[:, :, None] / 255.0

                if act_num == 1:
                    # Raw (0..20) -> TrueDepth (20..44) -> Wireframe+FG (44..70) -> Clay+FG (70..92) -> Final (92..115)
                    depth_im = cv.resize(depthview(take.z('TrueDepth', take.fdepth[i]), True), (W, H), interpolation=cv.INTER_LINEAR)
                    if k < 20:
                        frame, badge = raw, 'RAW PLATE'
                    elif k < 44:
                        amt = smoothstep(k, 20, 36)
                        frame = diag_wipe(raw, depth_im, amt)
                        badge = 'TRUEDEPTH SENSOR' if amt >= 0.22 else 'RAW PLATE'
                    elif k < 70:
                        w_bg = load_plate(wire_dir, i, (W, H))
                        w_comp = linear_over(fg, w_bg, af)
                        amt = smoothstep(k, 44, 60)
                        frame = diag_wipe(depth_im, w_comp, amt)
                        badge = '3D WIREFRAME + 6-DoF GRID' if amt >= 0.22 else 'TRUEDEPTH SENSOR'
                    elif k < 92:
                        w_bg = load_plate(wire_dir, i, (W, H))
                        w_comp = linear_over(fg, w_bg, af)
                        c_bg = load_plate(clay_dir, i, (W, H))
                        c_comp = linear_over(fg, c_bg, af)
                        amt = smoothstep(k, 70, 86)
                        frame = diag_wipe(w_comp, c_comp, amt)
                        badge = '3D STUDIO CLAY' if amt >= 0.22 else '3D WIREFRAME + 6-DoF GRID'
                    else:
                        c_bg = load_plate(clay_dir, i, (W, H))
                        c_comp = linear_over(fg, c_bg, af)
                        amt = smoothstep(k, 92, 108)
                        frame = diag_wipe(c_comp, final_comp, amt)
                        badge = 'FINAL 3D STUDIO' if amt >= 0.22 else '3D STUDIO CLAY'

                elif act_num == 2:
                    # Pointing over bed: Raw (0..16) -> Alpha (16..42) -> Final (42..75)
                    alpha_bgr = cv.cvtColor(alpha_u8, cv.COLOR_GRAY2BGR)
                    if k < 16:
                        frame, badge = raw, 'RAW PLATE'
                    elif k < 42:
                        amt = smoothstep(k, 16, 32)
                        frame = diag_wipe(raw, alpha_bgr, amt)
                        badge = 'ALPHA MATTE' if amt >= 0.22 else 'RAW PLATE'
                    else:
                        amt = smoothstep(k, 42, 58)
                        frame = diag_wipe(alpha_bgr, final_comp, amt)
                        badge = 'FINAL 3D STUDIO' if amt >= 0.22 else 'ALPHA MATTE'

                elif act_num == 3:
                    # 6-DoF spin into sunlit window: Raw (0..20) -> Wire (20..56) -> Clay (56..86) -> Final (86..130)
                    if k < 20:
                        frame, badge = raw, 'RAW PLATE'
                    elif k < 56:
                        w_bg = load_plate(wire_dir, i, (W, H))
                        w_comp = linear_over(fg, w_bg, af)
                        amt = smoothstep(k, 20, 38)
                        frame = diag_wipe(raw, w_comp, amt)
                        badge = '3D WIREFRAME + 6-DoF GRID' if amt >= 0.22 else 'RAW PLATE'
                    elif k < 86:
                        w_bg = load_plate(wire_dir, i, (W, H))
                        w_comp = linear_over(fg, w_bg, af)
                        c_bg = load_plate(clay_dir, i, (W, H))
                        c_comp = linear_over(fg, c_bg, af)
                        amt = smoothstep(k, 56, 74)
                        frame = diag_wipe(w_comp, c_comp, amt)
                        badge = '3D STUDIO CLAY' if amt >= 0.22 else '3D WIREFRAME + 6-DoF GRID'
                    else:
                        c_bg = load_plate(clay_dir, i, (W, H))
                        c_comp = linear_over(fg, c_bg, af)
                        amt = smoothstep(k, 86, 104)
                        frame = diag_wipe(c_comp, final_comp, amt)
                        badge = 'FINAL 3D STUDIO' if amt >= 0.22 else '3D STUDIO CLAY'

                elif act_num == 4:
                    # Mirror rejection (f636..706): mirror reflection enters at f649..682!
                    alpha_bgr = cv.cvtColor(alpha_u8, cv.COLOR_GRAY2BGR)
                    if k < 20:
                        frame, badge = raw, 'RAW PLATE (MIRROR)'
                    elif k < 40:
                        amt = smoothstep(k, 20, 32)
                        frame = diag_wipe(raw, alpha_bgr, amt)
                        badge = 'TRUEDEPTH ALPHA MATTE' if amt >= 0.22 else 'RAW PLATE (MIRROR)'
                    else:
                        amt = smoothstep(k, 40, 54)
                        frame = diag_wipe(alpha_bgr, final_comp, amt)
                        badge = 'FINAL 3D STUDIO' if amt >= 0.22 else 'TRUEDEPTH ALPHA MATTE'

                else:
                    # Act 5 (f1170..1340): TrueDepth 3D Normal Relighting Showcase -> Continuous Wipe to 2x2 Quad Split!
                    has_eve = bool(evening_dir and (Path(evening_dir) / f'{i:06d}.png').is_file())
                    n_cam = rel_eve.normals_for_frame(i, alpha_u8=alpha_u8, out_wh=(W, H)) if (has_eve and rel_eve) else (
                        rel_day.normals_for_frame(i, alpha_u8=alpha_u8, out_wh=(W, H)) if rel_day else None
                    )
                    n_vis = relight.visualize_normals(n_cam, alpha_u8) if n_cam is not None else cv.resize(
                        depthview(take.z('TrueDepth', take.fdepth[i]), True), (W, H), interpolation=cv.INTER_LINEAR
                    )
                    if has_eve:
                        eve_bg = load_plate(evening_dir, i, (W, H))
                        ungr_s = fin_eve_ungr.result(i, fg, alpha_u8, eve_bg)
                        rel_s = fin_eve.result(i, fg, alpha_u8, eve_bg) if fin_eve else final_comp
                        rel_badge = '3D NORMAL RELIT STUDIO'
                        ungr_badge = 'EVENING STUDIO · UNGRADED'
                        rel_sub = 'TrueDepth 3D Normal Relighting'
                    else:
                        ungr_s = fin_ungr.result(i, fg, alpha_u8, beauty_bg)
                        rel_s = final_comp
                        rel_badge = 'LIGHT-MATCHED + RELIT'
                        ungr_badge = 'UNGRADED COMPOSITE'
                        rel_sub = 'TrueDepth 3D Normal Relighting'

                    if k < 24:
                        frame = draw_hud(ungr_s, take, cam_frames, i, act_num, ungr_badge, rel_sub)
                    elif k < 56:
                        amt = smoothstep(k, 24, 40)
                        w_img = diag_wipe(ungr_s, n_vis, amt)
                        frame = draw_hud(w_img, take, cam_frames, i, act_num, 'TRUEDEPTH 3D NORMALS' if amt >= 0.22 else ungr_badge, rel_sub)
                    elif k < 104:
                        amt = smoothstep(k, 56, 74)
                        w_img = diag_wipe(n_vis, rel_s, amt)
                        frame = draw_hud(w_img, take, cam_frames, i, act_num, rel_badge if amt >= 0.22 else 'TRUEDEPTH 3D NORMALS', rel_sub)
                    else:
                        # Wipe directly from the SAME rel_s + HUD state shown at k=103 -> ZERO 1-frame discontinuity!
                        q = quad_grid(raw, n_vis, alpha_u8, final_comp)
                        prev_hud = draw_hud(rel_s, take, cam_frames, i, act_num, rel_badge, rel_sub)
                        frame = diag_wipe(prev_hud, q, smoothstep(k, 104, 122))
                    badge = None

                if badge is not None:
                    frame = draw_hud(frame, take, cam_frames, i, act_num, badge, subtitle)
                proc.stdin.write(frame.tobytes())
                written += 1
                if written % 60 == 0:
                    print(f'VFX breakdown {written}/{len(needed_sorted)} frames ({time.monotonic() - t0:.1f}s)', flush=True)

        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError('ffmpeg failed encoding VFX breakdown video')

        # Build matching original audio track trimmed to real timestamps with smooth 40ms fades (zero click cuts)
        src_mov = take.folder / 'front.mov'
        audio_parts = []
        filter_segs = []
        for idx_a, (_, s, e, _) in enumerate(acts):
            ts = float(take.t['front'][s])
            dur = max(0.10, (e - s) / float(take.fps))
            te = ts + dur
            fade_out_st = max(0.0, dur - 0.04)
            filter_segs.append(
                f'[0:a]atrim=start={ts:.6f}:end={te:.6f},asetpts=PTS-STARTPTS,'
                f'afade=t=in:st=0:d=0.04,afade=t=out:st={fade_out_st:.6f}:d=0.04[a{idx_a}]'
            )
            audio_parts.append(f'[a{idx_a}]')
        fc = ';'.join(filter_segs) + f';{"".join(audio_parts)}concat=n={len(acts)}:v=0:a=1[aout]'
        mux_cmd = [
            'ffmpeg', '-y', '-loglevel', 'error',
            '-i', str(src_mov), '-i', str(video_only),
            '-filter_complex', fc,
            '-map', '1:v:0', '-map', '[aout]',
            '-c:v', 'copy', '-bsf:v', 'h264_metadata=colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1:video_full_range_flag=0',
            '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-color_range', 'tv',
            '-c:a', 'aac', '-b:a', '192k',
            '-shortest', '-movflags', '+faststart', str(out_mp4),
        ]
        subprocess.run(mux_cmd, check=True)
    print(f'Saved VFX breakdown ({written} frames, {written / take.fps:.2f}s) -> {out_mp4}', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('take')
    p.add_argument('--work', required=True)
    p.add_argument('--camera', required=True)
    p.add_argument('--beauty', required=True)
    p.add_argument('--clay', required=True)
    p.add_argument('--wire', required=True)
    p.add_argument('--evening', default='')
    p.add_argument('--heading', type=float, default=None)
    p.add_argument('--out', required=True)
    args = p.parse_args()
    build_breakdown(args.take, args.work, args.camera, args.beauty, args.clay, args.wire, args.out,
                    evening_dir=args.evening, heading=args.heading)


if __name__ == '__main__':
    main()
