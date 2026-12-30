"""DepthStage end-to-end local compositor CLI.

Runs the full TrueDepth + LiDAR + IMU virtual studio pipeline from a single
command on any DepthStage/1 capture folder:
  1. Rear RGB-D + CoreMotion 6-DoF camera tracking (solve.py)
  2. Multi-person TrueDepth-gated BiRefNet-HR matting + 5-frame FB-gated
     optical-flow temporal stabilization (matte.py)
  3. Real 3D Blender studio rendering (Studio3D / Studio3D-Evening) and/or panoramic sets
  4. Multi-level RGB+chroma decontamination + linear optical light wrap + EV-matched finish
  5. Automatic verification of video dimensions, frame count, and bit-exact AAC audio
"""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import subprocess
import time
from contextlib import ExitStack

import cv2 as cv
import numpy as np
from scipy.spatial.transform import Rotation

from streams import Take, Movie
import solve
import path_refine
import light_probe
import relight
import matte
import sensors
import verify
from stage import Stage, PathCamera, ROOM_DATA
from finish import Finish, Decontaminator

ROOT = Path(__file__).resolve().parents[1]
STUDIO_SCRIPT = ROOT / 'Studio' / 'studio_render.py'
STUDIO_ROOMS = {
    'Studio3D': dict(mood='daylight', heading=0.0, fstop=4.0, focus=0.55, relight=0.48, rim=0.14),
    'Studio3D-Evening': dict(mood='warm_evening', heading=0.0, fstop=3.6, focus=0.55, relight=0.78, rim=0.22),
}
STUDIO_PLATE_VERSION = 4


def find_blender():
    for cand in [
        shutil.which('blender'),
        '/Applications/Blender.app/Contents/MacOS/Blender',
        '/opt/homebrew/bin/blender',
    ]:
        if cand and Path(cand).exists():
            return str(cand)
    return None


def review_frame(template, cols, cell, top, height, bgr, m, finished, i, a, cam):
    canvas = template.copy()
    for x, img in zip(cols, [bgr, cv.cvtColor(m, cv.COLOR_GRAY2BGR), finished]):
        canvas[top:top + height, x:x + cell] = cv.resize(img, (cell, height), interpolation=cv.INTER_AREA)
    overlay = sensors.Image.new('RGB', (canvas.shape[1], 55), (13, 15, 17))
    draw = sensors.ImageDraw.Draw(overlay)
    ang = Rotation.from_matrix(cam.R[i]).as_euler('YXZ', degrees=True)
    x, y, z = cam.T[i]
    draw.text(
        (34, 26),
        'POSITION   %+.2f   %+.2f   %+.2f m        YAW  %+.1f°     PITCH  %+.1f°     ROLL  %+.1f°' % (x, y, z, *ang),
        font=sensors.mono(18),
        fill='#cdd4d9',
        anchor='lm',
    )
    draw.text(
        (canvas.shape[1] - 34, 26),
        '%02d:%02d:%02d   /   %d FPS' % (i // (60 * a.fps), i // a.fps % 60, i % a.fps, a.fps),
        font=sensors.mono(18),
        fill='#c7f992',
        anchor='rm',
    )
    canvas[-55:] = np.asarray(overlay)[:, :, ::-1]
    return canvas


def export_camera(a, cam, work, out, settled=False):
    with np.load(Path(work) / 'camera.npz') as sol:
        quality = sol['edges']
        data = {
            'format': 'DepthStage pose v1',
            'basis': 'right, down, forward. Camera to world. First front camera centre = origin.',
            'units': 'metres, seconds, pixels',
            'rotation': '3 x 3 row-major matrices',
            'intrinsics': 'fx, fy, cx, cy in upright selfie pixels',
            'dimensions': list(a.size()),
            'fps': a.fps,
            'tripodLock': bool(settled),
            'timing': a.timing(),
            'rearPairs': len(quality),
            'medianPairReprojectionPx': float(np.median(quality[:, 3])),
            'clockCorrectionMS': float(sol['delta'] * 1000),
            'hasFactoryBaseline': 'rearToFrontMM' in a.meta,
            'frames': [
                dict(
                    index=i,
                    time=round(float(cam.t[i]), 7),
                    R=cam.R[i].round(9).tolist(),
                    T=cam.T[i].round(7).tolist(),
                    K=cam.K[i].round(5).tolist(),
                )
                for i in range(a.n)
            ],
            'outputSourceIndices': a.timeline().tolist(),
        }
    out.write_text(json.dumps(data, indent=1) + '\n')
    return data


class BlenderPlateStage:
    """Streams pre-rendered 3D Blender plates."""

    def __init__(self, cam, room, plate_dir, heading=0.0):
        self.cam = cam
        self.room = room
        self.heading = heading
        self.plate_dir = Path(plate_dir)
        self.wh = (cam.w, cam.h)

    def render(self, i, wh=None):
        wh = wh or self.wh
        p = self.plate_dir / f'{i:06d}.png'
        img = cv.imread(str(p), cv.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f'Missing 3D studio plate {p}')
        if (img.shape[1], img.shape[0]) != wh:
            img = cv.resize(img, wh, interpolation=cv.INTER_CUBIC)
        return img


def camera_digest(cam_json):
    """Short stable digest of Camera.json poses & settings so plates invalidate on camera changes."""
    p = Path(cam_json)
    if not p.is_file():
        return ''
    return hashlib.sha256(p.read_bytes()).hexdigest()[:12]


def plate_fingerprint(room, engine, scale, samples, heading, fstop, focus, settled, focus_track,
                      cam_hash='', lighting_hash=''):
    return {
        'version': STUDIO_PLATE_VERSION,
        'room': room,
        'engine': engine,
        'scale': round(float(scale), 4),
        'samples': int(samples),
        'heading': round(float(heading), 3),
        'fstop': round(float(fstop), 3),
        'focus': round(float(focus), 3),
        'settled': bool(settled),
        'focusTrack': bool(focus_track),
        'camHash': str(cam_hash),
        'lightingHash': str(lighting_hash),
    }


def ensure_blender_plates(room, cam_json, plate_dir, engine='CYCLES', scale=0.56, samples=18,
                          heading=None, fstop=None, focus=None, settled=False, focus_npy=None,
                          lighting_json='', save_blend='', force=False):
    blender = find_blender()
    if not blender:
        raise RuntimeError(
            'Blender is required to render 3D studio sets (not found in /Applications or PATH). '
            'Use --rooms Loft or install Blender.'
        )
    plate_dir = Path(plate_dir)
    cam_doc = json.loads(Path(cam_json).read_text())
    n_frames = len(cam_doc['frames'])
    cfg = STUDIO_ROOMS[room]
    lighting_path = Path(lighting_json) if lighting_json and Path(lighting_json).is_file() else None
    lighting_doc = json.loads(lighting_path.read_text()) if lighting_path else None
    if heading is not None:
        eff_heading = float(heading)
    elif lighting_doc and 'autoStudioHeadingDeg' in lighting_doc:
        eff_heading = float(lighting_doc['autoStudioHeadingDeg'])
    else:
        eff_heading = float(cfg['heading'])
    eff_fstop = cfg['fstop'] if fstop is None else float(fstop)
    eff_focus = cfg['focus'] if focus is None else float(focus)
    use_focus_track = bool(focus_npy and Path(focus_npy).is_file() and focus is None)
    l_hash = camera_digest(lighting_path) if lighting_path else ''
    params = plate_fingerprint(
        room, engine, scale, samples, eff_heading, eff_fstop, eff_focus,
        settled, use_focus_track, cam_hash=camera_digest(cam_json), lighting_hash=l_hash,
    )

    env_exr = plate_dir / 'StudioEnv.exr'
    meta_file = plate_dir / 'params.json'
    cache_ok = False
    if not force and meta_file.is_file():
        try:
            cache_ok = (
                json.loads(meta_file.read_text()) == params
                and len(list(plate_dir.glob('*.png'))) >= n_frames
                and (env_exr.is_file() or env_exr.with_suffix('.npy').is_file())
            )
        except Exception:
            cache_ok = False
    if cache_ok:
        print(f'Using cached {n_frames} 3D studio plates in {plate_dir}', flush=True)
        return plate_dir, eff_heading

    # Clear stale plate directory whenever forced OR whenever existing files lack a matching params.json
    # (preserves resumability ONLY when meta_file exists and already matches params identically)
    same_params = False
    if meta_file.is_file():
        try:
            same_params = json.loads(meta_file.read_text()) == params
        except Exception:
            same_params = False
    if plate_dir.exists() and (force or not same_params):
        shutil.rmtree(plate_dir)
    plate_dir.mkdir(parents=True, exist_ok=True)
    # Write params.json before invoking Blender so partial interrupted runs stay consistent with their settings
    meta_file.write_text(json.dumps(params, indent=2) + '\n')

    cmd = [
        blender, '--background', '--python', str(STUDIO_SCRIPT), '--',
        '--camera', str(cam_json),
        '--output', str(plate_dir),
        '--export-env', str(env_exr),
        '--engine', engine,
        '--scale', str(scale),
        '--samples', str(samples),
        '--mood', cfg['mood'],
        '--heading', str(eff_heading),
        '--fstop', str(eff_fstop),
        '--focus', str(eff_focus),
        '--motion-blur', '0.0' if settled else '0.55',
    ]
    if lighting_path:
        cmd += ['--lighting', str(lighting_path)]
    if use_focus_track:
        cmd += ['--focus-track', str(focus_npy)]
    if save_blend:
        cmd += ['--save-blend', str(save_blend)]
    print(f'Rendering 3D studio "{room}" via Blender ({engine}, scale={scale}, samples={samples}, heading={eff_heading:+.1f} deg)...', flush=True)
    subprocess.run(cmd, check=True)
    return plate_dir, eff_heading


def render_movies(a, work, dest, rooms, heading=None, blur=5.5, grade=True, compare=True,
                  preview=False, settled=False, readout=0.010, wrap=0.14, relight_fg=True,
                  use_lighting=True, blender_engine='CYCLES', blender_scale=0.56, blender_samples=18,
                  fstop=None, focus=None, force_plates=False, save_blend=''):
    work = Path(work)
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    with np.load(work / 'camera.npz') as data:
        cam = PathCamera(a, data)
    # Apply tripod lock BEFORE exporting Camera.json so 3D Blender sets honor --settled!
    if settled:
        cam.T[:] = 0.0
        cam.velocity[:] = 0.0
        cam.R[:] = cam.R[0]
        cam.speed[:] = 0.0
    cam_json = dest / 'Camera.json'
    export_camera(a, cam, work, cam_json, settled=settled)

    focus_npy = work / 'subject-depth.npy'
    lighting_json = (work / 'Lighting.json') if (use_lighting and (work / 'Lighting.json').is_file()) else None
    real_env_npy = (work / 'RealEnv.npy') if (use_lighting and (work / 'RealEnv.npy').is_file()) else None
    real_env = np.load(real_env_npy) if real_env_npy else None

    stages = []
    finishers = []
    for name in rooms:
        if name in STUDIO_ROOMS:
            plate_dir = work / 'plates' / name
            plate_dir, eff_heading = ensure_blender_plates(
                name, cam_json, plate_dir,
                engine=blender_engine, scale=blender_scale, samples=blender_samples,
                heading=heading, fstop=fstop, focus=focus, settled=settled,
                focus_npy=focus_npy, lighting_json=str(lighting_json) if lighting_json else '',
                save_blend=save_blend, force=force_plates,
            )
            stages.append(BlenderPlateStage(cam, name, plate_dir, heading=eff_heading))
            rel = None
            env_path = plate_dir / 'StudioEnv.exr'
            if relight_fg and real_env is not None and (env_path.is_file() or env_path.with_suffix('.npy').is_file()):
                studio_env = relight.load_studio_env(env_path)
                cfg = STUDIO_ROOMS[name]
                rel = relight.TrueDepthRelighter(
                    a, real_env, studio_env, cam.R, heading_deg=eff_heading,
                    strength=cfg['relight'], rim_strength=cfg['rim'],
                )
                print(f'Enabled TrueDepth 3D Normal Relighting for {name} (strength={cfg["relight"]}, rim={cfg["rim"]})', flush=True)
            finishers.append(Finish(a, name, grade=grade, wrap=wrap, relighter=rel))
        elif name in ROOM_DATA:
            stages.append(Stage(cam, name, heading=heading, blur=blur, preview=preview, readout=readout))
            finishers.append(Finish(a, name, grade=grade, wrap=wrap))
        else:
            raise ValueError(f'Unknown room "{name}". Available: {list(STUDIO_ROOMS) + list(ROOM_DATA)}')

    decontam = Decontaminator()

    lighting_doc = json.loads(lighting_json.read_text()) if lighting_json else None
    options = dict(
        rooms=rooms,
        roomHeadings={s.room: round(float(s.heading), 2) for s in stages},
        matteEngine='BiRefNet-HR + TrueDepth + SAM2.1 Temporal + 1:1 ViTMatte-B-D646 + Strand-Preserving Flow',
        decontamination='32-bit Linear-Light GPU Push-Pull + Germer Multi-Level + Linear Over-Composite',
        lightingProbe=bool(lighting_doc),
        measuredKeyCCT=lighting_doc.get('keyCCT') if lighting_doc else None,
        measuredEmitters=len(lighting_doc.get('emitters', [])) if lighting_doc else 0,
        truedepthRelight=any(f.relighter is not None for f in finishers),
        lightWrapStrength=wrap,
        blenderEngine=blender_engine if any(r in STUDIO_ROOMS for r in rooms) else None,
        tripodLock=settled,
        color=grade,
    )
    (dest / 'Set.json').write_text(json.dumps(options, indent=2) + '\n')

    with ExitStack() as ctx:
        movies = [ctx.enter_context(Movie(dest / (name + '.mp4'), a.size(), a, crf=15)) for name in rooms]
        if compare:
            layout = sensors.base(a, True)
            h, w = layout[0].shape[:2]
            proof = ctx.enter_context(Movie(dest / 'Before and after.mp4', (w, h), a, crf=16, preset='fast'))
        started = time.monotonic()
        for i, orig in enumerate(a.frames()):
            matte_path = work / 'alpha' / f'{i:06d}.png'
            alpha = cv.imread(str(matte_path), cv.IMREAD_GRAYSCALE)
            if alpha is None:
                raise IOError('Missing foreground coverage at frame ' + str(i))
            fg, alpha = decontam(orig, alpha)
            for j, (s, f, m) in enumerate(zip(stages, finishers, movies)):
                result = f.result(i, fg, alpha, s.render(i))
                m.add(result)
                if j == 0 and compare:
                    proof.add(review_frame(*layout, orig, alpha, result, i, a, cam))
            if i % 30 == 0 or i == a.n - 1:
                dt = time.monotonic() - started
                print(f'Compositing {i + 1} / {a.n} in {dt:.1f}s ({(i + 1) / max(dt, 1e-3):.1f} fps)', flush=True)

    outputs = [dest / (r + '.mp4') for r in rooms]
    if compare:
        outputs.append(dest / 'Before and after.mp4')
    return outputs


def build_parser():
    p = argparse.ArgumentParser(description='DepthStage local TrueDepth + LiDAR virtual studio compositor')
    p.add_argument('take', help='Path to DepthStage/1 capture folder')
    p.add_argument('--work', default='', help='Working cache folder (default: DepthStage/Work/<take-name>)')
    p.add_argument('--out', default=str(ROOT / 'Renders'), help='Output directory for final renders')
    p.add_argument('--rooms', nargs='+', default=['Studio3D'],
                   help=f'Rooms to render: {list(STUDIO_ROOMS) + list(ROOM_DATA)}')
    p.add_argument('--side', type=int, default=1792, help='Max inference side for BiRefNet-HR-Matting')
    p.add_argument('--limit', type=float, default=None, help='Optional manual TrueDepth cut distance in metres')
    p.add_argument('--heading', type=float, default=None, help='Override studio horizontal heading (degrees)')
    p.add_argument('--wrap', type=float, default=0.14, help='Linear optical light wrap strength (0 to disable)')
    p.add_argument('--blender-engine', default='CYCLES', choices=['CYCLES', 'BLENDER_EEVEE'])
    p.add_argument('--blender-scale', type=float, default=0.56, help='3D plate render scale (0.5-1.0)')
    p.add_argument('--blender-samples', type=int, default=18, help='Cycles/EEVEE samples per plate')
    p.add_argument('--fstop', type=float, default=None, help='Override 3D camera DoF f-stop (35mm eq)')
    p.add_argument('--focus', type=float, default=None, help='Override 3D camera DoF focus distance (metres)')
    p.add_argument('--save-blend', default='', help='Optional path to export the generated .blend file')
    p.add_argument('--no-grade', action='store_true', help='Disable background color/exposure harmony')
    p.add_argument('--no-lighting', action='store_true', help='Disable dual-camera 360 HDR light probe')
    p.add_argument('--no-relight', action='store_true', help='Disable TrueDepth 3D normal foreground relighting')
    p.add_argument('--no-compare', action='store_true', help='Skip Before and after.mp4')
    p.add_argument('--no-stabilize', action='store_true', help='Skip optical-flow temporal matte stabilization')
    p.add_argument('--no-verify', action='store_true', help='Skip final frame/audio verification pass')
    p.add_argument('--settled', action='store_true', help='Lock camera for tripod/clamped takes')
    p.add_argument('--no-refine', action='store_true', help='Skip rear-view loop closure and inertial path refinement')
    p.add_argument('--force-solve', action='store_true', help='Re-run 6-DoF rear camera solve')
    p.add_argument('--force-lighting', action='store_true', help='Re-reconstruct 360 HDR light probe')
    p.add_argument('--force-matte', action='store_true', help='Re-run BiRefNet-HR matting from scratch')
    p.add_argument('--force-plates', action='store_true', help='Re-render 3D studio plates')
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    take_path = Path(args.take).resolve()
    take = Take(take_path)
    work = Path(args.work) if args.work else (ROOT / 'Work' / take_path.name)
    work.mkdir(parents=True, exist_ok=True)
    out = Path(args.out)

    # 1. Rear RGB-D + IMU 6-DoF camera tracking + loop-closed inertial refinement
    cam_npz = work / 'camera.npz'
    base_npz = work / 'camera_base.npz'
    needs_solve = args.force_solve or not cam_npz.is_file()
    if needs_solve:
        print('=== Stage 1: Rear LiDAR + IMU 6-DoF Camera Solve ===', flush=True)
        solve.solve(take, work)
        shutil.copy2(cam_npz, base_npz)
    else:
        print(f'=== Stage 1: Using cached 6-DoF camera solve in {cam_npz} ===', flush=True)
    if args.no_refine:
        if base_npz.is_file():
            shutil.copy2(base_npz, cam_npz)
        elif cam_npz.is_file():
            with np.load(cam_npz) as d:
                if 'refinement' in d.files:
                    print('=== Stage 1: Re-solving unrefined base camera path (--no-refine) ===', flush=True)
                    solve.solve(take, work)
                    shutil.copy2(cam_npz, base_npz)
    else:
        has_refined = False
        if cam_npz.is_file() and not needs_solve:
            with np.load(cam_npz) as d:
                has_refined = 'refinement' in d.files
        if needs_solve or not has_refined:
            if not base_npz.is_file() and cam_npz.is_file():
                shutil.copy2(cam_npz, base_npz)
            print('=== Stage 1b: Rear-View Loop Closure & Inertial Refinement ===', flush=True)
            try:
                path_refine.refine(take, work, work)
            except (ValueError, RuntimeError) as exc:
                print(f'WARNING: Loop-closure refinement skipped ({exc}); using base RGB-D + IMU solve.', flush=True)

    # 2. Multi-person TrueDepth-fused BiRefNet-HR matting + 5-frame FB-gated stabilization
    m_params = matte.matte_fingerprint(matte.DEFAULT_BIREFNET, args.side, args.limit, not args.no_stabilize)
    if args.force_matte or not matte.is_cache_valid(work, take.n, m_params):
        print('=== Stage 2: Multi-Person TrueDepth + BiRefNet-HR Matting ===', flush=True)
        matte.produce(take, work, side=args.side, limit=args.limit, force=args.force_matte, stabilize=not args.no_stabilize)
    else:
        print(f'=== Stage 2: Using verified cached {take.n} mattes in {work / "alpha"} ===', flush=True)

    # 2b. Dual-camera 360 HDR light probe (measures window + overhead/wall light directions & Kelvin CCT)
    if not args.no_lighting:
        if args.force_lighting or not (work / 'Lighting.json').is_file() or not (work / 'RealEnv.npy').is_file():
            print('=== Stage 2b: Dual-Camera 360° HDR Light Probe ===', flush=True)
            light_probe.reconstruct_light_probe(take, work, alpha_dir=work / 'alpha')
        else:
            print(f'=== Stage 2b: Using cached 360° HDR light probe in {work / "Lighting.json"} ===', flush=True)

    # 3 & 4. Light-matched 3D Studio render + TrueDepth 3D Normal Relighting + Decontamination + Export
    print('=== Stage 3: Light-Matched 3D Rendering & Optical Compositing ===', flush=True)
    outputs = render_movies(
        take, work, out, args.rooms,
        heading=args.heading,
        grade=not args.no_grade,
        compare=not args.no_compare,
        settled=args.settled,
        wrap=args.wrap,
        relight_fg=not args.no_relight,
        use_lighting=not args.no_lighting,
        blender_engine=args.blender_engine,
        blender_scale=args.blender_scale,
        blender_samples=args.blender_samples,
        fstop=args.fstop,
        focus=args.focus,
        force_plates=args.force_plates,
        save_blend=args.save_blend,
    )

    # 5. Automated output verification
    if not args.no_verify:
        print('=== Stage 4: Output Verification ===', flush=True)
        for f in outputs:
            verify.validate(take, f, full=True)
    print('Done:', ', '.join(str(p) for p in outputs), flush=True)


if __name__ == '__main__':
    main()
