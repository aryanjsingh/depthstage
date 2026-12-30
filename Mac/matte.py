"""Local RGB matting with metric visibility checks and flow stabilization.

Tracks foreground components at comparable depth, including hands which
enter from the frame boundary. Accuracy on additional people depends on
their distance, visibility and the semantic mask.
"""
from pathlib import Path
from functools import lru_cache
import hashlib
import json
import os
import time
import numpy as np
import cv2 as cv
from scipy.ndimage import gaussian_filter1d
import subject
import hair_matte

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BIREFNET = ROOT / 'Models' / 'BiRefNet-HR-Matting'
MATTE_PIPELINE_VERSION = 7


@lru_cache(None)
def disk(r):
    return cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * r + 1,) * 2)


clean = subject.clean_components
fill_far_border = subject.fill_far_border
smooth_depth = subject.smooth_depth
_detect_person_heads = subject.detect_person_heads


class BiRefNetMatte:
    """High-resolution local BiRefNet-HR-Matting (offline)."""

    def __init__(self, model=DEFAULT_BIREFNET, side=1792):
        os.environ['HF_HUB_OFFLINE'] = '1'
        os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')
        import torch
        from transformers import AutoModelForImageSegmentation

        self.torch = torch
        self.device = 'mps' if torch.backends.mps.is_available() else 'cpu'
        self.dtype = torch.float16 if self.device == 'mps' else torch.float32
        self.side = side
        self.net = AutoModelForImageSegmentation.from_pretrained(
            str(model),
            trust_remote_code=True,
            local_files_only=True,
        ).to(self.device, dtype=self.dtype).eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device, dtype=self.dtype).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device, dtype=self.dtype).view(1, 3, 1, 1)

    def _input_size(self, w, h):
        scale = min(1.0, self.side / max(w, h))
        wi = max(64, int(round(w * scale / 32.0)) * 32)
        hi = max(64, int(round(h * scale / 32.0)) * 32)
        return wi, hi

    def __call__(self, bgr):
        torch = self.torch
        h, w = bgr.shape[:2]
        wi, hi = self._input_size(w, h)
        rgb = cv.cvtColor(cv.resize(bgr, (wi, hi), interpolation=cv.INTER_AREA), cv.COLOR_BGR2RGB)
        with torch.inference_mode():
            ten = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(self.device, dtype=self.dtype)
            ten = (ten * (1.0 / 255.0) - self.mean) / self.std
            pred = self.net(ten)[-1].sigmoid()[0, 0].float().cpu().numpy()
        if not np.isfinite(pred).all():
            raise ValueError('Invalid BiRefNet matting output.')
        if (wi, hi) != (w, h):
            pred = cv.resize(pred, (w, h), interpolation=cv.INTER_CUBIC)
        return np.clip(pred, 0.0, 1.0)


def distances_from_raw(take, raw_dir, limit=None):
    """Estimate smooth face-anchored subject depth envelope across 1-3 subjects.

    Computes the median TrueDepth distance per detected person component (rather
    than pooling pixels globally where a closer speaker dominates quadratically),
    anchoring `cuts` on the farthest detected speaker's head so staggered 2-3
    person talking-head shots never veto a slightly farther speaker, while `z0`
    tracks the primary speaker for camera focus.
    """
    if limit is not None:
        return np.full(take.n, float(limit)), np.full(take.n, float(limit) * 0.72)
    ref_far = []
    ref_primary = []
    for i, j in enumerate(take.fdepth):
        z = smooth_depth(take.z('TrueDepth', j))
        a = cv.imread(str(Path(raw_dir) / f'{i:06d}.png'), cv.IMREAD_GRAYSCALE)
        if a is None:
            raise ValueError(f'Missing raw matte at frame {i}.')
        a_z = cv.resize(a, z.shape[::-1], interpolation=cv.INTER_AREA)
        zh, zw = z.shape
        core = (a_z >= 225).astype(np.uint8)
        n_p, lab_p, stats_p, _ = cv.connectedComponentsWithStats(core, connectivity=8)
        min_area = max(120, int(0.015 * zh * zw))
        per_person = []
        for k in range(1, n_p):
            area = int(stats_p[k, cv.CC_STAT_AREA])
            if area < min_area:
                continue
            comp = (lab_p == k)
            cw = int(stats_p[k, cv.CC_STAT_WIDTH])
            wide = np.flatnonzero(comp.sum(axis=1) >= max(10, int(cw * 0.22)))
            if not len(wide):
                continue
            yt, yb = int(wide[0]), int(wide[-1])
            yh_end = min(zh, yt + max(24, int((yb - yt) * 0.42)))
            x0 = max(0, int(stats_p[k, cv.CC_STAT_LEFT]) - 10)
            x1 = min(zw, int(stats_p[k, cv.CC_STAT_LEFT]) + cw + 10)
            h_mask = np.zeros_like(core, dtype=bool)
            h_mask[max(0, yt - 18):yh_end, x0:x1] = True
            vals = z[(z > 0.10) & (z < 2.8) & comp & (a_z >= 235) & h_mask]
            if vals.size >= 80:
                per_person.append((area, float(np.quantile(vals, 0.55))))
        if per_person:
            # Primary speaker = largest in-frame head; farthest speaker sets the metric cut envelope
            per_person.sort(key=lambda item: item[0], reverse=True)
            ref_primary.append(per_person[0][1])
            ref_far.append(max(d for _, d in per_person[:3]))
        else:
            vals = z[(z > 0.10) & (z < 2.8) & (a_z >= 235)]
            d = float(np.quantile(vals, 0.55)) if vals.size > 120 else np.nan
            ref_primary.append(d)
            ref_far.append(d)
    ok = np.flatnonzero(np.isfinite(ref_far))
    if len(ok) < 4:
        raise ValueError('No person in TrueDepth range. Check the front sensor and move closer.')
    z_far = gaussian_filter1d(np.interp(np.arange(take.n), ok, np.array(ref_far)[ok]), take.fps * 0.35, mode='nearest')
    z0 = gaussian_filter1d(np.interp(np.arange(take.n), ok, np.array(ref_primary)[ok]), take.fps * 0.35, mode='nearest')
    # Shoulder-safe gate: >= 19.2 cm behind farthest detected speaker's face median
    cuts = z_far + np.maximum(0.192, 0.32 * z_far)
    return cuts, z0


def fuse_truedepth(alpha_u8, z, cut, bgr=None):
    """Fuse high-res RGB alpha with metric TrueDepth constraints (supports 1-3 people)."""
    h, w = alpha_u8.shape
    a = alpha_u8.astype(np.float32) * (1.0 / 255.0)
    z_med = smooth_depth(z)
    z_clean = fill_far_border(z_med, cut)
    zh, zw = z_clean.shape
    scale = min(zh, zw) / 360.0
    a, support = subject.extend(a, z_med, cut, bgr)
    a_z = cv.resize(a, (zw, zh), interpolation=cv.INTER_AREA)

    # 1. Valid metric far background vs near foreground (closed cleanly to avoid shoulder speckle bites)
    far_raw = (z_clean >= cut).astype(np.uint8)
    far = clean(cv.morphologyEx(far_raw, cv.MORPH_OPEN, disk(1)), 18)
    near_raw = ((z_clean > 0.05) & (z_clean < cut)).astype(np.uint8)
    near = clean(cv.morphologyEx(near_raw, cv.MORPH_CLOSE, disk(4)), 25)

    # 2. Per-person head crown protection (supports 1-3 people, ignores raised fingers)
    core_z = ((near > 0) | (a_z > 0.85)).astype(np.uint8)
    head_zone = _detect_person_heads(core_z)

    r_head = max(4, int(round(11 * scale)))
    r_body = max(1, int(round(1 * scale)))
    protect = np.where(head_zone > 0, cv.dilate(near, disk(r_head)), cv.dilate(near, disk(r_body)))

    # 3. Strict metric far veto + soft-far prop gate for uncertain RGB haze behind cut - 4 cm
    veto_z = ((far > 0) & (protect == 0)).astype(np.uint8)
    solid_rgb_rim = cv.dilate((a_z > 0.88).astype(np.uint8), disk(max(1, int(round(2 * scale)))))
    soft_far = ((z_clean >= cut - 0.04) & (a_z < 0.84) & (head_zone == 0) & (solid_rgb_rim == 0)).astype(np.uint8)
    veto_z = np.maximum(veto_z, soft_far)

    # Hard physical depth jump (> 18 cm beyond cut) outside head_zone (e.g. bed behind wrist
    # or mirror reflection behind a finger): never let body-margin dilation shield confirmed far rooms.
    hard_far_raw = ((z_clean >= cut + 0.18) & (head_zone == 0)).astype(np.uint8)
    hard_far = clean(cv.morphologyEx(hard_far_raw, cv.MORPH_OPEN, disk(1)), 12)

    # Veto dead-border z==0 pixels bordered by far background and away from close foreground
    nodata = (z_clean == 0).astype(np.uint8)
    near_close = ((z_clean > 0.05) & (z_clean < cut - 0.04)).astype(np.uint8)
    veto_z = np.maximum(
        veto_z,
        (nodata & (cv.dilate(np.maximum(veto_z, hard_far), disk(max(4, int(round(10 * scale))))) > 0)
         & (cv.dilate(near_close, disk(max(1, int(round(2 * scale))))) == 0)
         & (head_zone == 0)).astype(np.uint8),
    )

    veto_soft = cv.resize(cv.GaussianBlur(veto_z.astype(np.float32), (0, 0), 1.6 * scale), (w, h), interpolation=cv.INTER_LINEAR)
    veto_hard = cv.resize(cv.GaussianBlur(hard_far.astype(np.float32), (0, 0), 0.75 * scale), (w, h), interpolation=cv.INTER_LINEAR)
    veto = np.maximum(veto_soft, veto_hard)
    fused = a * np.clip(1.0 - veto * 1.30, 0.0, 1.0)

    # 4. Keep small, metric-supported hands as they enter the field of view.
    fused = subject.select_subjects(fused, z_clean, cut, support)

    # 5. Opaque-body haze suppression outside head_zone
    head_full = cv.resize(head_zone, (w, h), interpolation=cv.INTER_NEAREST)
    solid_body = (fused > 0.86).astype(np.uint8)
    r_rim = max(6, int(round(12 * min(h, w) / 1080.0)))
    body_allow = cv.dilate(solid_body, disk(r_rim))
    body_allow[head_full > 0] = 1
    z_up = cv.resize(z_clean, (w, h), interpolation=cv.INTER_NEAREST)
    very_close = ((z_up > 0.05) & (z_up < 0.34)).astype(np.uint8)
    body_allow = np.maximum(body_allow, cv.dilate(very_close, disk(r_rim)))
    fused *= cv.GaussianBlur(body_allow.astype(np.float32), (0, 0), 2.5)

    # 6. Metric near reinforcement ONLY when corroborated by RGB (> 0.22) so foreign close props aren't forced in
    solid_close = cv.erode(((z_clean > 0.06) & (z_clean < cut - 0.14)).astype(np.uint8), disk(max(1, int(round(2 * scale)))))
    solid_close_f = cv.resize(
        cv.GaussianBlur(solid_close.astype(np.float32), (0, 0), 1.5 * scale),
        (w, h),
        interpolation=cv.INTER_LINEAR,
    )
    fused = np.maximum(fused, np.where(a > 0.22, solid_close_f * 0.98, 0.0))

    fused = np.where(fused < 0.012, 0.0, np.where(fused > 0.992, 1.0, fused))
    return np.clip(fused, 0.0, 1.0)


def _warp_with_flow(img, flow):
    h, w = flow.shape[:2]
    mx, my = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv.remap(img, mx + flow[:, :, 0], my + flow[:, :, 1], cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)


def _fb_consistent_warp(dis, g_cur_s, g_nb_s, g_nb, a_nb, flow_scale, fb_sigma=1.25):
    """Backward-warp neighbor alpha with tight forward-backward occlusion gating.

    Rejects occluded/disoccluded regions where forward and backward optical flow
    disagree (> 1.25 px at low res), preventing hair-strand smear & finger ghosts.
    """
    h, w = g_nb.shape
    fl_c2n = dis.calc(g_cur_s, g_nb_s, None)
    fl_n2c = dis.calc(g_nb_s, g_cur_s, None)
    fl_n2c_warped = _warp_with_flow(fl_n2c, fl_c2n)
    fb_err = np.linalg.norm(fl_c2n + fl_n2c_warped, axis=2)
    fb_conf_s = np.exp(-((fb_err / float(fb_sigma)) ** 2))

    fl_full = cv.resize(fl_c2n, (w, h), interpolation=cv.INTER_LINEAR) * (1.0 / flow_scale)
    fb_conf = cv.resize(fb_conf_s, (w, h), interpolation=cv.INTER_LINEAR)
    w_g = _warp_with_flow(g_nb, fl_full)
    w_a = _warp_with_flow(a_nb, fl_full)
    return w_g, w_a, fb_conf


def temporal_stabilize(take, fused_dir, out_dir, flow_scale=0.5):
    """5-frame FB-occlusion-gated DIS optical-flow temporal median + edge stabilizer.

    - Suppresses single-frame and 2-frame interior blob/blanket pops via temporal median
      over flow-aligned, occlusion-checked neighbors [t-2, t-1, t, t+1, t+2].
    - Smooths soft hair/edge chatter without double-edge finger ghosts or chin bites.
    """
    fused_dir = Path(fused_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n = take.n
    dis = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)

    # Pre-cache grayscale half-res + full-res sliding window of up to 5 frames
    frame_gen = take.frames()
    buf = {}  # idx -> (g_full, g_small, a_full)

    def load_frame(idx):
        if idx in buf or idx < 0 or idx >= n:
            return
        bgr = next(frame_gen)
        g = cv.cvtColor(bgr, cv.COLOR_BGR2GRAY)
        h, w = g.shape
        sw, sh = max(64, int(round(w * flow_scale))), max(64, int(round(h * flow_scale)))
        gs = cv.resize(g, (sw, sh), interpolation=cv.INTER_AREA)
        a = cv.imread(str(fused_dir / f'{idx:06d}.png'), cv.IMREAD_GRAYSCALE).astype(np.float32) * (1.0 / 255.0)
        buf[idx] = (g, gs, a)

    # Prime initial lookahead
    for j in range(min(3, n)):
        load_frame(j)

    pops_before = []
    pops_after = []
    t0 = time.monotonic()

    for i in range(n):
        load_frame(i + 2)
        g_cur, gs_cur, a_cur = buf[i]
        # Drop frames older than i-2
        for old_k in [k for k in buf if k < i - 2]:
            del buf[old_k]

        if i == 0 or i == n - 1:
            out_a = a_cur
        else:
            # Warp available neighbors in [-2, -1, +1, +2] with FB occlusion + photometric gating
            warped_as = [a_cur]
            confs = [np.ones_like(a_cur)]
            immediate = []
            for offset in (-2, -1, 1, 2):
                nb_idx = i + offset
                if nb_idx not in buf:
                    continue
                g_nb, gs_nb, a_nb = buf[nb_idx]
                w_g, w_a, fb_c = _fb_consistent_warp(dis, gs_cur, gs_nb, g_nb, a_nb, flow_scale, fb_sigma=1.25)
                # Tight photometric gate (7.5/255) preserves crisp 1px moving hair strands without smear
                photo_c = np.exp(-((np.abs(g_cur.astype(np.float32) - w_g.astype(np.float32)) / 7.5) ** 2))
                c = fb_c * photo_c * (1.0 if abs(offset) == 1 else 0.70)
                warped_as.append(w_a)
                confs.append(c)
                if abs(offset) == 1:
                    immediate.append((w_a, c))

            # 1. Suppress single-frame / 2-frame interior strobe pops while sparing fine hair wisps
            stack_a = np.stack(warped_as, axis=0)
            med_a = np.median(stack_a, axis=0)
            nb_conf_mean = np.mean(np.stack(confs[1:], axis=0), axis=0)
            big_pop = np.clip((np.abs(a_cur - med_a) - 0.20) / 0.22, 0.0, 1.0) * np.clip((nb_conf_mean - 0.28) / 0.30, 0.0, 1.0)
            base_a = a_cur * (1.0 - 0.88 * big_pop) + med_a * (0.88 * big_pop)

            # 2. Strand-preserving sub-pixel edge stabilization on soft hair/silhouette band (t-1, t, t+1)
            if len(immediate) == 2:
                (wp_a, cp), (wn_a, cn) = immediate
                edge_band = cv.dilate(((base_a > 0.012) & (base_a < 0.988)).astype(np.uint8), disk(3)).astype(np.float32)
                w_p = cp * 0.20 * edge_band
                w_n = cn * 0.20 * edge_band
                w_c = np.maximum(0.60, 1.0 - (w_p + w_n))
                out_a = (w_c * base_a + w_p * wp_a + w_n * wn_a) / (w_c + w_p + w_n)
                pops_before.append(float(np.abs(a_cur - 0.5 * (wp_a + wn_a)).mean()))
                pops_after.append(float(np.abs(out_a - 0.5 * (wp_a + wn_a)).mean()))
            else:
                out_a = base_a

            out_a = np.where(out_a < 0.008, 0.0, np.where(out_a > 0.994, 1.0, out_a))
            # Topology has already been checked against this frame's depth.
            # A size-only cutoff would remove fingertips on the image border.
            fg_m = (out_a > .25).astype('uint8')
            ncc, lab, stats, _ = cv.connectedComponentsWithStats(fg_m, connectivity=8)
            if ncc >= 2:
                support = np.bincount(lab.ravel(), weights=(a_cur > .20).ravel(), minlength=ncc)
                area = stats[:, cv.CC_STAT_AREA]
                keep = (area >= .01*out_a.size) | ((support > .12*area) & (area >= 24))
                keep[0] = False
                region = cv.dilate(keep[lab].astype('uint8'), disk(max(4, round(min(out_a.shape)*.008))))
                out_a *= cv.GaussianBlur(region.astype('f'), (0,0), 1.5)

        img = np.rint(np.clip(out_a, 0.0, 1.0) * 255.0).astype(np.uint8)
        f = out_dir / f'{i:06d}.png'
        if not cv.imwrite(str(f), img, [cv.IMWRITE_PNG_COMPRESSION, 2]):
            raise IOError('Could not save ' + str(f))
        if i % 60 == 0 or i + 1 == n:
            print(f'Temporal edge stabilize {i + 1} / {n} in {time.monotonic() - t0:.1f}s', flush=True)

    if pops_before:
        print(
            f'FB-gated optical-flow flicker: before={np.mean(pops_before):.5f} '
            f'-> after={np.mean(pops_after):.5f} ({(1 - np.mean(pops_after) / max(np.mean(pops_before), 1e-9)) * 100:.1f}% reduction)',
            flush=True,
        )
    return out_dir


def matte_fingerprint(model_path, side, limit, stabilize):
    h = hashlib.sha256()
    for p in (Path(__file__).resolve(), Path(subject.__file__).resolve(), Path(hair_matte.__file__).resolve()):
        h.update(p.read_bytes())
    return {
        'version': MATTE_PIPELINE_VERSION,
        'codeHash': h.hexdigest()[:12],
        'model': str(Path(model_path).name),
        'side': int(side),
        'limit': None if limit is None else float(limit),
        'stabilize': bool(stabilize),
        'hairRefiner': str(hair_matte.DEFAULT_VITMATTE.name) if hair_matte.DEFAULT_VITMATTE.is_dir() else None,
        'sam2Anchor': str(hair_matte.DEFAULT_SAM2_CKPT.name) if hair_matte.DEFAULT_SAM2_CKPT.is_file() else None,
    }


def is_cache_valid(work, n_frames, params):
    alpha_dir = Path(work) / 'alpha'
    meta_file = alpha_dir / 'params.json'
    if not meta_file.is_file():
        return False
    try:
        cached = json.loads(meta_file.read_text())
    except Exception:
        return False
    if cached != params:
        return False
    return len(list(alpha_dir.glob('*.png'))) >= n_frames


def produce(take, work, model=None, limit=None, side=1792, force=False, stabilize=True, raw_only=False, priority=None):
    """Run full automatic multi-person TrueDepth-fused BiRefNet-HR video matting."""
    work = Path(work)
    raw_dir = work / 'alpha_raw'
    fused_dir = work / 'alpha_fused'
    out_dir = work / 'alpha'
    raw_dir.mkdir(parents=True, exist_ok=True)
    fused_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    n = take.n
    if np.count_nonzero(np.abs(take.t['front'] - take.t['TrueDepth'][take.fdepth]) > 0.10) > max(2, n // 25):
        raise ValueError('The front depth stream has too many timing gaps to composite accurately.')

    model_path = Path(model) if model else DEFAULT_BIREFNET
    raw_params = {'model': str(model_path.name), 'side': int(side)}
    raw_meta = raw_dir / 'params.json'
    raw_stale = force
    if raw_meta.is_file():
        try:
            if json.loads(raw_meta.read_text()) != raw_params:
                raw_stale = True
        except Exception:
            raw_stale = True

    # Pass 1: BiRefNet-HR-Matting (resumable per frame; invalidated if side/model changes)
    missing = [i for i in range(n) if raw_stale or not (raw_dir / f'{i:06d}.png').is_file()]
    if missing:
        net = BiRefNetMatte(model_path, side=side)
        print(f'BiRefNet-HR-Matting on {net.device} ({len(missing)}/{n} frames, max side={side})', flush=True)
        started = time.monotonic()
        done = 0
        missing_set = set(missing)
        def input_frames():
            if priority:
                first = sorted(missing_set.intersection(priority))
                if first:
                    yield from take.sample_frames(first)
                    missing_set.difference_update(first)
            yield from enumerate(take.frames())
        for i, bgr in input_frames():
            if i not in missing_set:
                continue
            alpha = net(bgr)
            img = np.rint(alpha * 255.0).astype(np.uint8)
            f = raw_dir / f'{i:06d}.png'
            if not cv.imwrite(str(f), img, [cv.IMWRITE_PNG_COMPRESSION, 2]):
                raise IOError('Could not save ' + str(f))
            done += 1
            if done % 20 == 0 or done == len(missing):
                rate = done / max(time.monotonic() - started, 1e-3)
                eta = (len(missing) - done) / max(rate, 1e-3)
                print(f'Raw matte {done} / {len(missing)} (frame {i + 1}/{n}) | {rate:.2f} fps | ETA {eta:.0f}s', flush=True)
        del net
        try:
            import torch
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
        except Exception:
            pass
    raw_meta.write_text(json.dumps(raw_params, indent=2) + '\n')

    if raw_only:
        return raw_dir

    # Pass 2: Face-anchored multi-person TrueDepth metric depth fusion (fingerprinted cache!)
    gates_npy = work / 'depth-gates.npy'
    depth_npy = work / 'subject-depth.npy'
    fused_h = hashlib.sha256()
    for p in (Path(__file__).resolve(), Path(subject.__file__).resolve()):
        fused_h.update(p.read_bytes())
    fused_params = {
        'version': MATTE_PIPELINE_VERSION,
        'fusedHash': fused_h.hexdigest()[:12],
        'raw': raw_params,
        'limit': None if limit is None else float(limit),
    }
    fused_meta = fused_dir / 'params.json'
    fused_stale = force or raw_stale
    if not fused_stale:
        if not (fused_meta.is_file() and gates_npy.is_file() and depth_npy.is_file() and len(list(fused_dir.glob('*.png'))) >= n):
            fused_stale = True
        else:
            try:
                if json.loads(fused_meta.read_text()) != fused_params:
                    fused_stale = True
            except Exception:
                fused_stale = True

    if not fused_stale:
        cuts = np.load(gates_npy)
        z0 = np.load(depth_npy)
        print(f'Using verified cached {n} TrueDepth-fused silhouettes in {fused_dir}', flush=True)
    else:
        cuts, z0 = distances_from_raw(take, raw_dir, limit=limit)
        print('Face-anchored depth gates (metres)', np.round(np.percentile(cuts, [0, 50, 100]), 3), flush=True)
        np.save(gates_npy, cuts)
        np.save(depth_npy, z0)

        started = time.monotonic()
        for i, image in enumerate(take.frames()):
            raw_u8 = cv.imread(str(raw_dir / f'{i:06d}.png'), cv.IMREAD_GRAYSCALE)
            z = take.z('TrueDepth', take.fdepth[i])
            fused = fuse_truedepth(raw_u8, z, cuts[i], bgr=image)
            fused = subject.detail_alpha(fused, image)
            img = np.rint(fused * 255.0).astype(np.uint8)
            dst = fused_dir / f'{i:06d}.png'
            if not cv.imwrite(str(dst), img, [cv.IMWRITE_PNG_COMPRESSION, 2]):
                raise IOError('Could not save ' + str(dst))
        fused_meta.write_text(json.dumps(fused_params, indent=2) + '\n')
        print(f'TrueDepth fusion finished for {n} frames in {time.monotonic() - started:.1f}s', flush=True)

    # Pass 2b: SAM 2.1 temporal target-identity lock (per-stage fingerprinted cache!)
    hair_hash = hashlib.sha256(Path(hair_matte.__file__).resolve().read_bytes()).hexdigest()[:12]
    sam_params = {
        'version': MATTE_PIPELINE_VERSION,
        'hairHash': hair_hash,
        'fused': fused_params,
        'ckpt': str(hair_matte.DEFAULT_SAM2_CKPT.name),
    }
    sam_dir = hair_matte.produce_sam2_masks(
        take, raw_dir, fused_dir, work / 'alpha_sam',
        force=force or fused_stale, expected_params=sam_params,
    )

    # Pass 2c: 1:1 native-resolution gap-aware ViTMatte-B-D646 hair-strand & arm refinement
    refine_src = fused_dir
    if hair_matte.DEFAULT_VITMATTE.is_dir():
        vit_dir = work / 'alpha_vit'
        vit_dir.mkdir(parents=True, exist_ok=True)
        vit_params = {
            'version': MATTE_PIPELINE_VERSION,
            'hairHash': hair_hash,
            'fused': fused_params,
            'sam': sam_params if sam_dir is not None else None,
            'model': str(hair_matte.DEFAULT_VITMATTE.name),
        }
        vit_meta = vit_dir / 'params.json'
        vit_stale = force or fused_stale
        if not vit_stale:
            if not vit_meta.is_file():
                vit_stale = True
            else:
                try:
                    if json.loads(vit_meta.read_text()) != vit_params:
                        vit_stale = True
                except Exception:
                    vit_stale = True
        if vit_stale:
            for old_png in vit_dir.glob('*.png'):
                old_png.unlink(missing_ok=True)
            vit_meta.write_text(json.dumps(vit_params, indent=2) + '\n')

        missing_vit = [i for i in range(n) if not (vit_dir / f'{i:06d}.png').is_file()]
        if missing_vit:
            refiner = hair_matte.ViTMatteRefiner(hair_matte.DEFAULT_VITMATTE)
            print(f'ViTMatte-B-D646 1:1 hair/edge refinement on {refiner.device} ({len(missing_vit)}/{n} frames)', flush=True)
            started = time.monotonic()
            done_v = 0
            miss_set = set(missing_vit)
            for i, image in enumerate(take.frames()):
                if i not in miss_set:
                    continue
                raw_u8 = cv.imread(str(raw_dir / f'{i:06d}.png'), cv.IMREAD_GRAYSCALE)
                af_u8 = cv.imread(str(fused_dir / f'{i:06d}.png'), cv.IMREAD_GRAYSCALE)
                sam_u8 = cv.imread(str(sam_dir / f'{i:06d}.png'), cv.IMREAD_GRAYSCALE) if sam_dir is not None else None
                z = take.z('TrueDepth', take.fdepth[i])
                trimap, _ = hair_matte.build_precision_trimap(image, af_u8, z, float(cuts[i]), sam_u8=sam_u8, raw_u8=raw_u8)
                a_ref = refiner(image, trimap)
                img = np.rint(a_ref * 255.0).astype(np.uint8)
                dst = vit_dir / f'{i:06d}.png'
                if not cv.imwrite(str(dst), img, [cv.IMWRITE_PNG_COMPRESSION, 2]):
                    raise IOError('Could not save ' + str(dst))
                done_v += 1
                if done_v % 25 == 0 or done_v == len(missing_vit):
                    rate = done_v / max(time.monotonic() - started, 1e-3)
                    eta = (len(missing_vit) - done_v) / max(rate, 1e-3)
                    print(f'ViTMatte 1:1 refine {done_v} / {len(missing_vit)} (frame {i + 1}/{n}) | {rate:.2f} fps | ETA {eta:.0f}s', flush=True)
            del refiner
            try:
                import torch
                if torch.backends.mps.is_available():
                    torch.mps.empty_cache()
            except Exception:
                pass
        else:
            print(f'Using verified cached {n} 1:1 ViTMatte-B-D646 hair mattes in {vit_dir}', flush=True)
        vit_meta.write_text(json.dumps(vit_params, indent=2) + '\n')
        refine_src = vit_dir

    # Pass 3: Strand-preserving 5-frame FB-occlusion-gated optical-flow temporal stabilization
    if stabilize and n >= 3:
        temporal_stabilize(take, refine_src, out_dir)
    else:
        for i in range(n):
            src_f = refine_src / f'{i:06d}.png'
            dst_f = out_dir / f'{i:06d}.png'
            if src_f != dst_f:
                dst_f.write_bytes(src_f.read_bytes())

    (out_dir / 'params.json').write_text(json.dumps(matte_fingerprint(model_path, side, limit, stabilize), indent=2) + '\n')
    return out_dir
