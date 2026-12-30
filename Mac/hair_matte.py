"""VFX hair-strand matting and temporal identity lock.

Combines:
1. SAM 2.1 Hiera-Small (Apache 2.0) chunked sequential orientation-safe video
   propagation with linear overlap crossfading — kills single-frame background
   and bedsheet hallucinations without chunk-boundary jump spikes.
2. Smooth, collar-safe, TrueDepth-gated gap-aware trimap construction — never
   hard-clamps 3x3 TrueDepth staircases into ears/necks/sleeves, rejects dark
   close props when both RGB & SAM agree background, preserves z==0 moving
   fingers when SAM & fused agree solid FG, and opens non-skin curl wall gaps.
3. ViTMatte-Base-Distinctions-646 (MIT) sparse 1:1 native-resolution 512x512
   fp16 tiled inference with C1 zero-at-border cosine feathering (zero seams).
"""
from collections import deque
from pathlib import Path
import json
import sys
import tempfile
import time
import cv2 as cv
import numpy as np

import subject

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_VITMATTE = ROOT / 'Models' / 'vitmatte-b-d646'
DEFAULT_SAM2_CKPT = ROOT / 'Models' / 'sam2.1_hiera_small.pt'
DEFAULT_SAM2_PKG = ROOT / 'Models'


def _select_chunk_anchors(raw_dir, fused_dir, start_f, end_f):
    """Pick clean anchor keyframes in [start_f, end_f) where RGB & TrueDepth agree closely."""
    raw_dir = Path(raw_dir)
    fused_dir = Path(fused_dir)
    scores = []
    for i in range(start_f, end_f):
        ar = cv.imread(str(raw_dir / f'{i:06d}.png'), cv.IMREAD_GRAYSCALE)
        af = cv.imread(str(fused_dir / f'{i:06d}.png'), cv.IMREAD_GRAYSCALE)
        if ar is None or af is None:
            continue
        fg_frac = float((af > 200).mean())
        disagree = float(np.abs(ar.astype(np.float32) - af.astype(np.float32)).mean()) / 255.0
        pen = 0.0 if fg_frac >= 0.035 else 0.15
        scores.append((i, disagree + pen, disagree, fg_frac))
    if not scores:
        return []

    mid = start_f + (end_f - start_f) // 2
    first_half = [s for s in scores if s[0] < mid]
    second_half = [s for s in scores if s[0] >= mid]

    anchors = []
    if first_half:
        anchors.append(min(first_half, key=lambda x: x[1])[0])
    if second_half:
        best2 = min(second_half, key=lambda x: x[1])
        if not anchors or (best2[0] != anchors[0] and best2[2] < 0.025):
            anchors.append(best2[0])
    return sorted(set(anchors))


def produce_sam2_masks(take, raw_dir, fused_dir, sam_dir, ckpt=DEFAULT_SAM2_CKPT,
                       chunk_len=120, overlap=12, force=False, expected_params=None):
    """Run chunked sequential orientation-safe SAM 2.1 propagation with overlap crossfade.

    Decodes frames strictly sequentially via `take.frames()` (honoring `take.rot['front']`
    and disabling auto-orientation drift), saves linear-crossfaded probabilities to
    `sam_dir/{i:06d}.png`, and validates `sam_dir/params.json` when `expected_params` is set.
    """
    sam_dir = Path(sam_dir)
    sam_dir.mkdir(parents=True, exist_ok=True)
    meta_file = sam_dir / 'params.json'
    n = take.n

    stale = bool(force)
    if expected_params is not None and not stale:
        if not meta_file.is_file():
            stale = True
        else:
            try:
                if json.loads(meta_file.read_text()) != expected_params:
                    stale = True
            except Exception:
                stale = True

    if not stale and len(list(sam_dir.glob('*.png'))) >= n:
        print(f'Using cached {n} SAM 2.1 temporal masks in {sam_dir}', flush=True)
        return sam_dir

    ckpt = Path(ckpt)
    if not ckpt.is_file():
        print(f'SAM 2.1 checkpoint missing at {ckpt}; skipping temporal SAM anchor.', flush=True)
        return None

    try:
        import torch
        if str(DEFAULT_SAM2_PKG) not in sys.path:
            sys.path.insert(0, str(DEFAULT_SAM2_PKG))
        from sam2.build_sam import build_sam2_video_predictor
    except ImportError as exc:
        print(f'WARNING: SAM 2.1 dependencies unavailable ({exc}); install DepthStage/Mac/requirements.txt to enable.', flush=True)
        return None

    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    pred = build_sam2_video_predictor('configs/sam2.1/sam2.1_hiera_s.yaml', str(ckpt), device=device)

    step = max(24, chunk_len - overlap)
    chunks = [(s0, min(n, s0 + chunk_len)) for s0 in range(0, n, step)]
    t0 = time.monotonic()
    print(f'SAM 2.1 temporal identity lock on {device} ({n} frames, {len(chunks)} chunks of {chunk_len}f)', flush=True)

    # Stream through take.frames() ONCE sequentially with a small rolling ring buffer
    # (100% immune to HEVC random-seek drift and container rotation mismatches!)
    ring = deque()  # tuples of (frame_idx, bgr_u8)
    frame_iter = enumerate(take.frames())
    next_idx = 0

    def ensure_up_to(end_exclusive):
        nonlocal next_idx
        while next_idx < end_exclusive:
            idx, fr = next(frame_iter)
            ring.append((idx, fr))
            next_idx = idx + 1

    try:
        for c_idx, (s0, e0) in enumerate(chunks):
            needs_chunk = stale or any(not (sam_dir / f'{k:06d}.png').is_file() for k in range(s0, e0))
            ensure_up_to(e0)
            while ring and ring[0][0] < s0:
                ring.popleft()
            if not needs_chunk:
                continue

            anchors = _select_chunk_anchors(raw_dir, fused_dir, s0, e0)
            if not anchors:
                continue

            with tempfile.TemporaryDirectory(prefix='depthstage_sam2_') as tmp:
                tdir = Path(tmp)
                for idx, fr in ring:
                    if s0 <= idx < e0:
                        cv.imwrite(str(tdir / f'{idx - s0:05d}.jpg'), fr, [int(cv.IMWRITE_JPEG_QUALITY), 92])

                ctx = torch.autocast('mps', dtype=torch.float16) if device == 'mps' else torch.no_grad()
                with torch.inference_mode(), ctx:
                    state = pred.init_state(video_path=str(tdir))
                    for anc in anchors:
                        af = cv.imread(str(Path(fused_dir) / f'{anc:06d}.png'), cv.IMREAD_GRAYSCALE)
                        seed = (af > 215).astype(np.uint8)
                        if seed.sum() < 100:
                            continue
                        pred.add_new_mask(inference_state=state, frame_idx=anc - s0, obj_id=1, mask=seed)

                    chunk_probs = {}
                    for f_idx, obj_ids, mask_logits in pred.propagate_in_video(state, start_frame_idx=anchors[0] - s0):
                        chunk_probs[s0 + f_idx] = torch.sigmoid(mask_logits[0, 0]).float().cpu().numpy()

                    need_reverse = anchors[0] > s0
                    if not need_reverse and len(anchors) >= 2:
                        m0 = cv.imread(str(Path(fused_dir) / f'{anchors[0]:06d}.png'), cv.IMREAD_GRAYSCALE) > 128
                        m1 = cv.imread(str(Path(fused_dir) / f'{anchors[-1]:06d}.png'), cv.IMREAD_GRAYSCALE) > 128
                        inter = float((m0 & m1).sum())
                        union = float((m0 | m1).sum()) + 1.0
                        if (m1.sum() > m0.sum() * 1.25) or (inter / union < 0.25):
                            need_reverse = True
                    if need_reverse and anchors[-1] > s0:
                        for f_idx, obj_ids, mask_logits in pred.propagate_in_video(
                            state, start_frame_idx=anchors[-1] - s0, reverse=True
                        ):
                            gi = s0 + f_idx
                            p = torch.sigmoid(mask_logits[0, 0]).float().cpu().numpy()
                            chunk_probs[gi] = np.maximum(chunk_probs[gi], p) if gi in chunk_probs else p
                    pred.reset_state(state)

                # Linear crossfade across chunk overlap to prevent boundary step jumps!
                for gi in range(s0, e0):
                    if gi not in chunk_probs:
                        continue
                    p_new = chunk_probs[gi]
                    out_f = sam_dir / f'{gi:06d}.png'
                    if c_idx > 0 and gi < s0 + overlap and out_f.is_file():
                        prev_u8 = cv.imread(str(out_f), cv.IMREAD_GRAYSCALE)
                        if prev_u8 is not None and prev_u8.shape == p_new.shape:
                            w_blend = float(gi - s0 + 0.5) / float(max(overlap, 1))
                            p_new = (1.0 - w_blend) * (prev_u8.astype(np.float32) * (1.0 / 255.0)) + w_blend * p_new
                    u8 = np.rint(np.clip(p_new, 0.0, 1.0) * 255.0).astype(np.uint8)
                    cv.imwrite(str(out_f), u8, [cv.IMWRITE_PNG_COMPRESSION, 2])

            if device == 'mps':
                torch.mps.empty_cache()
            print(f'SAM 2.1 chunk {c_idx + 1}/{len(chunks)} (frames {s0}-{e0 - 1}, anchors={anchors}) in {time.monotonic() - t0:.1f}s', flush=True)

        if expected_params is not None:
            meta_file.write_text(json.dumps(expected_params, indent=2) + '\n')
    finally:
        del pred
        if device == 'mps':
            torch.mps.empty_cache()
    return sam_dir


def build_precision_trimap(bgr, alpha_fused_u8, z, cut, sam_u8=None, raw_u8=None):
    """Build a collar-safe, gap-aware, TrueDepth + SAM-2.1 precision trimap.

    Guarantees:
    1. Smooth anti-aliased silhouettes (never hard-clamps 3x3 TrueDepth staircases
       into ears, necks, or sleeves).
    2. Rejects close inanimate props (e.g. dark backpacks/beds) when both SAM 2.1
       and BiRefNet agree background.
    3. Preserves moving z==0 finger interiors when both SAM 2.1 and alpha_fused
       confirm solid foreground.
    4. Opens non-skin real-wall pockets trapped inside outer hair curls into UNKNOWN
       while keeping warm skin (forehead/ears/cheeks) strictly protected.
    """
    h, w = alpha_fused_u8.shape
    a_fused = alpha_fused_u8.astype(np.float32) * (1.0 / 255.0)
    raw_f = (raw_u8.astype(np.float32) * (1.0 / 255.0)) if (raw_u8 is not None and raw_u8.shape == (h, w)) else None
    z_med = subject.smooth_depth(z)
    z_clean = subject.fill_far_border(z_med, cut)
    zh, zw = z_clean.shape
    scale = min(h, w) / 1080.0

    # 1. Fuse SAM 2.1 temporal silhouette FIRST so leaked close props (sam=0 & raw=0)
    #    never get mistaken for a second person's head or left in FG!
    far_raw_z = (z_clean >= cut + 0.06).astype(np.uint8)
    far_raw_z = subject.clean_components(cv.morphologyEx(far_raw_z, cv.MORPH_OPEN, subject.ellipse(1)), 10)
    near_z = ((z_clean > 0.05) & (z_clean < cut)).astype(np.uint8)
    ultra_near_z = ((z_clean > 0.05) & (z_clean < 0.34)).astype(np.uint8)

    sam_f = (sam_u8.astype(np.float32) * (1.0 / 255.0)) if (sam_u8 is not None and sam_u8.shape == (h, w)) else None
    sam_active = False
    if sam_f is not None:
        very_close_full = cv.resize(ultra_near_z.astype(np.float32), (w, h), interpolation=cv.INTER_LINEAR) > 0.5
        fused_fg_cnt = float((a_fused > 0.5).sum())
        sam_overlap = float(((sam_f > 0.5) & (a_fused > 0.5)).sum()) / max(fused_fg_cnt, 1.0)
        if sam_overlap >= 0.35:
            sam_active = True
            rgb_supported_close = very_close_full & ((raw_f >= 0.15) if raw_f is not None else True)
            far_loose = cv.resize(cv.erode(far_raw_z, subject.ellipse(3)).astype(np.float32), (w, h), interpolation=cv.INTER_LINEAR) > 0.55
            body_base = np.where((sam_f < 0.20) & (~rgb_supported_close), np.minimum(a_fused, sam_f), a_fused)
            body_base = np.where((sam_f > 0.85) & (~far_loose), np.maximum(body_base, sam_f), body_base)
        else:
            body_base = a_fused
    else:
        body_base = a_fused

    # 2. Head zone detection (1-3 people, excluding raised fingers & already-rejected props)
    a_z = cv.resize(body_base, (zw, zh), interpolation=cv.INTER_AREA)
    core_z = ((a_z > 0.80) & ((near_z > 0) | (z_clean <= 0.05) | (a_z > 0.90))).astype(np.uint8)
    head_z = subject.detect_person_heads(core_z)
    head = cv.resize(head_z, (w, h), interpolation=cv.INTER_NEAREST) > 0

    # 3. Smooth, deeply-eroded TrueDepth far background (NEVER 1px INTER_NEAREST staircase!)
    far_bg_z = ((z_clean >= cut + 0.06) & (head_z == 0)).astype(np.uint8)
    far_bg_z = subject.clean_components(cv.morphologyEx(far_bg_z, cv.MORPH_OPEN, subject.ellipse(1)), 10)
    far_safe_z = cv.erode(far_bg_z, subject.ellipse(3)).astype(np.float32)
    far_strict = cv.resize(far_safe_z, (w, h), interpolation=cv.INTER_LINEAR) > 0.55

    ir_shadow_z = (
        (z_clean <= 0.05)
        & (cv.dilate(far_bg_z, subject.ellipse(6)) > 0)
        & (cv.dilate(ultra_near_z, subject.ellipse(3)) == 0)
    ).astype(np.uint8)
    valid_fg_z = ((z_clean > 0.05) & (z_clean < cut - 0.02)) | ((z_clean <= 0.05) & (ir_shadow_z == 0))
    fg_depth_ok = cv.resize(cv.erode(valid_fg_z.astype(np.uint8), subject.ellipse(2)).astype(np.float32), (w, h), interpolation=cv.INTER_LINEAR) > 0.5
    near_strict = cv.resize(cv.erode(near_z, subject.ellipse(1)).astype(np.float32), (w, h), interpolation=cv.INTER_LINEAR) > 0.5
    if sam_active:
        both_solid = ((sam_f > 0.85) & (a_fused > 0.90)).astype(np.uint8)
        both_solid_ero = cv.erode(both_solid, subject.ellipse(max(3, int(round(5 * scale))))) > 0
        fg_depth_ok = fg_depth_ok | both_solid_ero

    # 4. Collar-safe body trimap: keep an explicit UNKNOWN transition collar around body_base
    #    so far_strict NEVER stamps 3x3 TrueDepth staircases into ears, necks, or sleeves!
    r_fg_b = max(3, int(round(6 * scale)))
    r_bg_b = max(4, int(round(7 * scale)))
    solid_body = (body_base > 0.92).astype(np.uint8)
    clear_body = (body_base < 0.04).astype(np.uint8)
    body_collar = cv.dilate((body_base > 0.05).astype(np.uint8), subject.ellipse(r_bg_b)) > 0

    fg_body = (cv.erode(solid_body, subject.ellipse(r_fg_b)) > 0) & fg_depth_ok
    bg_body = (cv.erode(clear_body, subject.ellipse(r_bg_b)) > 0) | (far_strict & (~body_collar) & (~near_strict))

    # 5. Hair crown trimap: wispy outer halo (18px) + non-skin bright real-wall curl gap opener!
    solid_hair = (a_fused > 0.94).astype(np.uint8)
    clear_hair = (a_fused < 0.03).astype(np.uint8)
    fg_hair_erode = cv.erode(solid_hair, subject.ellipse(max(6, int(round(12 * scale))))) > 0
    bg_hair = cv.erode(clear_hair, subject.ellipse(max(8, int(round(18 * scale))))) > 0

    bg_rgb = bgr.astype(np.float32) * (1.0 / 255.0)
    bg_mask_f = (a_fused < 0.02).astype(np.float32)
    sw, sh = max(16, w // 4), max(16, h // 4)
    bm_s = cv.resize(bg_mask_f, (sw, sh), interpolation=cv.INTER_AREA)
    bi_s = cv.resize(bg_rgb * bg_mask_f[:, :, None], (sw, sh), interpolation=cv.INTER_AREA)
    ks = max(9, int(round(25 * scale)) | 1)
    bm_b = cv.GaussianBlur(bm_s, (ks, ks), ks * 0.35)
    bi_b = cv.GaussianBlur(bi_s, (ks, ks), ks * 0.35)
    b_est = cv.resize(bi_b / np.maximum(bm_b[:, :, None], 1e-4), (w, h), interpolation=cv.INTER_LINEAR)
    b_valid = cv.resize((bm_b > 0.02).astype(np.float32), (w, h), interpolation=cv.INTER_LINEAR) > 0.3

    # Exclude warm skin (forehead/ears/cheeks/raised fingers) from both wall_gap AND wide 18px hair halo
    # so raised fingers (f143) and ears never suffer a horizontal head/body trimap seam!
    skin = cv.dilate(subject.warm_skin_mask(bgr), subject.ellipse(max(4, int(round(8 * scale))))) > 0
    hair_region = head & (~skin)
    hair_shell = hair_region & (~(cv.erode(solid_hair, subject.ellipse(max(12, int(round(42 * scale))))) > 0))
    luma_img = 0.114 * bg_rgb[:, :, 0] + 0.587 * bg_rgb[:, :, 1] + 0.299 * bg_rgb[:, :, 2]
    luma_bg = 0.114 * b_est[:, :, 0] + 0.587 * b_est[:, :, 1] + 0.299 * b_est[:, :, 2]
    color_dist = np.linalg.norm(bg_rgb - b_est, axis=2)
    wall_gap = hair_shell & b_valid & (luma_bg > 0.30) & (
        (color_dist < 0.28) | ((luma_img > 0.34) & (luma_img > luma_bg - 0.36))
    )
    wall_gap = (cv.dilate(wall_gap.astype(np.uint8), subject.ellipse(max(2, int(round(3 * scale))))) > 0) & (~skin)
    fg_hair = fg_hair_erode & (~wall_gap)

    fg = np.where(hair_region, fg_hair, fg_body)
    bg = np.where(hair_region, bg_hair, bg_body)
    fg = fg & (~bg)

    trimap = np.full((h, w), 128, dtype=np.uint8)
    trimap[bg] = 0
    trimap[fg] = 255
    return trimap, head


def tile_blend_window(ch, cw, overlap, touch_top, touch_bot, touch_left, touch_right):
    """C1-continuous raised-cosine feather window: 0.0 at interior seams, 1.0 at image borders."""
    ov = max(8, int(overlap))
    wy = np.ones(ch, dtype=np.float32)
    wx = np.ones(cw, dtype=np.float32)
    ramp = 0.5 - 0.5 * np.cos(np.pi * (np.arange(ov, dtype=np.float32) + 0.5) / float(ov))
    if not touch_top:
        n = min(ov, ch)
        wy[:n] = np.minimum(wy[:n], ramp[:n])
    if not touch_bot:
        n = min(ov, ch)
        wy[ch - n:] = np.minimum(wy[ch - n:], ramp[:n][::-1])
    if not touch_left:
        n = min(ov, cw)
        wx[:n] = np.minimum(wx[:n], ramp[:n])
    if not touch_right:
        n = min(ov, cw)
        wx[cw - n:] = np.minimum(wx[cw - n:], ramp[:n][::-1])
    return np.outer(wy, wx)


class ViTMatteRefiner:
    """Sparse 1:1 native-resolution ViTMatte-B-D646 refiner with zero-seam C1 tiling."""

    def __init__(self, model_path=DEFAULT_VITMATTE, tile=512, overlap=96):
        import os
        os.environ['HF_HUB_OFFLINE'] = '1'
        os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')
        import torch
        from transformers import VitMatteForImageMatting

        self.torch = torch
        self.device = 'mps' if torch.backends.mps.is_available() else 'cpu'
        self.dtype = torch.float16 if self.device == 'mps' else torch.float32
        self.tile = int(tile)
        self.overlap = int(overlap)
        self.net = VitMatteForImageMatting.from_pretrained(
            str(model_path),
            local_files_only=True,
        ).to(self.device, dtype=self.dtype).eval()

    def _tile_spans(self, a0, a1, lim):
        tile = self.tile
        stride = max(64, tile - self.overlap)
        if a1 - a0 <= tile:
            s = max(0, min(lim - tile, (a0 + a1 - tile) // 2))
            return [s]
        pts = list(range(a0, max(a0 + 1, a1 - tile + 1), stride))
        if pts[-1] + tile < a1:
            pts.append(max(0, min(lim - tile, a1 - tile)))
        return sorted(set(max(0, min(lim - tile, p)) for p in pts))

    def __call__(self, bgr, trimap):
        torch = self.torch
        h, w = trimap.shape
        ys_u, xs_u = np.where(trimap == 128)
        if not len(xs_u):
            return trimap.astype(np.float32) * (1.0 / 255.0)

        rgb = cv.cvtColor(bgr, cv.COLOR_BGR2RGB).astype(np.float32) * (1.0 / 255.0)
        tri_f = trimap.astype(np.float32) * (1.0 / 255.0)
        acc = np.zeros((h, w), dtype=np.float32)
        wgt = np.zeros((h, w), dtype=np.float32)

        pad = 36
        bx0 = max(0, int(xs_u.min()) - pad)
        by0 = max(0, int(ys_u.min()) - pad)
        bx1 = min(w, int(xs_u.max()) + pad + 1)
        by1 = min(h, int(ys_u.max()) + pad + 1)
        ys = self._tile_spans(by0, by1, h)
        xs = self._tile_spans(bx0, bx1, w)
        tile = self.tile

        tiles_inp = []
        coords = []
        for yi, y0 in enumerate(ys):
            y1 = min(h, y0 + tile)
            for xi, x0 in enumerate(xs):
                x1 = min(w, x0 + tile)
                if not np.any(trimap[y0:y1, x0:x1] == 128):
                    continue
                ch, cw = y1 - y0, x1 - x0
                im_c = (rgb[y0:y1, x0:x1] - 0.5) / 0.5
                tr_c = tri_f[y0:y1, x0:x1]
                if ch < tile or cw < tile:
                    im_c = np.pad(im_c, ((0, tile - ch), (0, tile - cw), (0, 0)), mode='reflect')
                    tr_c = np.pad(tr_c, ((0, tile - ch), (0, tile - cw)), mode='edge')
                tiles_inp.append(np.concatenate([im_c.transpose(2, 0, 1), tr_c[None]], axis=0))
                coords.append((
                    y0, y1, x0, x1, ch, cw,
                    yi == 0, yi == len(ys) - 1, xi == 0, xi == len(xs) - 1,
                ))

        if tiles_inp:
            with torch.inference_mode():
                for b0 in range(0, len(tiles_inp), 4):
                    batch = torch.from_numpy(np.stack(tiles_inp[b0:b0 + 4], axis=0)).to(self.device, dtype=self.dtype)
                    preds = self.net(pixel_values=batch).alphas[:, 0].float().cpu().numpy()
                    for k_i, (y0, y1, x0, x1, ch, cw, t_top, t_bot, t_left, t_right) in enumerate(coords[b0:b0 + 4]):
                        p = np.clip(preds[k_i, :ch, :cw], 0.0, 1.0)
                        ww = tile_blend_window(ch, cw, self.overlap, t_top, t_bot, t_left, t_right)
                        acc[y0:y1, x0:x1] += p * ww
                        wgt[y0:y1, x0:x1] += ww

        out = np.where(wgt > 1e-6, acc / np.maximum(wgt, 1e-6), tri_f)
        out[trimap == 0] = 0.0
        out[trimap == 255] = 1.0
        out = np.where(out < 0.006, 0.0, np.where(out > 0.994, 1.0, out))
        return np.clip(out, 0.0, 1.0)
