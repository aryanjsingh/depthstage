"""Reconstruct a calibrated 360-degree HDR world light probe from dual iPhone cameras.

Projects both the rear camera (which directly observes the light sources illuminating
the speaker's face) and the background pixels of the front camera into linear relative
radiance using per-frame hardware exposure * ISO and the solved 6-DoF camera trajectory.

Outputs `Lighting.json`, a 360x180 linear HDR float32 probe (`RealEnv.npy`), and a
diagnostic visualization (`LightProbe.jpg`). No rear RGB is ever exported into user videos.
"""
from pathlib import Path
import argparse
import json
import math
import time

import cv2 as cv
import numpy as np

from streams import Take
from calibration import Lens

# DepthStage world (right, down, forward) -> Blender world (right, forward, up)
W_RT_TO_BL = np.array([
    [1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0],
    [0.0, -1.0, 0.0],
], dtype=np.float64)


def srgb_to_linear(img_u8):
    x = np.clip(img_u8.astype(np.float32) * (1.0 / 255.0), 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(np.float32)


def linear_to_srgb(x):
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(np.maximum(x, 1e-8), 1.0 / 2.4) - 0.055).astype(np.float32)


def rgb_to_cct(rgb):
    """Estimate Correlated Color Temperature (Kelvin) from linear RGB via McCamy's approximation."""
    r, g, b = [float(max(v, 1e-6)) for v in rgb]
    # sRGB linear -> CIE XYZ (D65)
    X = 0.4124564 * r + 0.3575761 * g + 0.1804375 * b
    Y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b
    Z = 0.0193339 * r + 0.1191920 * g + 0.9503041 * b
    denom = max(X + Y + Z, 1e-6)
    x = X / denom
    y = Y / denom
    dy = 0.1858 - y
    if abs(dy) < 1e-4:
        dy = -1e-4 if dy <= 0 else 1e-4
    n = (x - 0.3320) / dy
    cct = 449.0 * (n ** 3) + 3525.0 * (n ** 2) + 6823.3 * n + 5520.33
    return float(np.clip(cct, 2200.0, 10000.0))


def cct_to_linear_rgb(kelvin):
    """Convert Kelvin color temperature (2200K-10000K) to normalized linear RGB light tint."""
    t = float(np.clip(kelvin, 2200.0, 10000.0)) / 100.0
    if t <= 66.0:
        r = 1.0
        g = np.clip((99.4708025861 * math.log(max(t, 1.0)) - 161.1195681661) / 255.0, 0.0, 1.0)
        b = 0.0 if t <= 19.0 else np.clip((138.5177312231 * math.log(t - 10.0) - 305.0447927307) / 255.0, 0.0, 1.0)
    else:
        r = np.clip((329.698727446 * ((t - 60.0) ** -0.1332047592)) / 255.0, 0.0, 1.0)
        g = np.clip((288.1221695283 * ((t - 60.0) ** -0.0755148492)) / 255.0, 0.0, 1.0)
        b = 1.0
    srgb = np.array([r, g, b], dtype=np.float32)
    lin = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    return (lin / max(float(lin.max()), 1e-6)).astype(np.float32)


def sh_basis(dirs):
    """Evaluate real 2nd-order spherical harmonics Y_0..Y_8 for unit vectors (..., 3) in (x, y, z)."""
    x = dirs[..., 0]
    y = dirs[..., 1]
    z = dirs[..., 2]
    return np.stack([
        np.full_like(x, 0.28209479),             # Y_0,0
        0.48860251 * y,                           # Y_1,-1
        0.48860251 * z,                           # Y_1,0
        0.48860251 * x,                           # Y_1,1
        1.09254843 * x * y,                       # Y_2,-2
        1.09254843 * y * z,                       # Y_2,-1
        0.31539157 * (3.0 * z * z - 1.0),         # Y_2,0
        1.09254843 * x * z,                       # Y_2,1
        0.54627422 * (x * x - y * y),             # Y_2,2
    ], axis=-1).astype(np.float32)


def equirect_directions(h, w):
    """Unit direction vectors in Blender world (x right, y forward, z up) for HxW equirectangular map.

    Matches Blender's Environment Texture mapping:
      u in [0, 1] -> azimuth phi = (u - 0.5) * 2*pi (u=0.5 -> +X, u=0.75 -> +Y, u=0.25 -> -Y)
      v in [0, 1] -> polar theta = v * pi (v=0 -> +Z zenith, v=1 -> -Z nadir)
    """
    u = (np.arange(w, dtype=np.float64) + 0.5) / w
    v = (np.arange(h, dtype=np.float64) + 0.5) / h
    uu, vv = np.meshgrid(u, v)
    phi = (uu - 0.5) * 2.0 * np.pi
    theta = vv * np.pi
    sin_t = np.sin(theta)
    dx = sin_t * np.cos(phi)
    dy = sin_t * np.sin(phi)
    dz = np.cos(theta)
    dirs = np.stack([dx, dy, dz], axis=-1).astype(np.float32)
    # Solid angle weight dOmega = sin(theta) * dtheta * dphi
    d_omega = (sin_t * (np.pi / h) * (2.0 * np.pi / w)).astype(np.float32)
    return dirs, d_omega


def dirs_to_equirect_uv(dirs, h, w):
    """Map unit vectors (..., 3) in Blender world coords to equirectangular (u_px, v_px)."""
    x = dirs[..., 0]
    y = dirs[..., 1]
    z = np.clip(dirs[..., 2], -1.0, 1.0)
    phi = np.arctan2(y, x)                      # [-pi, pi]
    theta = np.arccos(z)                        # [0, pi]
    u = (phi / (2.0 * np.pi) + 0.5) * w
    v = (theta / np.pi) * h
    ix = np.floor(u).astype(np.int32) % w
    iy = np.clip(np.floor(v).astype(np.int32), 0, h - 1)
    return ix, iy


def fit_sh_from_equirect(env_rgb, d_omega=None):
    """Project an HxWx3 linear RGB equirectangular map onto 9-band Lambertian SH irradiance coeffs (9, 3)."""
    h, w = env_rgb.shape[:2]
    dirs, dw = equirect_directions(h, w)
    if d_omega is not None:
        dw = d_omega
    Y = sh_basis(dirs)  # (H, W, 9)
    # Radiance SH coefficients L_lm = integral L(w) Y_lm(w) dOmega
    L = np.einsum('hwc,hwk,hw->kc', env_rgb.astype(np.float64), Y.astype(np.float64), dw.astype(np.float64))
    # Multiply by Ramamoorthi-Hanrahan Lambertian cosine-lobe convolution factors (A_0=pi, A_1=2pi/3, A_2=pi/4)
    A = np.array([np.pi, 2 * np.pi / 3, 2 * np.pi / 3, 2 * np.pi / 3,
                  np.pi / 4, np.pi / 4, np.pi / 4, np.pi / 4, np.pi / 4], dtype=np.float64)
    return (L * A[:, None]).astype(np.float32)


def eval_sh_irradiance(sh_irr, normals):
    """Evaluate Lambertian RGB irradiance E(n) from 9x3 irradiance SH coefficients for unit normals (..., 3)."""
    Y = sh_basis(normals)
    E = np.einsum('...k,kc->...c', Y, sh_irr)
    return np.maximum(E, 1e-4).astype(np.float32)


def rotate_env_heading(env_rgb, heading_deg):
    """Rotate an equirectangular environment map around +Z (up) by heading_deg degrees CCW."""
    h, w = env_rgb.shape[:2]
    shift_px = int(round((heading_deg / 360.0) * w)) % w
    return np.roll(env_rgb, shift_px, axis=1)


def _fill_equirect_holes(env, weight):
    """Fill unobserved polar caps / gaps smoothly via multi-scale push-pull on the sphere."""
    h, w = env.shape[:2]
    out = env.copy()
    mask = (weight > 1e-6).astype(np.float32)
    if mask.mean() > 0.999:
        return out
    # Horizontal wrap padding so seam at +-180 deg blends smoothly
    pad = 16
    c_num = np.pad(out * mask[:, :, None], ((0, 0), (pad, pad), (0, 0)), mode='wrap')
    w_den = np.pad(mask, ((0, 0), (pad, pad)), mode='wrap')
    filled = np.zeros_like(c_num)
    rem = w_den < 1e-5
    cur_c, cur_w = c_num.copy(), w_den.copy()
    for sigma in (2.0, 5.0, 12.0, 28.0):
        bc = cv.GaussianBlur(cur_c, (0, 0), sigma)
        bw = cv.GaussianBlur(cur_w, (0, 0), sigma)
        valid = bw > 1e-4
        take_now = rem & valid
        if np.any(take_now):
            filled[take_now] = bc[take_now] / bw[take_now, None]
            rem[take_now] = False
        if not np.any(rem):
            break
    if np.any(rem):
        mean_col = out[mask > 1e-6].mean(axis=0) if np.any(mask > 1e-6) else np.ones(3, dtype=np.float32)
        filled[rem] = mean_col
    filled = filled[:, pad:-pad]
    return np.where(mask[:, :, None] > 1e-6, out, filled).astype(np.float32)


def reconstruct_light_probe(take, work, alpha_dir=None, eq_h=96, eq_w=192, stride=6):
    """Build a 360x180 linear HDR world light probe in Blender base coordinates (+X right, +Y fwd, +Z up).

    Combines:
      - Rear camera frames (observes the light sources in front of the speaker's face!)
      - Front camera background pixels where alpha < 0.05 (observes lights behind the speaker!)
    De-exposes both streams into linear relative radiance via hardware `exposure * iso`,
    cross-calibrating rear-to-front radiometric gain on overlapping world view directions.
    """
    t0 = time.monotonic()
    work = Path(work)
    with np.load(work / 'camera.npz') as cam:
        Rf = cam['R'].astype(np.float64)
        Rb = cam['backR'].astype(np.float64)

    def _accumulate(side, R_arr, use_alpha=False):
        n_frames = len(R_arr)
        idxs = list(range(0, n_frames, max(1, stride)))
        lens = Lens(take, side)
        w_full, h_full = take.size(side)
        # Subsample camera pixels at 160x90 for fast, noise-free spherical binning
        sw = 160
        sh = max(64, int(round(sw * h_full / w_full)))
        xs, ys = np.meshgrid(
            (np.arange(sw, dtype=np.float64) + 0.5) * (w_full / sw),
            (np.arange(sh, dtype=np.float64) + 0.5) * (h_full / sh),
        )
        uv_grid = np.stack([xs, ys], axis=-1).reshape(-1, 2)

        acc_rgb = np.zeros((eq_h, eq_w, 3), dtype=np.float64)
        acc_w = np.zeros((eq_h, eq_w), dtype=np.float64)
        events = take.e[side]
        k_arr = take.k[side]

        for i, bgr in take.sample_frames(idxs, name=side):
            ev_rec = events[i] if i < len(events) else {}
            exp_s = float(ev_rec.get('exposure', 0.0))
            iso_v = float(ev_rec.get('iso', 0.0))
            if exp_s <= 1e-6 or iso_v <= 1.0:
                continue
            ev_gain = exp_s * iso_v  # proportional to camera exposure sensitivity

            small = cv.resize(bgr, (sw, sh), interpolation=cv.INTER_AREA)
            lin_rgb = srgb_to_linear(small[:, :, ::-1]).reshape(-1, 3)

            # True Debevec-style HDR weighting: strongly prefer well-exposed unsaturated observations
            # (never let clipped 1/50s long exposures wash down true 1/1100s bright window radiance!)
            max_ch = lin_rgb.max(axis=1)
            sat_w = np.where(max_ch > 0.93, 0.02, np.where(max_ch > 0.85, 0.35, 1.0)).astype(np.float64)
            dark_w = np.where(max_ch < 0.008, 0.15, 1.0).astype(np.float64)
            # Short-exposure (low ev_gain) frames carry unclipped true radiance for bright portals
            hdr_pref = 1.0 / max(ev_gain, 0.04)
            pix_w = sat_w * dark_w * np.where(max_ch > 0.25, np.minimum(hdr_pref, 12.0), 1.0)

            if use_alpha and alpha_dir is not None:
                ap = Path(alpha_dir) / f'{i:06d}.png'
                if ap.is_file():
                    a = cv.imread(str(ap), cv.IMREAD_GRAYSCALE)
                    if a is not None:
                        a_s = cv.resize(a, (sw, sh), interpolation=cv.INTER_AREA).reshape(-1)
                        # Strictly pure background pixels only (never include speaker skin/hair!)
                        pix_w *= (a_s < 12).astype(np.float64)

            keep = pix_w > 0.05
            if keep.sum() < 50:
                continue

            # Relative linear radiance = linear_pixel / (exposure * iso)
            rad = lin_rgb[keep].astype(np.float64) / ev_gain
            dirs_cam = lens.directions(uv_grid[keep], k_arr[i], (w_full, h_full))
            rays_cam = np.column_stack([dirs_cam, np.ones(len(dirs_cam), dtype=np.float64)])
            rays_cam /= np.linalg.norm(rays_cam, axis=1, keepdims=True)
            # Camera -> DepthStage world -> Blender base world
            rays_bl = (rays_cam @ R_arr[i].T) @ W_RT_TO_BL.T
            ix, iy = dirs_to_equirect_uv(rays_bl, eq_h, eq_w)

            w_k = pix_w[keep]
            # Weight bright high-dynamic-range window views slightly stronger when shutter stopped down
            np.add.at(acc_w, (iy, ix), w_k)
            for c in range(3):
                np.add.at(acc_rgb[:, :, c], (iy, ix), rad[:, c] * w_k)

        valid = acc_w > 1e-6
        env = np.zeros((eq_h, eq_w, 3), dtype=np.float32)
        env[valid] = (acc_rgb[valid] / acc_w[valid, None]).astype(np.float32)
        return env, acc_w.astype(np.float32)

    rear_env, rear_w = _accumulate('rear', Rb, use_alpha=False)
    front_env, front_w = _accumulate('front', Rf, use_alpha=True)

    # Cross-calibrate rear-to-front radiometric sensitivity on overlapping directions
    overlap = (rear_w > 2.0) & (front_w > 2.0)
    rear_to_front = 1.0
    if overlap.sum() > 80:
        rl = 0.2126 * rear_env[overlap, 0] + 0.7152 * rear_env[overlap, 1] + 0.0722 * rear_env[overlap, 2]
        fl = 0.2126 * front_env[overlap, 0] + 0.7152 * front_env[overlap, 1] + 0.0722 * front_env[overlap, 2]
        good = (rl > 1e-5) & (fl > 1e-5)
        if good.sum() > 50:
            rear_to_front = float(np.clip(np.median(fl[good] / rl[good]), 0.25, 4.0))

    rear_cal = rear_env * rear_to_front
    total_w = rear_w * 1.35 + front_w  # slight preference for rear camera (wider HDR dynamic range)
    comb = np.zeros((eq_h, eq_w, 3), dtype=np.float32)
    valid = total_w > 1e-6
    comb[valid] = (rear_cal[valid] * (rear_w[valid, None] * 1.35) + front_env[valid] * front_w[valid, None]) / total_w[valid, None]
    env_full = _fill_equirect_holes(comb, total_w)

    # Normalize global scale so median scene radiance = 0.35 (comfortable linear HDR scale)
    luma = 0.2126 * env_full[:, :, 0] + 0.7152 * env_full[:, :, 1] + 0.0722 * env_full[:, :, 2]
    med_luma = float(np.median(luma[luma > 1e-5])) if np.any(luma > 1e-5) else 0.35
    scale = 0.35 / max(med_luma, 1e-6)
    env_hdr = (env_full * scale).astype(np.float32)
    luma_hdr = luma * scale

    # Extract distinct physical light emitters on the 360 HDR sphere (e.g. Window + Wall/Ceiling Tube Light!)
    dirs_bl, d_omega = equirect_directions(eq_h, eq_w)
    # 1. Primary bright portal (Window): strongest luminous cluster in wall/window elevation band (-20 deg .. +62 deg)
    z_band = (dirs_bl[:, :, 2] >= -0.34) & (dirs_bl[:, :, 2] <= 0.88)
    thresh = float(np.percentile(luma_hdr[z_band], 96.5))
    portal_mask = z_band & (luma_hdr >= thresh)
    w_portal = (luma_hdr * d_omega) * portal_mask.astype(np.float32)
    key_vec = np.einsum('hw,hwc->c', w_portal, dirs_bl)
    if np.linalg.norm(key_vec) < 1e-6:
        key_vec = np.array([1.0, 0.0, 0.25], dtype=np.float64)
    key_vec = key_vec / np.linalg.norm(key_vec)

    # Auto studio heading: rotate Blender world around +Z so key_vec aligns onto +X (Studio3D's architectural window!)
    az_rad = math.atan2(float(key_vec[1]), float(key_vec[0]))
    el_deg = math.degrees(math.asin(float(np.clip(key_vec[2], -1.0, 1.0))))
    auto_heading_deg = float((-math.degrees(az_rad) + 180.0) % 360.0 - 180.0)

    # Measure key light RGB color strictly on brightest window glass core (top 1% inside portal,
    # avoiding colored curtains/frames next to the glass) + clamp toward physical blackbody tint
    core_thresh = float(np.percentile(luma_hdr[portal_mask], 70)) if np.any(portal_mask) else thresh
    w_core = w_portal * (luma_hdr >= core_thresh).astype(np.float32)
    if float(w_core.sum()) < 1e-6:
        w_core = w_portal
    key_rgb = np.einsum('hw,hwc->c', w_core, env_hdr) / max(float(w_core.sum()), 1e-6)
    key_rgb_norm = (key_rgb / max(float(key_rgb.max()), 1e-6)).astype(np.float64)
    key_cct = rgb_to_cct(key_rgb_norm)
    # Clean physical light color (blend 50% measured RGB + 50% pure Planckian CCT so curtain tint doesn't skew studio light)
    key_rgb_clean = 0.45 * key_rgb_norm + 0.55 * cct_to_linear_rgb(key_cct)
    key_rgb_norm = key_rgb_clean / max(float(key_rgb_clean.max()), 1e-6)

    # 2. Secondary light emitters STRICTLY on observed pixels (never extrapolate into unobserved polar caps!)
    obs_f = valid.astype(np.float32)
    luma_obs = luma_hdr * obs_f
    pad_l = np.pad(luma_obs, ((0, 0), (8, 8)), mode='wrap')
    pad_w = np.pad(obs_f, ((0, 0), (8, 8)), mode='wrap')
    num_sm = cv.GaussianBlur(pad_l, (0, 0), 2.2)[:, 8:-8]
    den_sm = cv.GaussianBlur(pad_w, (0, 0), 2.2)[:, 8:-8]
    luma_sm = np.where(valid & (den_sm > 0.25), num_sm / np.maximum(den_sm, 1e-4), 0.0)
    med_hdr = max(float(np.median(luma_hdr[valid])) if np.any(valid) else 0.35, 1e-5)
    H_auto = np.array([
        [math.cos(math.radians(auto_heading_deg)), -math.sin(math.radians(auto_heading_deg)), 0.0],
        [math.sin(math.radians(auto_heading_deg)),  math.cos(math.radians(auto_heading_deg)), 0.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    emitters = [{
        'role': 'window',
        'directionBase': [round(float(v), 4) for v in key_vec],
        'directionAligned': [round(float(v), 4) for v in (H_auto @ key_vec)],
        'azimuthAlignedDeg': 0.0,
        'elevationDeg': round(el_deg, 1),
        'colorLinearRGB': [round(float(v), 4) for v in key_rgb_norm],
        'cct': round(key_cct, 1),
        'relativePower': 1.0,
    }]
    suppressed = (np.einsum('hwc,c->hw', dirs_bl, key_vec) > math.cos(math.radians(52.0)))
    key_peak = max(float(np.percentile(luma_sm[portal_mask & valid], 90)) if np.any(portal_mask & valid) else 1.0, 1e-5)
    for sec_idx in range(2):
        # Search ONLY genuinely observed pixels (valid=True) in upper hemisphere outside already-found lights
        cand_mask = valid & (~suppressed) & (dirs_bl[:, :, 2] >= -0.08)
        if not np.any(cand_mask):
            break
        scores = np.where(cand_mask, luma_sm, 0.0)
        py, px = np.unravel_index(int(np.argmax(scores)), scores.shape)
        peak_val = float(scores[py, px])
        if peak_val < 2.2 * med_hdr:
            break
        sec_dir = dirs_bl[py, px].astype(np.float64)
        # Cluster strictly on observed pixels within 24 deg cone; require meaningful observed support
        cone = valid & (np.einsum('hwc,c->hw', dirs_bl, sec_dir) > math.cos(math.radians(24.0))) & (luma_hdr > 1.6 * med_hdr)
        if cone.sum() < 12 or float(d_omega[cone].sum()) < 0.015:
            suppressed |= (np.einsum('hwc,c->hw', dirs_bl, sec_dir) > math.cos(math.radians(35.0)))
            continue
        w_sec = (luma_hdr * d_omega) * cone.astype(np.float32)
        s_vec = np.einsum('hw,hwc->c', w_sec, dirs_bl)
        s_vec /= max(float(np.linalg.norm(s_vec)), 1e-6)
        s_rgb = np.einsum('hw,hwc->c', w_sec, env_hdr) / max(float(w_sec.sum()), 1e-6)
        s_rgb_norm = (s_rgb / max(float(s_rgb.max()), 1e-6)).astype(np.float64)
        s_cct = rgb_to_cct(s_rgb_norm)
        s_rgb_clean = 0.50 * s_rgb_norm + 0.50 * cct_to_linear_rgb(s_cct)
        s_rgb_norm = s_rgb_clean / max(float(s_rgb_clean.max()), 1e-6)
        s_aligned = H_auto @ s_vec
        s_az = math.degrees(math.atan2(float(s_aligned[1]), float(s_aligned[0])))
        s_el = math.degrees(math.asin(float(np.clip(s_aligned[2], -1.0, 1.0))))
        rel_pow = float(np.clip(peak_val / key_peak, 0.12, 1.0))
        emitters.append({
            'role': 'overhead_linear' if s_el > 22.0 else 'accent_practical',
            'directionBase': [round(float(v), 4) for v in s_vec],
            'directionAligned': [round(float(v), 4) for v in s_aligned],
            'azimuthAlignedDeg': round(s_az, 1),
            'elevationDeg': round(s_el, 1),
            'colorLinearRGB': [round(float(v), 4) for v in s_rgb_norm],
            'cct': round(s_cct, 1),
            'relativePower': round(rel_pow, 3),
        })
        suppressed |= (np.einsum('hwc,c->hw', dirs_bl, s_vec) > math.cos(math.radians(48.0)))

    # Hemisphere opposite key_vec = fill/bounce side
    dot_key = np.einsum('hwc,c->hw', dirs_bl, key_vec)
    fill_w = d_omega * (dot_key < -0.15).astype(np.float32)
    key_hemi_w = d_omega * (dot_key > 0.25).astype(np.float32)
    fill_rgb = np.einsum('hw,hwc->c', fill_w, env_hdr) / max(float(fill_w.sum()), 1e-6)
    key_hemi_rgb = np.einsum('hw,hwc->c', key_hemi_w, env_hdr) / max(float(key_hemi_w.sum()), 1e-6)
    fill_rgb_norm = (fill_rgb / max(float(fill_rgb.max()), 1e-6)).astype(np.float64)
    fill_cct = rgb_to_cct(fill_rgb_norm)

    key_luma = float(0.2126 * key_hemi_rgb[0] + 0.7152 * key_hemi_rgb[1] + 0.0722 * key_hemi_rgb[2])
    fill_luma = float(0.2126 * fill_rgb[0] + 0.7152 * fill_rgb[1] + 0.0722 * fill_rgb[2])
    key_to_fill = float(np.clip(key_luma / max(fill_luma, 1e-5), 1.0, 12.0))
    peak_to_median = float(np.percentile(luma_hdr, 99.5) / max(float(np.median(luma_hdr)), 1e-5))

    # Measure camera dynamic range & exposure curve on front camera
    front_evs = np.array([
        max(1e-6, float(v.get('exposure', 1.0 / 30.0)) * float(v.get('iso', 200.0)))
        for v in take.e['front']
    ], dtype=np.float64)
    med_ev = float(np.median(front_evs))

    # Neutralize heavily saturated room decor (e.g. bright pink curtains/bedsheets) before
    # fitting real-room SH irradiance so decor color doesn't invert skin chroma during relighting,
    # while preserving true directional luminance and physical light CCT.
    env_luma3 = (0.2126 * env_hdr[:, :, 0] + 0.7152 * env_hdr[:, :, 1] + 0.0722 * env_hdr[:, :, 2])[:, :, None]
    env_neutral_sh = (0.55 * env_luma3 + 0.45 * env_hdr).astype(np.float32)
    sh_base = fit_sh_from_equirect(env_neutral_sh, d_omega)
    env_aligned = rotate_env_heading(env_neutral_sh, auto_heading_deg)
    sh_aligned = fit_sh_from_equirect(env_aligned, d_omega)

    # Save decor-neutralized RealEnv.npy for relighting + tone-mapped diagnostic LightProbe.jpg
    np.save(work / 'RealEnv.npy', env_neutral_sh)
    vis = linear_to_srgb(env_hdr / (env_hdr + 0.85))  # Reinhard tone-mapped preview
    vis_u8 = np.rint(np.clip(vis[:, :, ::-1] * 255.0, 0, 255)).astype(np.uint8)
    vis_big = cv.resize(vis_u8, (768, 384), interpolation=cv.INTER_CUBIC)
    # Mark all detected light emitters on diagnostic preview
    for idx_e, em in enumerate(emitters):
        v = np.array(em['directionBase'], dtype=np.float64)[None, :]
        ex, ey = dirs_to_equirect_uv(v, 384, 768)
        col_c = (0, 255, 255) if idx_e == 0 else (140, 255, 140)
        cv.circle(vis_big, (int(ex[0]), int(ey[0])), 14 if idx_e == 0 else 11, col_c, 2, cv.LINE_AA)
        cv.putText(vis_big, f"{em['role']} {em['cct']:.0f}K", (max(4, int(ex[0]) - 55), max(46, int(ey[0]) - 18)),
                   cv.FONT_HERSHEY_SIMPLEX, 0.45, col_c, 1, cv.LINE_AA)
    cv.putText(
        vis_big,
        f'KEY {key_cct:.0f}K | FILL {fill_cct:.0f}K | RATIO {key_to_fill:.1f}:1 | AUTO HEADING {auto_heading_deg:+.1f} deg',
        (14, 28), cv.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 255), 2, cv.LINE_AA,
    )
    cv.imwrite(str(work / 'LightProbe.jpg'), vis_big, [cv.IMWRITE_JPEG_QUALITY, 90])

    doc = {
        'format': 'DepthStage lighting v1',
        'basis': 'Blender world (X right, Y forward, Z up) before heading rotation',
        'coverageFraction': round(float(valid.mean()), 4),
        'rearToFrontRadiometricGain': round(rear_to_front, 4),
        'keyDirectionBlender': [round(float(v), 5) for v in key_vec],
        'keyAzimuthDeg': round(math.degrees(az_rad), 2),
        'keyElevationDeg': round(el_deg, 2),
        'autoStudioHeadingDeg': round(auto_heading_deg, 2),
        'keyColorLinearRGB': [round(float(v), 4) for v in key_rgb_norm],
        'fillColorLinearRGB': [round(float(v), 4) for v in fill_rgb_norm],
        'keyCCT': round(key_cct, 1),
        'fillCCT': round(fill_cct, 1),
        'keyToFillRatio': round(key_to_fill, 2),
        'peakToMedianHDR': round(peak_to_median, 2),
        'frontMedianEV': round(med_ev, 5),
        'emitters': emitters,
        'shIrradianceBase': np.round(sh_base, 6).tolist(),
        'shIrradianceAligned': np.round(sh_aligned, 6).tolist(),
    }
    (work / 'Lighting.json').write_text(json.dumps(doc, indent=2) + '\n')
    print(
        f'Light probe reconstructed in {time.monotonic() - t0:.1f}s | '
        f'coverage={doc["coverageFraction"]*100:.1f}% | key={key_cct:.0f}K, fill={fill_cct:.0f}K | '
        f'ratio={key_to_fill:.2f}:1 | autoHeading={auto_heading_deg:+.1f} deg',
        flush=True,
    )
    return doc


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('take')
    p.add_argument('--work', required=True)
    p.add_argument('--alpha', default='')
    p.add_argument('--stride', type=int, default=6)
    args = p.parse_args()
    take = Take(args.take)
    alpha_dir = args.alpha or (Path(args.work) / 'alpha')
    reconstruct_light_probe(take, args.work, alpha_dir=alpha_dir if Path(alpha_dir).is_dir() else None, stride=args.stride)


if __name__ == '__main__':
    main()
