"""TrueDepth 3D surface normal estimation and physically-based SH ratio relighting.

Computes lens-rectified, bilateral-denoised 3D surface normals directly from iPhone
TrueDepth depth maps, transforms them into the 3D virtual studio's world frame via
the solved 6-DoF camera trajectory, and relights the foreground subject using the
ratio of virtual studio Lambertian irradiance (measured from Cycles `StudioEnv.exr`)
to real-room irradiance (measured from dual-camera `RealEnv.npy`), plus physical
grazing Fresnel rim light from the virtual studio's bright windows/lamps.
"""
from pathlib import Path
import math
import os
os.environ.setdefault('OPENCV_IO_ENABLE_OPENEXR', '1')
import cv2 as cv
import numpy as np

from calibration import Lens
from light_probe import (
    W_RT_TO_BL,
    srgb_to_linear,
    linear_to_srgb,
    fit_sh_from_equirect,
    eval_sh_irradiance,
    equirect_directions,
    rotate_env_heading,
)

_U8_GRID = np.arange(256, dtype=np.float32) * (1.0 / 255.0)
_RELIGHT_U8_TO_LIN = np.where(
    _U8_GRID <= 0.04045,
    _U8_GRID * (1.0 / 12.92),
    np.power((_U8_GRID + 0.055) * (1.0 / 1.055), 2.4),
).astype(np.float32)
_RELIGHT_LIN_N = 4096
_LIN_GRID = np.linspace(0.0, 1.0, _RELIGHT_LIN_N, dtype=np.float32)
_RELIGHT_LIN_TO_U8 = np.rint(
    np.where(_LIN_GRID <= 0.0031308, _LIN_GRID * 12.92, 1.055 * np.power(np.maximum(_LIN_GRID, 1e-8), 1.0 / 2.4) - 0.055) * 255.0
).astype(np.uint8)


def heading_matrix_z(heading_deg):
    ang = math.radians(float(heading_deg))
    c, s = math.cos(ang), math.sin(ang)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def truedepth_normals_cam(z_raw, k, lens=None, fg_mask_z=None):
    """Compute smooth, lens-rectified camera-space unit normals (zh, zw, 3) from TrueDepth.

    Camera basis: +X right, +Y down, +Z forward (away from camera).
    Returned normals always point toward the camera (n_z <= 0), ready for world rotation
    via `n_world = n_cam @ R_front.T`.
    """
    z = np.where((z_raw > 0.08) & (z_raw < 3.0) & np.isfinite(z_raw), z_raw, 0.0).astype(np.float32)
    zh, zw = z.shape

    # Gently fill small isolated TrueDepth dropouts inside foreground (e.g. shiny eye/close palm)
    # without smearing across real depth discontinuities
    valid = z > 0.08
    if fg_mask_z is not None:
        holes = (~valid) & (fg_mask_z > 0.25)
    else:
        holes = (~valid) & (cv.dilate(valid.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)
    if np.any(holes) and np.any(valid):
        # Fast normalized Gaussian fill (2 scales) strictly inside holes
        z_fill = z.copy()
        w_cur = valid.astype(np.float32)
        for sig in (3.0, 9.0):
            rem = (z_fill <= 0.08) & holes
            if not np.any(rem):
                break
            num = cv.GaussianBlur(z_fill, (0, 0), sig)
            den = cv.GaussianBlur(w_cur, (0, 0), sig)
            ok = rem & (den > 1e-4)
            z_fill[ok] = num[ok] / den[ok]
            w_cur[ok] = 1.0
        z = np.where(valid, z, z_fill)

    # Macro edge-preserving bilateral smooth eliminates 360p structured-light ripple while
    # preserving real 3D facial planes (left/right cheeks, nose, forehead, chin, raised fingers).
    z_smooth = cv.medianBlur(z, 5)
    z_smooth = np.where(z > 0.08, np.where(z_smooth > 0.08, z_smooth, z), 0.0).astype(np.float32)
    z_smooth = cv.bilateralFilter(z_smooth, d=15, sigmaColor=0.055, sigmaSpace=12.0)
    z_smooth = cv.bilateralFilter(z_smooth, d=15, sigmaColor=0.045, sigmaSpace=10.0)
    z_smooth = cv.bilateralFilter(z_smooth, d=11, sigmaColor=0.035, sigmaSpace=7.0)

    # Unproject pixel grid to exact metric 3D camera coordinates (X, Y, Z)
    xs, ys = np.meshgrid(np.arange(zw, dtype=np.float32) + 0.5, np.arange(zh, dtype=np.float32) + 0.5)
    if lens is not None and lens.calibrated:
        uv = lens.directions(np.stack([xs, ys], axis=-1), k, (zw, zh)).astype(np.float32)
    else:
        uv = np.stack([(xs - k[2]) / k[0], (ys - k[3]) / k[1]], axis=-1).astype(np.float32)
    X = uv[:, :, 0] * z_smooth
    Y = uv[:, :, 1] * z_smooth
    Z = z_smooth

    # Wide-baseline Sobel gradients (ksize=7) kill residual millimeter quantization noise
    dX_du = cv.Sobel(X, cv.CV_32F, 1, 0, ksize=7) * (1.0 / 64.0)
    dY_du = cv.Sobel(Y, cv.CV_32F, 1, 0, ksize=7) * (1.0 / 64.0)
    dZ_du = cv.Sobel(Z, cv.CV_32F, 1, 0, ksize=7) * (1.0 / 64.0)
    dX_dv = cv.Sobel(X, cv.CV_32F, 0, 1, ksize=7) * (1.0 / 64.0)
    dY_dv = cv.Sobel(Y, cv.CV_32F, 0, 1, ksize=7) * (1.0 / 64.0)
    dZ_dv = cv.Sobel(Z, cv.CV_32F, 0, 1, ksize=7) * (1.0 / 64.0)

    # Cross product (dP/dv x dP/du) points toward camera (-Z) when +u is right and +v is down
    nx = dY_dv * dZ_du - dZ_dv * dY_du
    ny = dZ_dv * dX_du - dX_dv * dZ_du
    nz = dX_dv * dY_du - dY_dv * dX_du
    n_vec = np.stack([nx, ny, nz], axis=-1)
    norm = np.linalg.norm(n_vec, axis=-1, keepdims=True)
    # Match/exceed Sobel(7) radius (3px) with 9x9 span check AND erode FG mask so depth cliffs never leak in
    z_span = cv.dilate(z_smooth, np.ones((9, 9), np.uint8)) - cv.erode(z_smooth, np.ones((9, 9), np.uint8))
    fg_bool = (fg_mask_z > 0.25) if fg_mask_z is not None else (z_smooth > 0.08)
    fg_safe = cv.erode(fg_bool.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    jump = (z_span > 0.085) | (z_smooth <= 0.08) | (norm[:, :, 0] < 1e-7) | (~fg_safe)

    n_unit = np.where(jump[:, :, None], np.array([0.0, 0.0, -1.0], dtype=np.float32), n_vec / np.maximum(norm, 1e-7))
    # Enforce camera-facing orientation (n_z < 0)
    flip = n_unit[:, :, 2:3] > 0.0
    n_unit = np.where(flip, -n_unit, n_unit)

    # Depth-aware joint bilateral macro normal smooth (preserves hand-over-chin depth separation while
    # keeping facial planes silky smooth!). Vectorized over 7x7 stride-2 offsets (~3ms at 360p).
    w_valid = ((~jump) & fg_bool).astype(np.float32)
    acc_n = np.zeros_like(n_unit, dtype=np.float32)
    acc_w = np.zeros((zh, zw), dtype=np.float32)
    pad = 8
    n_p = np.pad(n_unit, ((pad, pad), (pad, pad), (0, 0)), mode='edge')
    z_p = np.pad(z_smooth, ((pad, pad), (pad, pad)), mode='edge')
    v_p = np.pad(w_valid, ((pad, pad), (pad, pad)), mode='constant', constant_values=0.0)
    inv_2s2 = 1.0 / (2.0 * 5.0 * 5.0)
    inv_2r2 = 1.0 / (2.0 * 0.032 * 0.032)  # 3.2cm depth sigma cleanly separates fingers from chin/face
    for dy in (-6, -4, -2, 0, 2, 4, 6):
        for dx in (-6, -4, -2, 0, 2, 4, 6):
            w_sp = math.exp(-(dx * dx + dy * dy) * inv_2s2)
            zs = z_p[pad + dy:pad + dy + zh, pad + dx:pad + dx + zw]
            vs = v_p[pad + dy:pad + dy + zh, pad + dx:pad + dx + zw]
            ns = n_p[pad + dy:pad + dy + zh, pad + dx:pad + dx + zw]
            dz = zs - z_smooth
            w = vs * (w_sp * np.exp(-(dz * dz) * inv_2r2))
            acc_n += ns * w[:, :, None]
            acc_w += w
    # Fill any narrow eroded silhouette ring from nearest valid foreground normal
    rem = acc_w < 1e-4
    if np.any(rem):
        w_b = cv.GaussianBlur(w_valid, (0, 0), 5.0)
        n_b = cv.GaussianBlur(n_unit * w_valid[:, :, None], (0, 0), 5.0)
        fallback = np.where(w_b[:, :, None] > 1e-4, n_b / np.maximum(w_b[:, :, None], 1e-4), np.array([0.0, 0.0, -1.0], dtype=np.float32))
        n_smooth = np.where(rem[:, :, None], fallback, acc_n / np.maximum(acc_w[:, :, None], 1e-4))
    else:
        n_smooth = acc_n / acc_w[:, :, None]
    n_smooth /= np.maximum(np.linalg.norm(n_smooth, axis=-1, keepdims=True), 1e-6)
    n_smooth[:, :, 2] = np.minimum(n_smooth[:, :, 2], -0.08)
    n_smooth /= np.maximum(np.linalg.norm(n_smooth, axis=-1, keepdims=True), 1e-6)
    return n_smooth.astype(np.float32)


def visualize_normals(n_cam, alpha_u8=None):
    """Map camera-space unit normals to classic RGB normal-map colors (purple-cyan-green like Ryan Vogel)."""
    # Map X: [-1,1]->[0,1], Y_up = -Y_down: [-1,1]->[0,1], Z_towards_cam = -Z_cam: [0,1]->[0.5,1]
    r = np.clip(0.5 * (n_cam[:, :, 0] + 1.0), 0.0, 1.0)
    g = np.clip(0.5 * (-n_cam[:, :, 1] + 1.0), 0.0, 1.0)
    b = np.clip(0.5 * (-n_cam[:, :, 2] + 1.0), 0.0, 1.0)
    bgr = np.rint(np.stack([b, g, r], axis=-1) * 255.0).astype(np.uint8)
    if alpha_u8 is not None:
        af = (alpha_u8.astype(np.float32) / 255.0)[:, :, None]
        bg = np.full_like(bgr, (26, 18, 16), dtype=np.float32)
        bgr = np.rint(bgr.astype(np.float32) * af + bg * (1.0 - af)).astype(np.uint8)
    return bgr


def load_studio_env(env_path):
    """Load Blender-rendered 360x180 linear HDR environment probe (.npy or .exr) as float32 RGB."""
    p = Path(env_path)
    npy_alt = p.with_suffix('.npy')
    if p.suffix.lower() == '.npy' and p.is_file():
        return np.maximum(np.load(p).astype(np.float32), 0.0)
    if npy_alt.is_file():
        return np.maximum(np.load(npy_alt).astype(np.float32), 0.0)
    im = cv.imread(str(p), cv.IMREAD_UNCHANGED | cv.IMREAD_ANYDEPTH | cv.IMREAD_COLOR)
    if im is not None:
        # Match StudioEnv.npy & ffmpeg orientation (horizontally flip Blender PANO -> canonical equirect_directions)
        return np.maximum(im[:, ::-1, ::-1].astype(np.float32), 0.0).copy()
    # Portable fallback via ffmpeg (decodes 32-bit float linear EXR -> raw float32 RGB without OpenEXR wheel)
    import shutil, subprocess, json
    ffprobe = shutil.which('ffprobe') or '/opt/homebrew/bin/ffprobe'
    ffmpeg = shutil.which('ffmpeg') or '/opt/homebrew/bin/ffmpeg'
    info = json.loads(subprocess.check_output([
        ffprobe, '-v', 'error', '-select_streams', 'v:0',
        '-show_entries', 'stream=width,height', '-of', 'json', str(p),
    ]))['streams'][0]
    w, h = int(info['width']), int(info['height'])
    raw_f = subprocess.check_output([
        ffmpeg, '-v', 'error', '-i', str(p), '-f', 'rawvideo', '-pix_fmt', 'gbrpf32le', '-',
    ])
    gbr = np.frombuffer(raw_f, dtype='<f4').reshape(3, h, w)
    rgb = np.stack([gbr[2], gbr[0], gbr[1]], axis=-1)
    # Blender PANO equirectangular maps +X_local (-Y_world) rightwards; flip horizontally to match equirect_directions!
    return np.maximum(rgb[:, ::-1].astype(np.float32), 0.0).copy()


class TrueDepthRelighter:
    """Physically-based 3D SH irradiance ratio relighting + grazing rim from TrueDepth normals."""

    def __init__(self, take, real_env_hdr, studio_env_hdr, cam_R_front, heading_deg=0.0,
                 strength=0.68, rim_strength=0.22):
        """
        Args:
            take: DepthStage Take instance (for TrueDepth maps, intrinsics, lens calibration)
            real_env_hdr: (H, W, 3) linear RGB real-room probe in Blender base coords
            studio_env_hdr: (H, W, 3) linear RGB virtual-studio probe in Blender studio coords
            cam_R_front: (N, 3, 3) front camera-to-world rotation matrices (DepthStage coords)
            heading_deg: studio heading rotation applied in Blender around +Z
            strength: relighting blend strength [0..1] (0.68 gives natural, photographic skin transfer)
            rim_strength: 3D normal-gated grazing rim strength from studio windows/lights
        """
        self.take = take
        self.lens = Lens(take, 'TrueDepth')
        self.R_front = np.asarray(cam_R_front, dtype=np.float64)
        self.H_z = heading_matrix_z(heading_deg)
        self.M_rt_to_studio = self.H_z @ W_RT_TO_BL
        self.strength = float(np.clip(strength, 0.0, 1.0))
        self.rim_strength = float(np.clip(rim_strength, 0.0, 0.8))

        # Rotate real_env into the SAME aligned studio coordinate frame as studio_env
        real_aligned = rotate_env_heading(real_env_hdr, heading_deg)
        self.sh_real = fit_sh_from_equirect(real_aligned)
        self.sh_studio = fit_sh_from_equirect(studio_env_hdr)

        # Normalize both SH probes so average sphere luminance = 1.0 (pure chromaticity + directional transfer,
        # preserving real camera exposure while transferring studio color temperature & directional falloff)
        l_real = float(0.2126 * self.sh_real[0, 0] + 0.7152 * self.sh_real[0, 1] + 0.0722 * self.sh_real[0, 2])
        l_stud = float(0.2126 * self.sh_studio[0, 0] + 0.7152 * self.sh_studio[0, 1] + 0.0722 * self.sh_studio[0, 2])
        self.sh_real_norm = self.sh_real / max(l_real, 1e-5)
        self.sh_studio_norm = self.sh_studio / max(l_stud, 1e-5)

        # Extract top bright studio light direction & color for physically accurate Fresnel grazing rim
        sh_h, sh_w = studio_env_hdr.shape[:2]
        dirs, dw = equirect_directions(sh_h, sh_w)
        s_luma = 0.2126 * studio_env_hdr[:, :, 0] + 0.7152 * studio_env_hdr[:, :, 1] + 0.0722 * studio_env_hdr[:, :, 2]
        med_s = max(float(np.median(s_luma)), 1e-5)
        # Excess bright light above ambient (windows, lamps, sconces)
        excess = np.maximum(0.0, s_luma - 1.8 * med_s)
        w_rim = excess * dw
        if float(w_rim.sum()) > 1e-6:
            rim_dir = np.einsum('hw,hwc->c', w_rim, dirs)
            rim_dir /= max(float(np.linalg.norm(rim_dir)), 1e-6)
            rim_col = np.einsum('hw,hwc->c', w_rim, studio_env_hdr) / float(w_rim.sum())
            rim_col = np.clip(rim_col / max(float(rim_col.max()), 1e-5), 0.0, 1.0)
            self.rim_dir_studio = rim_dir.astype(np.float32)
            self.rim_color_lin = rim_col.astype(np.float32)
        else:
            self.rim_dir_studio = np.array([1.0, 0.0, 0.2], dtype=np.float32)
            self.rim_color_lin = np.array([1.0, 0.98, 0.95], dtype=np.float32)

    def normals_for_frame(self, i, alpha_u8=None, out_wh=None):
        j = int(self.take.fdepth[i])
        z = self.take.z('TrueDepth', j)
        k = self.take.k['TrueDepth'][j]
        fg_z = None
        if alpha_u8 is not None:
            fg_z = cv.resize(alpha_u8, z.shape[::-1], interpolation=cv.INTER_AREA).astype(np.float32) / 255.0
        n_cam = truedepth_normals_cam(z, k, lens=self.lens, fg_mask_z=fg_z)
        if out_wh is not None and (n_cam.shape[1], n_cam.shape[0]) != out_wh:
            n_cam = cv.resize(n_cam, out_wh, interpolation=cv.INTER_LINEAR)
            n_cam /= np.maximum(np.linalg.norm(n_cam, axis=-1, keepdims=True), 1e-6)
        return n_cam

    def relight_frame(self, i, fg_bgr_u8, alpha_u8, return_normals=False):
        """Relight foreground BGR uint8 frame using TrueDepth 3D normals and studio vs real SH irradiance."""
        h, w = fg_bgr_u8.shape[:2]
        n_cam_z = self.normals_for_frame(i, alpha_u8=alpha_u8, out_wh=None)
        zh, zw = n_cam_z.shape[:2]

        # Transform camera-space normals -> Blender Studio world coordinates at depth resolution (fast & smooth!)
        R_cam_to_studio = (self.M_rt_to_studio @ self.R_front[i]).astype(np.float32)
        n_studio_z = np.einsum('ij,hwj->hwi', R_cam_to_studio, n_cam_z)
        n_studio_z /= np.maximum(np.linalg.norm(n_studio_z, axis=-1, keepdims=True), 1e-6)

        # Evaluate Lambertian irradiance ratio E_studio(n) / E_real(n) in linear RGB
        E_real = eval_sh_irradiance(self.sh_real_norm, n_studio_z)
        E_stud = eval_sh_irradiance(self.sh_studio_norm, n_studio_z)

        # Separate smooth luminance ratio and chromaticity transfer so Evening warmth never clips R==G
        ratio = (E_stud + 0.24) / (E_real + 0.24)
        l_real = (0.2126 * E_real[:, :, 0] + 0.7152 * E_real[:, :, 1] + 0.0722 * E_real[:, :, 2] + 0.24)[:, :, None]
        l_stud = (0.2126 * E_stud[:, :, 0] + 0.7152 * E_stud[:, :, 1] + 0.0722 * E_stud[:, :, 2] + 0.24)[:, :, None]
        luma_ratio = np.exp(0.32 * np.tanh(np.log(np.clip(l_stud / l_real, 0.35, 2.8)) * self.strength / 0.32))
        chroma_ratio = np.clip((ratio / np.maximum(l_stud / l_real, 1e-4)) ** (self.strength * 0.85), 0.74, 1.38)
        gain_z = np.clip(luma_ratio * chroma_ratio, 0.58, 1.55).astype(np.float32)

        # Normal-aware Fresnel grazing rim tightly gated to outer silhouette (zero interior floor!)
        # and modulated by surface albedo so pure black shirts/hair never turn milky grey.
        ndotv = np.clip(-n_cam_z[:, :, 2], 0.0, 1.0)
        fresnel = np.power(1.0 - ndotv, 2.8)
        a_z = cv.resize(alpha_u8, (zw, zh), interpolation=cv.INTER_AREA).astype(np.float32) / 255.0
        a_in = cv.GaussianBlur(a_z, (0, 0), 4.5)
        contour_gate = np.clip((0.92 - a_in) * 2.2, 0.0, 1.0)
        ndotl_rim = np.clip(np.einsum('hwc,c->hw', n_studio_z, self.rim_dir_studio) * 0.85 + 0.15, 0.0, 1.0)
        rim_z = (fresnel * contour_gate * ndotl_rim * self.rim_strength)[:, :, None] * self.rim_color_lin[None, None, :]

        # Upsample smooth gain & rim fields to full 1080p RGB resolution
        gain_full = cv.resize(gain_z, (w, h), interpolation=cv.INTER_LINEAR)
        rim_full = cv.resize(rim_z.astype(np.float32), (w, h), interpolation=cv.INTER_LINEAR)

        # Apply in linear light space strictly inside foreground alpha; albedo-gate rim so blacks stay deep black
        fg_lin = _RELIGHT_U8_TO_LIN[fg_bgr_u8[:, :, ::-1]]
        fg_luma = (0.2126 * fg_lin[:, :, 0] + 0.7152 * fg_lin[:, :, 1] + 0.0722 * fg_lin[:, :, 2])[:, :, None]
        albedo_gate = np.clip(fg_luma / 0.10, 0.03, 1.0)
        relit_lin = fg_lin * gain_full + albedo_gate * (1.0 - fg_lin * 0.70) * rim_full
        # Gentle shoulder roll-off above 0.92 so relit speculars never clip harshly
        relit_lin = np.where(relit_lin > 0.92, 0.92 + 0.08 * np.tanh((relit_lin - 0.92) / 0.16), relit_lin)

        # Gate subtly by alpha so background pixels remain untouched
        af = (alpha_u8.astype(np.float32) * (1.0 / 255.0))[:, :, None]
        out_lin = fg_lin * (1.0 - af) + relit_lin * af
        idx = np.clip(np.rint(out_lin[:, :, ::-1] * (_RELIGHT_LIN_N - 1)).astype(np.int32), 0, _RELIGHT_LIN_N - 1)
        out_bgr = _RELIGHT_LIN_TO_U8[idx]

        if return_normals:
            n_full = cv.resize(n_cam_z, (w, h), interpolation=cv.INTER_LINEAR)
            n_full /= np.maximum(np.linalg.norm(n_full, axis=-1, keepdims=True), 1e-6)
            return out_bgr, n_full
        return out_bgr
