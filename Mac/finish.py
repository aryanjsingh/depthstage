"""32-bit linear-light foreground unmixing, sunlit-only light wrap, and compositing.

Solves I_lin = alpha * F_lin + (1 - alpha) * B_lin in exact IEC 61966-2-1 linear
radiance space (matching real camera photon mixing & Nuke/Cycles compositing) to
eliminate gamma-space whiteness around dark hair over bright walls, while keeping
deep interior face/skin pixels 100% bit-identical.
"""
import os
import cv2 as cv
import numpy as np
import subject

os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')


def _srgb_to_linear_np(x):
    x = np.clip(x, 0.0, 1.0).astype(np.float32)
    return np.where(x <= 0.04045, x * (1.0 / 12.92), np.power((x + 0.055) * (1.0 / 1.055), 2.4)).astype(np.float32)


def _linear_to_srgb_np(x):
    x = np.clip(x, 0.0, 1.0).astype(np.float32)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(np.maximum(x, 1e-8), 1.0 / 2.4) - 0.055).astype(np.float32)


_SRGB_U8_TO_LIN = _srgb_to_linear_np(np.arange(256, dtype=np.float32) * (1.0 / 255.0))
_LIN_LUT_N = 4096
_LIN_TO_SRGB_U8 = np.rint(_linear_to_srgb_np(np.linspace(0.0, 1.0, _LIN_LUT_N, dtype=np.float32)) * 255.0).astype(np.uint8)


def _lin_to_srgb_u8_fast(x):
    idx = np.clip(np.rint(x * (_LIN_LUT_N - 1)).astype(np.int32), 0, _LIN_LUT_N - 1)
    return _LIN_TO_SRGB_U8[idx]


def _infer_head_mask(alpha_u8):
    """Estimate upper head-crown region (1-3 people) via shared subject.detect_person_heads."""
    h, w = alpha_u8.shape
    sh, sw = max(32, h // 4), max(32, w // 4)
    a_s = cv.resize(alpha_u8, (sw, sh), interpolation=cv.INTER_AREA)
    head_s = subject.detect_person_heads((a_s >= 210).astype(np.uint8))
    return cv.resize(head_s, (w, h), interpolation=cv.INTER_NEAREST)


class Decontaminator:
    """Persistent GPU/CPU 32-bit linear-light multi-level foreground estimator."""

    def __init__(self, reg=4e-4):
        import torch
        import torch.nn.functional as F

        self.torch = torch
        self.F = F
        self.reg = reg
        self.device = 'mps' if torch.backends.mps.is_available() else 'cpu'
        k = torch.tensor(
            [[0.0, 0.25, 0.0], [0.25, 0.0, 0.25], [0.0, 0.25, 0.0]],
            device=self.device,
            dtype=torch.float32,
        ).view(1, 1, 3, 3).expand(3, 1, 3, 3).contiguous()
        self.k = k

    def _srgb_to_lin(self, x):
        torch = self.torch
        return torch.where(x <= 0.04045, x * (1.0 / 12.92), torch.pow(((x + 0.055) * (1.0 / 1.055)).clamp_min(0.0), 2.4))

    def _lin_to_srgb(self, x):
        torch = self.torch
        x = x.clamp(0.0, 1.0)
        return torch.where(x <= 0.0031308, x * 12.92, 1.055 * torch.pow(x.clamp_min(1e-8), 1.0 / 2.4) - 0.055)

    def _push_pull(self, img_t, mask_t):
        F = self.F
        pyr_c = [img_t * mask_t]
        pyr_w = [mask_t]
        while max(pyr_w[-1].shape[2:]) > 1:
            c_sum = F.avg_pool2d(pyr_c[-1], 2, ceil_mode=True)
            w_sum = F.avg_pool2d(pyr_w[-1], 2, ceil_mode=True)
            w_cov = (w_sum * 4.0).clamp(0.0, 1.0)
            c_norm = (c_sum / w_sum.clamp_min(1e-6)) * w_cov
            pyr_c.append(c_norm)
            pyr_w.append(w_cov)
        cur = pyr_c[-1] / pyr_w[-1].clamp_min(1e-6)
        for lvl in range(len(pyr_c) - 2, -1, -1):
            lh, lw = pyr_c[lvl].shape[2:]
            up = F.interpolate(cur, size=(lh, lw), mode='bilinear', align_corners=False)
            cur = pyr_c[lvl] + (1.0 - pyr_w[lvl]) * up
        return cur.clamp(0.0, 1.0)

    def __call__(self, source_bgr, alpha_u8, head_mask=None):
        torch = self.torch
        F = self.F
        h, w = alpha_u8.shape
        if h != source_bgr.shape[0] or w != source_bgr.shape[1]:
            raise ValueError('Mismatched color and alpha dimensions.')

        scale = min(h, w) / 1080.0
        r_pull = max(3, int(round(6 * scale)))
        r_skin_pull = max(2, int(round(2 * scale)))
        r_hair_pull = max(5, int(round(10 * scale)))
        r_rim = max(2, int(round(4 * scale)))
        if head_mask is None:
            head_mask = _infer_head_mask(alpha_u8)
        # Protect narrow warm skin (ears, cheeks, fingers) from eroding into dark sideburns/hair!
        skin_raw = subject.warm_skin_mask(source_bgr)
        skin_mask = cv.dilate(skin_raw, subject.ellipse(max(2, int(round(3 * scale)))))
        hair_only = ((head_mask > 0) & (skin_mask == 0)).astype(np.float32)

        with torch.inference_mode():
            I_srgb = torch.from_numpy(source_bgr.astype(np.float32) * (1.0 / 255.0)).permute(2, 0, 1).unsqueeze(0).to(self.device)
            a_full = torch.from_numpy(alpha_u8.astype(np.float32) * (1.0 / 255.0)).unsqueeze(0).unsqueeze(0).to(self.device)
            hair_t = torch.from_numpy(hair_only).unsqueeze(0).unsqueeze(0).to(self.device)
            skin_t = torch.from_numpy((skin_mask > 0).astype(np.float32)).unsqueeze(0).unsqueeze(0).to(self.device)
            skin_raw_t = torch.from_numpy((skin_raw > 0).astype(np.float32)).unsqueeze(0).unsqueeze(0).to(self.device)

            I_lin = self._srgb_to_lin(I_srgb)

            # 1. Pure exterior background & region-aware interior foreground in LINEAR LIGHT
            a_dil_pull = F.max_pool2d(a_full, kernel_size=2 * r_pull + 1, stride=1, padding=r_pull)
            bg_w = ((0.08 - a_dil_pull) / 0.07).clamp(0.0, 1.0)
            B_exterior = self._push_pull(I_lin, bg_w)

            # General core (clothes/shoulders): 6px erosion
            a_erode_pull = -F.max_pool2d(-a_full, kernel_size=2 * r_pull + 1, stride=1, padding=r_pull)
            core_w = ((a_erode_pull - 0.91) / 0.08).clamp(0.0, 1.0)
            F_int_general = self._push_pull(I_lin, core_w)

            # Skin core (narrow ears/fingers/cheeks): tight 2px erosion strictly on warm skin pixels
            # so thin ears NEVER pull black sideburn hair into their rim!
            a_erode_skin = -F.max_pool2d(-a_full, kernel_size=2 * r_skin_pull + 1, stride=1, padding=r_skin_pull)
            skin_core_w = ((a_erode_skin - 0.93) / 0.06).clamp(0.0, 1.0) * (skin_raw_t + 1e-4)
            F_int_skin = self._push_pull(I_lin, skin_core_w)

            # Non-skin hair core: deeper 10px pull excluding bright backlit/wall outliers (>0.075 linear)
            # so semi-transparent hair strands over dark wood pull pure dark hair, never cool blue-grey!
            a_erode_hair = -F.max_pool2d(-a_full, kernel_size=2 * r_hair_pull + 1, stride=1, padding=r_hair_pull)
            hair_core_w = ((a_erode_hair - 0.92) / 0.07).clamp(0.0, 1.0) * hair_t
            luma_I = 0.0722 * I_lin[:, 0:1] + 0.7152 * I_lin[:, 1:2] + 0.2126 * I_lin[:, 2:3]
            luma_B = 0.0722 * B_exterior[:, 0:1] + 0.7152 * B_exterior[:, 1:2] + 0.2126 * B_exterior[:, 2:3]
            dark_hair_gate = ((0.075 - luma_I) / 0.035).clamp(0.0, 1.0) + 1e-4
            hair_clean_w = torch.where(luma_B > 0.14, hair_core_w * dark_hair_gate, hair_core_w)
            F_int_hair = self._push_pull(I_lin, hair_clean_w)

            hair_soft = F.avg_pool2d(F.pad(hair_t * (1.0 - skin_t), (2, 2, 2, 2), mode='replicate'), 5, stride=1)
            skin_soft = F.avg_pool2d(F.pad(skin_t, (1, 1, 1, 1), mode='replicate'), 3, stride=1)
            F_interior = F_int_general * (1.0 - skin_soft) + F_int_skin * skin_soft
            F_interior = F_interior * (1.0 - hair_soft) + F_int_hair * hair_soft

            # 2. Coarse-to-fine Germer et al. (2020) multi-level FG/BG solver in LINEAR LIGHT
            levels = []
            ch, cw = h, w
            while min(ch, cw) >= 16:
                levels.append((ch, cw))
                ch, cw = max(1, ch // 2), max(1, cw // 2)
            levels.reverse()

            F_est, B_est = None, None
            for idx, (lh, lw) in enumerate(levels):
                I = I_lin if (lh, lw) == (h, w) else F.interpolate(I_lin, size=(lh, lw), mode='area')
                a = a_full if (lh, lw) == (h, w) else F.interpolate(a_full, size=(lh, lw), mode='area')
                if F_est is None:
                    F_est = F.interpolate(F_interior, size=(lh, lw), mode='area')
                    B_est = F.interpolate(B_exterior, size=(lh, lw), mode='area')
                else:
                    F_est = F.interpolate(F_est, size=(lh, lw), mode='bilinear', align_corners=False)
                    B_est = F.interpolate(B_est, size=(lh, lw), mode='bilinear', align_corners=False)

                r = self.reg * (2.5 if idx < len(levels) - 2 else 1.5)
                a00 = a * a + r
                a01 = a * (1.0 - a)
                a11 = (1.0 - a) * (1.0 - a) + r
                inv_det = 1.0 / (a00 * a11 - a01 * a01 + 1e-12)
                aI = a * I
                bI = (1.0 - a) * I
                for _ in range(10):
                    F_bar = F.conv2d(F.pad(F_est, (1, 1, 1, 1), mode='replicate'), self.k, groups=3)
                    B_bar = F.conv2d(F.pad(B_est, (1, 1, 1, 1), mode='replicate'), self.k, groups=3)
                    b0 = aI + r * F_bar
                    b1 = bI + r * B_bar
                    F_est = ((a11 * b0 - a01 * b1) * inv_det).clamp_(0.0, 1.0)
                    B_est = ((a00 * b1 - a01 * b0) * inv_det).clamp_(0.0, 1.0)

            # 3. Monotonic linear-light RGB + chroma + bright-wall despill toward F_interior
            #    Keep tight r_rim (4px) so solid interior hair texture stays 100% crisp & photographic!
            a_erode_rim = -F.max_pool2d(-a_full, kernel_size=2 * r_rim + 1, stride=1, padding=r_rim)
            rim = (1.0 - a_erode_rim).clamp(0.0, 1.0)

            # Preserve Germer F_est more strongly on skin rims; pull semi-transparent hair strongly to F_int_hair
            trans_w = ((0.97 - a_full) / 0.97).clamp(0.0, 1.0) ** 1.05
            mix_strength = 0.94 * (1.0 - 0.35 * skin_soft)
            F_mix = F_est * (1.0 - mix_strength * trans_w) + F_interior * (mix_strength * trans_w)

            diff_fb = B_exterior - F_interior
            norm2 = (diff_fb * diff_fb).sum(dim=1, keepdim=True) + 1e-5
            proj = ((F_mix - F_interior) * diff_fb).sum(dim=1, keepdim=True) / norm2
            # Clamp both positive background bleed (proj > 0) AND negative black undershoot on skin (proj < 0)
            pull_rgb = torch.maximum(proj.clamp(0.0, 1.0), (-proj).clamp(0.0, 1.0) * skin_soft) * (norm2 > 0.004).float()

            bg_c = B_exterior - B_exterior.mean(dim=1, keepdim=True)
            fg_c = F_interior - F_interior.mean(dim=1, keepdim=True)
            mx_c = F_mix - F_mix.mean(dim=1, keepdim=True)
            diff_c = bg_c - fg_c
            c_norm2 = (diff_c * diff_c).sum(dim=1, keepdim=True) + 1e-5
            c_proj = ((mx_c - fg_c) * diff_c).sum(dim=1, keepdim=True) / c_norm2
            pull_chroma = c_proj.clamp(0.0, 1.0) * (c_norm2 > 0.0015).float()

            luma_F = 0.0722 * F_interior[:, 0:1] + 0.7152 * F_interior[:, 1:2] + 0.2126 * F_interior[:, 2:3]
            luma_M = 0.0722 * F_mix[:, 0:1] + 0.7152 * F_mix[:, 1:2] + 0.2126 * F_mix[:, 2:3]
            bright_bloom = ((luma_B > luma_F + 0.07) & (luma_M > luma_F + 0.006)).float()

            pull = (torch.maximum(torch.maximum(pull_rgb, pull_chroma), bright_bloom * 0.98) * (rim ** 0.65)).clamp(0.0, 0.99)
            F_final_lin = F_mix * (1.0 - pull) + F_interior * pull

            # Strictly bit-identical interior core handoff (face/eyes/ears/cheeks & solid hair texture untouched!)
            core_blend = ((a_erode_rim - 0.94) / 0.05).clamp(0.0, 1.0)
            F_final_srgb = core_blend * I_srgb + (1.0 - core_blend) * self._lin_to_srgb(F_final_lin)

            fg_u8 = (F_final_srgb[0].permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
        return fg_u8, alpha_u8


_DEFAULT_DECONTAM = None


def recover(source, m):
    global _DEFAULT_DECONTAM
    if _DEFAULT_DECONTAM is None:
        _DEFAULT_DECONTAM = Decontaminator()
    return _DEFAULT_DECONTAM(source, m)


def _srgb_to_linear(x):
    return _srgb_to_linear_np(x)


def _linear_to_srgb(x):
    return _linear_to_srgb_np(x)


def _compute_wrap_lin(alpha_f, bg_lin, strength=0.14, threshold=0.72):
    """Compute linear-light optical light wrap radiance map strictly for bright windows (>0.72 linear)."""
    h, w = alpha_f.shape
    scale = min(h, w) / 1080.0
    sw, sh = max(32, w // 4), max(32, h // 4)
    a_s = cv.resize(alpha_f, (sw, sh), interpolation=cv.INTER_AREA)
    bg_s_lin = cv.resize(bg_lin, (sw, sh), interpolation=cv.INTER_AREA)

    luma = 0.0722 * bg_s_lin[:, :, 0] + 0.7152 * bg_s_lin[:, :, 1] + 0.2126 * bg_s_lin[:, :, 2]
    if float(luma.max()) <= threshold:
        return None
    bright_gate = np.clip((luma - threshold) / max(1.0 - threshold, 0.08), 0.0, 1.0)
    src = bg_s_lin * ((1.0 - a_s) * bright_gate)[:, :, None]

    w_tight = cv.GaussianBlur(src, (0, 0), max(1.0, 2.0 * scale))
    w_wide = cv.GaussianBlur(src, (0, 0), max(2.0, 7.0 * scale))
    wrap_s = 0.65 * w_tight + 0.35 * w_wide

    a_blur = cv.GaussianBlur(a_s, (0, 0), max(1.2, 3.0 * scale))
    edge_in = np.clip(a_s * (1.0 - np.clip((a_blur - 0.55) / 0.45, 0.0, 1.0)), 0.0, 1.0)
    wrap_s *= edge_in[:, :, None]
    return np.clip(cv.resize(wrap_s, (w, h), interpolation=cv.INTER_LINEAR) * strength, 0.0, 0.35)


def optical_light_wrap(fg_f, alpha_f, bg_f, strength=0.14, threshold=0.72):
    """Physically-based linear-light optical light wrap restricted to bright windows/lights.

    Uses threshold=0.72 linear (~220/255 sRGB) so bright sunlit studio windows scatter
    natural diffracted light across silhouette edges while ordinary studio walls and dark
    walnut paneling add zero pale haze around dark hair.
    """
    if strength <= 0.0:
        return fg_f
    bg_lin = _srgb_to_linear_np(bg_f)
    wrap_lin = _compute_wrap_lin(alpha_f, bg_lin, strength=strength, threshold=threshold)
    if wrap_lin is None:
        return fg_f
    fg_lin = _srgb_to_linear_np(fg_f)
    out_lin = fg_lin + (1.0 - fg_lin) * wrap_lin
    return _linear_to_srgb_np(out_lin)


class Finish:
    """Matches virtual set exposure, black floor, and ISO grain with true linear-light compositing."""

    def __init__(self, a, room, grade=True, grain=True, wrap=0.14, relighter=None):
        self.room = room
        self.grade = grade
        self.grain = grain
        self.wrap = wrap
        self.relighter = relighter
        exposures = np.array([max(0.0, float(v.get('iso', 200.0)) * float(v.get('exposure', 1.0 / 30.0))) for v in a.e['front']], dtype=np.float32)
        med_exp = float(np.median(exposures))
        if med_exp > 1e-8:
            self.ev = (exposures / med_exp).clip(0.58, 1.65) ** 0.46
        else:
            self.ev = np.ones(len(exposures), dtype=np.float32)
        self.ev *= {
            'Studio3D': 1.00,
            'Studio3D-Evening': 0.92,
            'Loft': 1.04,
            'Office': 0.97,
            'Atelier': 0.95,
        }.get(room, 1.0)
        self.bg_tint = np.array({
            'Studio3D': (1.000, 1.000, 1.000),
            'Studio3D-Evening': (0.955, 0.992, 1.035),
            'Loft': (1.002, 1.008, 1.012),
            'Office': (0.992, 1.004, 1.010),
            'Atelier': (0.982, 1.004, 1.020),
        }.get(room, (1.0, 1.0, 1.0)), dtype=np.float32)

        med_iso = float(np.median([float(v.get('iso', 400.0)) for v in a.e['front']]))
        grain_sigma = float(np.clip(1.10 + (med_iso - 200.0) / 900.0, 1.10, 2.30))
        w, h = a.size()
        rng = np.random.default_rng(179)
        self.noise_luma = rng.normal(0.0, grain_sigma, (h + 64, w + 64)).astype(np.float32)
        self.noise_chroma = rng.normal(0.0, grain_sigma * 0.35, (h + 64, w + 64, 3)).astype(np.float32)

    def prepare(self, i, fg, alpha=None):
        if self.relighter is not None and alpha is not None:
            return self.relighter.relight_frame(i, fg, alpha)
        return fg

    def plate(self, i, bg):
        out = bg
        if self.grade:
            ev = float(self.ev[i])
            ramp = np.arange(256, dtype=np.float32)
            base = np.interp(ramp, [0, 25, 125, 205, 255], [4, 25 * ev, 125 * ev, 205 * ev ** 0.72, 251])
            lut = np.rint(np.clip(base[:, None] * self.bg_tint[None, :], 0, 255)).astype(np.uint8)[None, :, :]
            out = cv.LUT(out, lut)
        if self.grain:
            h, w = out.shape[:2]
            y = (i * 23) % 61
            x = (i * 17) % 61
            n = self.noise_luma[y:y + h, x:x + w, None] + self.noise_chroma[y:y + h, x:x + w]
            out = np.clip(out.astype(np.float32) + n, 0, 255).astype(np.uint8)
        return out

    def result(self, i, fg, alpha, bg):
        foreground = self.prepare(i, fg, alpha)
        background = self.plate(i, bg)
        af = alpha.astype(np.float32) * (1.0 / 255.0)
        fg_lin = _SRGB_U8_TO_LIN[foreground]
        bg_lin = _SRGB_U8_TO_LIN[background]
        if self.wrap > 0.0:
            wrap_lin = _compute_wrap_lin(af, bg_lin, strength=self.wrap, threshold=0.72)
            if wrap_lin is not None:
                fg_lin = fg_lin + (1.0 - fg_lin) * wrap_lin
        comp_lin = fg_lin * af[:, :, None] + bg_lin * (1.0 - af[:, :, None])
        return _lin_to_srgb_u8_fast(comp_lin)
