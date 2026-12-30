"""Automated verification test suite for DepthStage Mac & Studio pipelines."""
import json
import sys
import tempfile
from pathlib import Path
import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'Mac'))
sys.path.insert(0, str(ROOT / 'Studio'))

import subject
import matte
import hair_matte
import finish
import render
import path_refine
import light_probe
import relight
import studio_render


def test_truedepth_far_veto_and_close_hand_preservation():
    """Far TrueDepth surfaces are vetoed; close z==0 hand dropouts stay solid."""
    h, w = 192, 108
    zh, zw = 64, 36
    alpha_raw = np.zeros((h, w), dtype=np.uint8)
    alpha_raw[15:185, 20:80] = 255          # person body + close hand
    alpha_raw[150:190, 82:106] = 180        # far blanket ghost

    z = np.full((zh, zw), 1.80, dtype=np.float32)
    z[6:56, 7:27] = 0.42
    z[45:60, 18:27] = 0.0                   # close-range TrueDepth dropout on hand
    z[40:45, 18:27] = 0.22                  # close wrist next to dropout

    fused = matte.fuse_truedepth(alpha_raw, z, cut=0.58)
    assert fused[155, 65] > 0.90, f'Close hand hole detected: {fused[155, 65]}'
    assert fused[175, 96] < 0.08, f'Far background blanket leaked: {fused[175, 96]}'
    assert np.isfinite(fused).all() and fused.min() >= 0.0 and fused.max() <= 1.0

    # Adjacent hard-far background (e.g. bed at 1.4m right next to a 0.5m wrist) must not leak
    alpha_adj = np.zeros((180, 320), dtype=np.uint8)
    alpha_adj[80:130, 40:260] = 255  # arm + wrist + adjacent leaked strip at rows 80..95
    z_adj = np.full((60, 107), 1.45, dtype=np.float32)
    z_adj[32:44, 13:87] = 0.50       # actual arm at 0.50m (rows 96..132 in full-res)
    fused_adj = matte.fuse_truedepth(alpha_adj, z_adj, cut=0.72)
    assert fused_adj[83, 150] < 0.15, f'Adjacent hard-far bedding leaked onto wrist: {fused_adj[83, 150]}'
    assert fused_adj[112, 150] > 0.95, f'Wrist itself was clipped: {fused_adj[112, 150]}'

    # Camouflaged close hand entering bottom-right border (RGB=0, TrueDepth=0.31m << cut=0.57m)
    alpha_camo = np.zeros((360, 640), dtype=np.uint8)
    alpha_camo[40:360, 80:320] = 255    # speaker face+torso
    z_camo = np.full((120, 214), 2.10, dtype=np.float32)
    z_camo[14:120, 26:106] = 0.37       # speaker
    z_camo[65:120, 165:205] = 0.31      # camouflaged raised hand at bottom-right border (bh=55 >= 14% of 120)
    bgr_camo = np.full((360, 640, 3), [110, 128, 168], dtype=np.uint8)  # warm tan skin camouflaged over tan wood
    fused_camo = matte.fuse_truedepth(alpha_camo, z_camo, cut=0.57, bgr=bgr_camo)
    assert fused_camo[280, 555] > 0.95, f'Camouflaged close hand interior not opaque: {fused_camo[280, 555]}'

    # Low-profile flat object hugging bottom edge (e.g. backpack on bed: bh=9 < 14% of 120, z=0.44m) must NOT be injected!
    alpha_bag = np.zeros((360, 640), dtype=np.uint8)
    alpha_bag[100:240, 0:460] = 255     # pointing arm
    z_bag = np.full((120, 214), 1.50, dtype=np.float32)
    z_bag[34:80, 0:153] = 0.52          # arm
    z_bag[111:120, 155:205] = 0.44      # flat 9px-tall backpack hugging bottom border
    fused_bag = matte.fuse_truedepth(alpha_bag, z_bag, cut=0.72, bgr=bgr_camo)
    assert fused_bag[350, 540] < 0.05, f'Flat bottom-edge backpack leaked into matte: {fused_bag[350, 540]}'


def test_multi_person_and_detached_blob_rejection():
    """Supports 2 talking heads while rejecting small detached floating blobs."""
    h, w = 360, 640
    zh, zw = 120, 214
    alpha_raw = np.zeros((h, w), dtype=np.uint8)
    # Person 1 (left) and Person 2 (right), both >= 1% of frame area
    alpha_raw[60:355, 60:220] = 255
    alpha_raw[80:355, 380:540] = 255
    # Small detached background smudge floating near top
    alpha_raw[20:42, 290:315] = 200

    z = np.full((zh, zw), 2.50, dtype=np.float32)
    z[20:118, 20:74] = 0.45   # Person 1 at 0.45m
    z[26:118, 126:180] = 0.72 # Person 2 at 0.72m

    fused = matte.fuse_truedepth(alpha_raw, z, cut=0.90)
    assert fused[200, 140] > 0.95, 'Person 1 dropped'
    assert fused[220, 460] > 0.95, 'Person 2 dropped'
    assert fused[30, 302] < 0.05, f'Floating detached blob survived: {fused[30, 302]}'

    # Also test distances_from_raw with 2 staggered speakers (0.45m close + 0.85m farther):
    # Speaker 2 covers far fewer pixels due to 1/z^2 scaling, yet must NEVER be vetoed!
    class _FakeTake:
        n = 6
        fps = 30
        fdepth = np.arange(6)
        def __init__(self, depth_map):
            self._z = depth_map
        def z(self, kind, j):
            return self._z

    z_stag = np.full((120, 214), 2.60, dtype=np.float32)
    z_stag[12:120, 16:102] = 0.45       # Speaker 1 (closer, large pixel area)
    z_stag[36:120, 142:184] = 0.85      # Speaker 2 (staggered farther, smaller area)
    a_stag = np.zeros((360, 640), dtype=np.uint8)
    a_stag[36:360, 48:306] = 255
    a_stag[108:360, 426:552] = 255
    with tempfile.TemporaryDirectory() as td:
        rd = Path(td)
        for k in range(6):
            cv.imwrite(str(rd / f'{k:06d}.png'), a_stag)
        cuts, z0 = matte.distances_from_raw(_FakeTake(z_stag), rd)
        assert cuts[3] > 1.00, f'Staggered Speaker 2 cut too shallow: cut={cuts[3]:.3f}m'
        assert 0.40 <= z0[3] <= 0.55, f'Primary speaker focus drifted: z0={z0[3]:.3f}m'
        fused_stag = matte.fuse_truedepth(a_stag, z_stag, cut=float(cuts[3]))
        assert fused_stag[220, 180] > 0.95, 'Speaker 1 dropped under auto cut'
        assert fused_stag[220, 490] > 0.95, f'Staggered Speaker 2 erased by auto cut: {fused_stag[220, 490]}'


def test_raised_hand_above_head_keeps_head_crown_protected():
    """A narrow raised hand above the head must not pull head-crown detection off the head."""
    mask = np.zeros((180, 100), dtype=np.uint8)
    # Head + torso
    mask[50:175, 25:75] = 1
    # Narrow raised index finger sticking far above head (width 6px < 22% of 50px)
    mask[10:55, 68:74] = 1
    hz = matte._detect_person_heads(mask)
    assert hz[60, 50] == 1, 'Actual head crown lost protection when hand rose above head'


def test_decontaminator_strips_white_and_pink_spill_and_preserves_face():
    """Strips both white-wall bloom and pink-curtain chroma spill while leaving face bit-identical."""
    h, w = 160, 160
    alpha = np.zeros((h, w), dtype=np.uint8)
    alpha[35:125, 35:125] = 255
    alpha[31:35, 35:125] = 150
    true_fg = np.full((h, w, 3), [28.0, 30.0, 36.0], dtype=np.float32)
    af = alpha[:, :, None] / 255.0
    decontam = finish.Decontaminator()

    # Case 1: Bright white wall bloom
    bg_white = np.full((h, w, 3), 240.0, dtype=np.float32)
    obs_w = np.rint(true_fg * af + bg_white * (1.0 - af)).astype(np.uint8)
    fg_w, _ = decontam(obs_w, alpha)
    assert np.array_equal(fg_w[80, 80], obs_w[80, 80]), 'Interior pixel altered on white bg'
    assert float(fg_w[33, 80].mean()) < 48.0, f'White wall rim remained: {fg_w[33, 80]}'

    # Case 2: Pink curtain chroma spill (BGR = 145, 110, 210 -> R-G = +100!)
    bg_pink = np.full((h, w, 3), [145.0, 110.0, 210.0], dtype=np.float32)
    obs_p = np.rint(true_fg * af + bg_pink * (1.0 - af)).astype(np.uint8)
    fg_p, _ = decontam(obs_p, alpha)
    assert np.array_equal(fg_p[80, 80], obs_p[80, 80]), 'Interior pixel altered on pink bg'
    rg_diff = float(fg_p[33, 80, 2]) - float(fg_p[33, 80, 1])
    assert rg_diff < 16.0, f'Pink curtain chroma spill remained: R-G={rg_diff}'

    # Case 3: Narrow warm skin finger on right edge next to large empty canvas
    # must NEVER pull dark/black void into the semi-transparent rim (push-pull bug regression)
    h3, w3 = 256, 256
    a3 = np.zeros((h3, w3), dtype=np.uint8)
    a3[80:200, 100:136] = 255
    a3[80:200, 136:142] = 160
    skin = np.full((h3, w3, 3), [110.0, 115.0, 165.0], dtype=np.float32)
    bg3 = np.full((h3, w3, 3), [120.0, 105.0, 160.0], dtype=np.float32)
    af3 = a3[:, :, None] / 255.0
    obs3 = np.rint(skin * af3 + bg3 * (1.0 - af3)).astype(np.uint8)
    fg3, _ = decontam(obs3, a3)
    rim_r = float(fg3[140, 138, 2])
    assert rim_r > 130.0, f'Dark rim bleed on sunlit finger edge: BGR={fg3[140, 138]}'


def test_linear_light_wrap_behavior():
    h, w = 128, 128
    fg = np.full((h, w, 3), 0.12, dtype=np.float32)
    alpha = np.zeros((h, w), dtype=np.float32)
    alpha[32:96, 32:96] = 1.0

    # Ordinary studio plaster wall (~185/255 sRGB = 0.49 linear) must NOT wrap pale haze onto hair!
    bg_plaster = np.full((h, w, 3), 185.0 / 255.0, dtype=np.float32)
    wrapped_plaster = finish.optical_light_wrap(fg, alpha, bg_plaster, strength=0.14)
    assert np.allclose(wrapped_plaster, fg, atol=1e-5), 'Normal studio plaster wall must not wrap pale glow onto hair'

    # Sunlit window (~245/255 sRGB = 0.91 linear) SHOULD wrap subtle warm/daylight bloom onto edge
    bg_bright = np.full((h, w, 3), 0.96, dtype=np.float32)
    wrapped_bright = finish.optical_light_wrap(fg, alpha, bg_bright, strength=0.18)
    assert wrapped_bright[33, 64].mean() > fg[33, 64].mean() + 0.015, 'Bright sunlit window should wrap onto edge'
    assert abs(wrapped_bright[64, 64].mean() - fg[64, 64].mean()) < 0.005, 'Deep interior must stay unaffected'


def test_hair_matte_c1_tiles_ir_shadow_and_linear_unmixing():
    """Tests zero-seam C1 tile blending, SAM2/IR-shadow bump rejection, and linear-light hair unmixing."""
    # 1. C1 tile_blend_window: interior tile seam sums to 1.0 smoothly across overlap band
    ov = 128
    w_left = hair_matte.tile_blend_window(512, 512, ov, True, True, True, False)
    w_right = hair_matte.tile_blend_window(512, 512, ov, True, True, False, True)
    overlap_sum = w_left[:, 512 - ov:] + w_right[:, :ov]
    assert np.allclose(overlap_sum, 1.0, atol=1e-5), f'Tile overlap sum deviated from 1.0: min={overlap_sum.min()}, max={overlap_sum.max()}'
    assert float(w_left[256, -1]) < 0.01 and float(w_right[256, 0]) < 0.01, 'Interior seam weight must decay to ~0'

    # 2. SAM 2.1 + IR-shadow trimap cleanly rejects a hallucinated bedsheet bump sticking off an arm
    h, w = 240, 320
    bgr = np.full((h, w, 3), 180, dtype=np.uint8)
    af = np.zeros((h, w), dtype=np.uint8)
    af[120:180, 40:280] = 255  # real forearm
    af[95:125, 100:150] = 255  # hallucinated bedsheet bump above forearm
    sam = np.zeros((h, w), dtype=np.uint8)
    sam[120:180, 40:280] = 255  # SAM 2.1 tracks ONLY real forearm
    z = np.full((80, 106), 1.60, dtype=np.float32)  # far bed
    z[40:60, 13:93] = 0.50  # close forearm
    z[31:41, 33:50] = 0.0   # IR occlusion shadow right on the bump!
    tri, _ = hair_matte.build_precision_trimap(bgr, af, z, cut=0.75, sam_u8=sam)
    assert tri[105, 125] != 255, f'Hallucinated bump in IR shadow must not be FG=255, got {tri[105, 125]}'
    assert tri[150, 160] == 255, f'Forearm interior must stay FG=255, got {tri[150, 160]}'

    # 3. Close dark backpack/bed corner rejected by both subject.extend Case B & build_precision_trimap
    bgr_bp = np.full((h, w, 3), 25, dtype=np.uint8)
    af_bp = np.zeros((h, w), dtype=np.uint8)
    af_bp[100:240, 0:90] = 255
    raw_bp = af_bp.copy()
    sam_bp = af_bp.copy()
    z_bp = np.full((80, 106), 1.80, dtype=np.float32)
    z_bp[33:80, 0:30] = 0.50
    z_bp[45:80, 65:106] = 0.30
    ext_bp, _ = subject.extend(raw_bp.astype(np.float32) / 255.0, z_bp, cut=0.75, bgr=bgr_bp)
    assert float(ext_bp[160:230, 210:310].max()) < 0.10, f'Dark backpack must be rejected by Case B, got {ext_bp[160:230, 210:310].max()}'
    af_leaked = af_bp.copy()
    af_leaked[140:240, 200:320] = 255
    tri_bp, _ = hair_matte.build_precision_trimap(bgr_bp, af_leaked, z_bp, cut=0.75, sam_u8=sam_bp, raw_u8=raw_bp)
    assert tri_bp[190, 260] == 0, f'Leaked close prop with sam=0 & raw=0 must be BG=0, got {tri_bp[190, 260]}'

    # 4. Collar-safe trimap prevents 3x3 TrueDepth staircase from slicing solid ear/torso silhouette
    af_edge = np.zeros((300, 300), dtype=np.uint8)
    af_edge[100:260, 60:180] = 255
    z_edge = np.full((100, 100), 1.80, dtype=np.float32)
    z_edge[35:85, 20:58] = 0.50
    tri_edge, _ = hair_matte.build_precision_trimap(np.full((300, 300, 3), 120, np.uint8), af_edge, z_edge, cut=0.75, sam_u8=af_edge, raw_u8=af_edge)
    assert tri_edge[180, 179] == 128 and tri_edge[180, 181] == 128, f'Collar violated by TrueDepth staircase: {tri_edge[180, 177:184]}'

    # 5. Moving z==0 finger interior preserved as FG=255 when SAM & fused both confirm solid foreground
    af_fin = np.zeros((300, 300), dtype=np.uint8)
    af_fin[100:240, 120:180] = 255
    z_fin = np.full((100, 100), 1.80, dtype=np.float32)
    z_fin[33:80, 40:60] = 0.0
    tri_fin, _ = hair_matte.build_precision_trimap(np.full((300, 300, 3), 150, np.uint8), af_fin, z_fin, cut=0.75, sam_u8=af_fin, raw_u8=af_fin)
    assert tri_fin[170, 150] == 255, f'Solid moving z==0 finger lost FG=255: got {tri_fin[170, 150]}'

    # 6. Decontaminator protects warm ear/cheek skin from hair-darkening while stripping cool hair halo!
    decontam = finish.Decontaminator()
    hh, ww = 256, 256
    a_sk = np.zeros((hh, ww), dtype=np.uint8)
    a_sk[40:240, 60:196] = 255
    a_sk[40:240, 196:200] = 160
    fg_true = np.full((hh, ww, 3), [115, 130, 178], dtype=np.uint8)
    fg_true[40:95, :] = [32, 34, 38]
    bg_white = np.full((hh, ww, 3), [225, 225, 225], dtype=np.uint8)
    af_sk = (a_sk.astype(np.float32) / 255.0)[:, :, None]
    img_sk = finish._lin_to_srgb_u8_fast(finish._SRGB_U8_TO_LIN[fg_true] * af_sk + finish._SRGB_U8_TO_LIN[bg_white] * (1.0 - af_sk))
    fg_sk, _ = decontam(img_sk, a_sk)
    skin_rim_luma = float(fg_sk[120, 197].mean())
    assert skin_rim_luma > 120.0, f'Warm ear/cheek skin rim was darkened by hair pull: BGR={fg_sk[120, 197]}'

    # 7. Linear-light dark-hair-over-white-wall compositing removes sRGB gamma whiteness
    f_srgb = np.array([0.04, 0.04, 0.04], dtype=np.float32)
    b_srgb = np.array([0.90, 0.90, 0.90], dtype=np.float32)
    a_half = 0.5
    lin_comp = finish._linear_to_srgb_np(finish._srgb_to_linear_np(f_srgb) * a_half + finish._srgb_to_linear_np(b_srgb) * (1 - a_half))
    dark_wall = np.array([0.20, 0.14, 0.10], dtype=np.float32)
    comp_dark_lin = finish._linear_to_srgb_np(finish._srgb_to_linear_np(f_srgb) * a_half + finish._srgb_to_linear_np(dark_wall) * (1 - a_half))
    assert comp_dark_lin[0] < 0.16, f'Linear hair over dark wood should stay crisp dark, got {comp_dark_lin}'
    assert lin_comp[0] > 0.60, 'Physical camera mixing of dark hair + white wall raises sRGB luma above 0.60'


def test_studio_camera_transform_intrinsics_and_bounds():
    """Tests actual studio_render.py coordinate, 35mm full-frame intrinsic, and room-bounds math."""
    R_bl, T_bl = studio_render.pose_matrix_numpy(np.eye(3), [0.0, 0.0, 0.0], heading_deg=0.0, eye_height=1.42)
    assert abs(np.linalg.det(R_bl) - 1.0) < 1e-9
    assert np.allclose(R_bl[:, 0], [1, 0, 0])
    assert np.allclose(R_bl[:, 1], [0, 0, 1])
    assert np.allclose(-R_bl[:, 2], [0, 1, 0])
    assert np.allclose(T_bl, [0, 0, 1.42])

    # Exact 35mm full-frame portrait check for 1080x1920 iPhone front camera
    lens_mm, sx, sy = studio_render.intrinsics_to_blender([1298.7, 1298.7, 549.0, 956.2], 1080, 1920)
    assert abs(lens_mm - 1298.7 * 36.0 / 1920.0) < 1e-6
    assert abs(sx - (-(549.0 - 540.0) / 1920.0)) < 1e-9
    assert abs(sy - ((956.2 - 960.0) / 1920.0)) < 1e-9

    # Wall-clipping protection when walking 4 metres sideways
    frames = [dict(R=np.eye(3).tolist(), T=[4.0, 0.0, 0.0])]
    scale = studio_render.compute_room_scale(frames, heading_deg=0.0, eye_height=1.42)
    assert scale > 2.0, f'Expected trajectory scale > 2.0 for 4m walk, got {scale}'


def test_render_cli_cache_fingerprints_and_zero_heading():
    args = render.build_parser().parse_args(['/tmp/fake_take', '--heading', '0.0', '--settled'])
    assert args.heading == 0.0 and args.settled is True and args.no_refine is False
    args_nr = render.build_parser().parse_args(['/tmp/fake_take', '--no-refine'])
    assert args_nr.no_refine is True
    # Cache fingerprints must differ when settled, heading, fstop, camera, or lighting digest change
    p1 = render.plate_fingerprint('Studio3D', 'CYCLES', 0.667, 24, 0.0, 2.8, 0.55, False, True, cam_hash='aaa', lighting_hash='l1')
    p2 = render.plate_fingerprint('Studio3D', 'CYCLES', 0.667, 24, 0.0, 2.8, 0.55, True, True, cam_hash='aaa', lighting_hash='l1')
    p3 = render.plate_fingerprint('Studio3D', 'CYCLES', 0.667, 24, 15.0, 2.8, 0.55, False, True, cam_hash='aaa', lighting_hash='l1')
    p4 = render.plate_fingerprint('Studio3D', 'CYCLES', 0.667, 24, 0.0, 2.8, 0.55, False, True, cam_hash='bbb', lighting_hash='l1')
    p5 = render.plate_fingerprint('Studio3D', 'CYCLES', 0.667, 24, 0.0, 2.8, 0.55, False, True, cam_hash='aaa', lighting_hash='l2')
    assert len({json.dumps(p, sort_keys=True) for p in (p1, p2, p3, p4, p5)}) == 5


def test_path_refine_loop_closure_and_empty_edges():
    """Tests path_refine relocalization consensus and empty-edge shape safety."""
    # Empty local_edges must preserve (0, 8) shape without IndexError
    with tempfile.TemporaryDirectory() as td:
        obs = Path(td) / 'obs.npz'
        np.savez(obs)
        class _Dummy:
            k = {'rear': np.tile([800., 800., 320., 180.], (5, 1))}
        res = path_refine.local_edges(_Dummy(), {'backR': np.tile(np.eye(3), (5, 1, 1))}, obs)
        assert res.shape == (0, 8), f'Expected (0, 8) empty edges, got {res.shape}'

    # Synthetic loop closure: 20 features observed at frame 0 and frame 10 after camera shift [+0.25, -0.05, +0.10]
    R = np.tile(np.eye(3), (12, 1, 1))
    rng = np.random.default_rng(7)
    pts_w = np.column_stack([rng.uniform(-0.8, 0.8, 20), rng.uniform(-0.6, 0.6, 20), rng.uniform(1.2, 2.5, 20)])
    shift = np.array([0.25, -0.05, 0.10])
    pts_j = pts_w - shift
    uv_i = pts_w[:, :2] / pts_w[:, 2:3]
    uv_j = pts_j[:, :2] / pts_j[:, 2:3]
    q = np.column_stack([uv_i, pts_w[:, 2], uv_i, uv_j, pts_j[:, 2], uv_j])
    loops = path_refine.relocalizations([(0, 10, q)], R)
    assert loops.shape == (1, 8)
    assert np.allclose(loops[0, 2:5], shift, atol=1e-4), f'Loop translation mismatch: {loops[0, 2:5]}'


def test_light_probe_cct_sh_and_truedepth_relighting():
    """Tests Kelvin CCT math, SH irradiance directionality, TrueDepth sphere normals, and relighting."""
    # 1. McCamy CCT accuracy on D65 daylight and warm tungsten
    cct_d65 = light_probe.rgb_to_cct([1.0, 1.0, 1.0])
    assert 6200.0 <= cct_d65 <= 6800.0, f'Expected ~6500K for D65, got {cct_d65}'
    warm_rgb = light_probe.cct_to_linear_rgb(3000.0)
    assert warm_rgb[0] > warm_rgb[1] > warm_rgb[2], f'Expected warm R>G>B for 3000K, got {warm_rgb}'
    assert 2700.0 <= light_probe.rgb_to_cct(warm_rgb) <= 3400.0

    # 2. SH directional irradiance: bright light on +X yields strictly higher irradiance for +X vs -X normals
    dirs, dw = light_probe.equirect_directions(64, 128)
    env_x = np.full((64, 128, 3), 0.10, dtype=np.float32)
    env_x[dirs[:, :, 0] > 0.7] = [3.0, 2.4, 1.6]  # warm bright window at +X
    sh_x = light_probe.fit_sh_from_equirect(env_x, dw)
    e_pos = light_probe.eval_sh_irradiance(sh_x, np.array([[1.0, 0.0, 0.0]], dtype=np.float32))[0]
    e_neg = light_probe.eval_sh_irradiance(sh_x, np.array([[-1.0, 0.0, 0.0]], dtype=np.float32))[0]
    assert e_pos.mean() > e_neg.mean() * 2.5, f'SH failed directional contrast: +X={e_pos}, -X={e_neg}'

    # 3. TrueDepth 3D normals on synthetic front-facing convex sphere (face proxy at Z = 0.50m, R = 0.10m)
    zh, zw = 120, 160
    k_intr = np.array([140.0, 140.0, 80.0, 60.0], dtype=np.float32)
    xs, ys = np.meshgrid(np.arange(zw, dtype=np.float32) + 0.5, np.arange(zh, dtype=np.float32) + 0.5)
    X_plane = (xs - k_intr[2]) / k_intr[0] * 0.45
    Y_plane = (ys - k_intr[3]) / k_intr[1] * 0.45
    r2 = X_plane ** 2 + Y_plane ** 2
    inside = r2 < 0.095 ** 2
    z_sph = np.where(inside, 0.50 - np.sqrt(np.maximum(0.0, 0.10 ** 2 - r2)), 2.20).astype(np.float32)
    n_cam = relight.truedepth_normals_cam(z_sph, k_intr, lens=None, fg_mask_z=inside.astype(np.float32))
    # Nose tip (center) points straight toward camera (-Z); right side (+u) points +X; left side (-u) points -X
    assert n_cam[60, 80, 2] < -0.90, f'Center sphere normal should point -Z, got {n_cam[60, 80]}'
    assert n_cam[60, 96, 0] > 0.20, f'Right cheek normal should point +X, got {n_cam[60, 96]}'
    assert n_cam[60, 64, 0] < -0.20, f'Left cheek normal should point -X, got {n_cam[60, 64]}'

    # 4. End-to-end TrueDepthRelighter: warm studio env warms lamp-facing side over opposite side,
    #    AND grazing rim must NOT lift pure-black shirt/hair pixels into milky gray!
    class _FakeRelightTake:
        meta = {}
        rot = {'TrueDepth': 0}
        fdepth = np.array([0])
        k = {'TrueDepth': np.array([k_intr])}
        def size(self, name='TrueDepth'): return (zw, zh)
        def z(self, kind, j): return z_sph

    env_neutral = np.full((64, 128, 3), 0.50, dtype=np.float32)
    rel = relight.TrueDepthRelighter(
        _FakeRelightTake(), env_neutral, env_x, np.array([np.eye(3)]), heading_deg=0.0, strength=0.80, rim_strength=0.18
    )
    fg = np.full((zh, zw, 3), 140, dtype=np.uint8)
    alpha = (inside.astype(np.uint8) * 255)
    out = rel.relight_frame(0, fg, alpha)
    r_px = out[60, 96].astype(float)  # BGR
    l_px = out[60, 64].astype(float)
    assert r_px[2] > r_px[0] + 10.0, f'Window-facing cheek not warmed: BGR={r_px}'
    assert r_px.mean() > l_px.mean() + 8.0, f'Directional shading failed: right={r_px}, left={l_px}'

    # Dark cloth protection under grazing rim: pure black interior/edge stays deep black (< 24/255)
    fg_black = np.full((zh, zw, 3), 2, dtype=np.uint8)
    out_black = rel.relight_frame(0, fg_black, alpha)
    assert int(out_black[inside].max()) < 26, f'Grazing rim lifted black fabric too high: max={out_black[inside].max()}'

    # Depth-cliff boundary protection: sphere edge ring (2px inside boundary) must not flip to 90-deg cliff noise
    eroded_in = cv.erode(inside.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    ring = inside & (~eroded_in)
    assert float(np.abs(n_cam[ring, 2]).mean()) > 0.35, f'Depth cliff corrupted boundary normals: {np.abs(n_cam[ring, 2]).mean()}'

    # 5. studio_render ray_box_hit + heading rotation sanity
    hit_z, ax_z = studio_render.ray_box_hit((0.0, 0.0, 1.42), (0.0, 0.0, 1.0))
    assert ax_z == 'Z' and abs(hit_z[2] - 2.90) < 0.02
    hit_x, ax_x = studio_render.ray_box_hit((0.0, 0.0, 1.42), (-1.0, 0.0, 0.0))
    assert ax_x == 'X' and hit_x[0] < -2.20
    rot_env = light_probe.rotate_env_heading(env_x, 90.0)
    sh_rot = light_probe.fit_sh_from_equirect(rot_env, dw)
    e_py = light_probe.eval_sh_irradiance(sh_rot, np.array([[0.0, 1.0, 0.0]], dtype=np.float32))[0]
    e_ny = light_probe.eval_sh_irradiance(sh_rot, np.array([[0.0, -1.0, 0.0]], dtype=np.float32))[0]
    assert e_py.mean() > e_ny.mean() * 2.5, 'rotate_env_heading(+90) failed to rotate +X light to +Y'

    with tempfile.TemporaryDirectory() as td:
        work = Path(td)
        (work / 'alpha').mkdir()
        params = matte.matte_fingerprint(matte.DEFAULT_BIREFNET, 1792, None, True)
        (work / 'alpha' / 'params.json').write_text(json.dumps(params))
        for k in range(3):
            cv.imwrite(str(work / 'alpha' / f'{k:06d}.png'), np.zeros((8, 8), np.uint8))
        assert matte.is_cache_valid(work, 3, params) is True
        changed = matte.matte_fingerprint(matte.DEFAULT_BIREFNET, 1344, None, True)
        assert matte.is_cache_valid(work, 3, changed) is False


if __name__ == '__main__':
    tests = [
        test_truedepth_far_veto_and_close_hand_preservation,
        test_multi_person_and_detached_blob_rejection,
        test_raised_hand_above_head_keeps_head_crown_protected,
        test_decontaminator_strips_white_and_pink_spill_and_preserves_face,
        test_linear_light_wrap_behavior,
        test_hair_matte_c1_tiles_ir_shadow_and_linear_unmixing,
        test_studio_camera_transform_intrinsics_and_bounds,
        test_render_cli_cache_fingerprints_and_zero_heading,
        test_path_refine_loop_closure_and_empty_edges,
        test_light_probe_cct_sh_and_truedepth_relighting,
    ]
    for fn in tests:
        fn()
        print('PASS', fn.__name__)
