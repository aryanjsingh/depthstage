"""DepthStage 3D Studio Set builder and 6-DoF Blender renderer.

Builds a photorealistic, architectural warm-modern studio room using local CC0
Polyhaven assets and renders all frames driven directly by DepthStage's solved
rear-LiDAR + IMU Camera.json (exact 35mm full-frame pinhole intrinsics, 6-DoF
pose, dynamic TrueDepth focus tracking, and true 3D Cycles motion blur).
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np

STUDIO_DIR = Path(__file__).resolve().parent
ASSETS_DIR = STUDIO_DIR / 'Assets'


def pose_matrix_numpy(R_rt, T_rt, heading_deg=0.0, eye_height=1.42, room_scale=1.0):
    """Pure-NumPy DepthStage (right, down, forward) -> Blender (right, forward, up) transform."""
    W = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]], dtype=np.float64)
    C = np.diag([1.0, -1.0, -1.0])
    ang = math.radians(heading_deg)
    H_z = np.array([
        [math.cos(ang), -math.sin(ang), 0.0],
        [math.sin(ang), math.cos(ang), 0.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    R_bl = H_z @ W @ np.asarray(R_rt, dtype=np.float64) @ C
    T_bl = H_z @ (W @ np.asarray(T_rt, dtype=np.float64)) / max(room_scale, 1.0)
    T_bl = T_bl + np.array([0.0, 0.0, eye_height], dtype=np.float64)
    return R_bl, T_bl


def intrinsics_to_blender(K, w_px, h_px, sensor_width_mm=36.0):
    """Exact pinhole intrinsics for Blender `sensor_fit='AUTO'` (fits sensor_width to max(w, h)).

    For 1080x1920 portrait video, `AUTO` assigns 36mm to the vertical 1920px axis
    (exact 35mm full-frame portrait: 20.25 x 36.0 mm) and Blender computes both
    `shift_x` and `shift_y` as fractions of `max(w_px, h_px)`.
    """
    fx, fy, cx, cy = [float(v) for v in K]
    denom = float(max(w_px, h_px))
    f_avg = 0.5 * (fx + fy)
    lens_mm = f_avg * sensor_width_mm / denom
    shift_x = -(cx - 0.5 * w_px) / denom
    shift_y = (cy - 0.5 * h_px) / denom
    return lens_mm, shift_x, shift_y


def compute_room_scale(frames, heading_deg, eye_height, bounds=(-2.35, 2.45, -2.00, 2.65, 0.0, 2.95), margin=0.55):
    """Scale trajectory gently if the user walks >2m so the camera never clips through walls."""
    x0, x1, y0, y1, z0, z1 = bounds
    scale = 1.0
    for fd in frames:
        _, T_bl = pose_matrix_numpy(fd['R'], fd['T'], heading_deg, eye_height, room_scale=1.0)
        dx, dy, dz = T_bl[0], T_bl[1], T_bl[2] - eye_height
        if dx > 0:
            scale = max(scale, dx / max(x1 - margin, 0.2))
        elif dx < 0:
            scale = max(scale, (-dx) / max(-x0 - margin, 0.2))
        if dy > 0:
            scale = max(scale, dy / max(y1 - margin, 0.2))
        elif dy < 0:
            scale = max(scale, (-dy) / max(-y0 - margin, 0.2))
        if dz > 0:
            scale = max(scale, dz / max(z1 - eye_height - margin, 0.2))
        elif dz < 0:
            scale = max(scale, (-dz) / max(eye_height - z0 - margin, 0.2))
    return float(scale)


if 'bpy' in sys.modules or any('blender' in a.lower() for a in sys.argv[:1]):
    import bpy
    import bmesh
    from mathutils import Matrix


def parse_args():
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    p = argparse.ArgumentParser(description='DepthStage 3D Studio Renderer')
    p.add_argument('--camera', required=True, help='Path to Camera.json')
    p.add_argument('--output', required=True, help='Output directory for rendered PNG plates')
    p.add_argument('--engine', default='CYCLES', choices=['CYCLES', 'BLENDER_EEVEE'])
    p.add_argument('--scale', type=float, default=0.667, help='Render resolution scale vs Camera.json')
    p.add_argument('--samples', type=int, default=24, help='Cycles/EEVEE sample count')
    p.add_argument('--fstop', type=float, default=2.8, help='Camera aperture f-stop (true 35mm full-frame)')
    p.add_argument('--focus', type=float, default=0.55, help='Fallback camera focus distance in metres')
    p.add_argument('--focus-track', default='', help='Optional subject-depth.npy for per-frame TrueDepth focus tracking')
    p.add_argument('--heading', type=float, default=None, help='Extra studio yaw rotation in degrees (auto from --lighting if omitted)')
    p.add_argument('--lighting', default='', help='Optional Lighting.json from dual-camera HDR light probe')
    p.add_argument('--export-env', default='', help='Optional path to export 360x180 linear StudioEnv.exr at speaker position')
    p.add_argument('--eye-height', type=float, default=1.42, help='Camera starting Z height in metres')
    p.add_argument('--frames', default='', help='Optional comma-separated 0-based frame indices to render')
    p.add_argument('--save-blend', default='', help='Optional path to save reusable .blend scene')
    p.add_argument('--mood', default='daylight', choices=['daylight', 'warm_evening'])
    p.add_argument('--render-mode', default='beauty', choices=['beauty', 'clay', 'wireframe'],
                   help='Render pass: photorealistic beauty, AO clay, or metric 6-DoF wireframe')
    p.add_argument('--motion-blur', type=float, default=0.55, help='Cycles camera motion blur shutter fraction (0 to disable)')
    return p.parse_args(argv)


def generate_artwork_textures(art_dir: Path):
    """Create minimalist fine-art prints procedurally (original work, zero external licenses)."""
    art_dir.mkdir(parents=True, exist_ok=True)
    p1 = art_dir / 'print_misty_forest.png'
    if not p1.exists():
        h, w = 1024, 820
        y = np.linspace(0, 1, h, dtype=np.float32)[:, None]
        x = np.linspace(0, 1, w, dtype=np.float32)[None, :]
        sky = np.stack([0.86 - 0.14 * y, 0.87 - 0.12 * y, 0.82 - 0.13 * y], axis=-1)
        rng = np.random.default_rng(42)
        img = sky.copy()
        layers = [
            (0.46, 0.055, (0.58, 0.62, 0.56), 0.72),
            (0.56, 0.065, (0.39, 0.45, 0.39), 0.85),
            (0.67, 0.050, (0.24, 0.30, 0.25), 0.92),
            (0.78, 0.040, (0.14, 0.19, 0.16), 0.98),
        ]
        for base_y, amp, col, alpha in layers:
            ridge = base_y + amp * np.sin(x * 5.2 + base_y * 12) + 0.022 * np.cos(x * 13.7 + base_y * 7)
            canopy = 0.014 * np.sin(x * 65.0 + base_y * 30) * np.cos(x * 29.0)
            mask = np.clip((y - (ridge + canopy)) * 38.0, 0.0, 1.0)
            mist = np.exp(-((y - base_y) / 0.18) ** 2) * 0.22
            c = np.array(col, dtype=np.float32)[None, None, :] * (1 - mist[:, :, None]) + sky * mist[:, :, None]
            img = img * (1 - mask[:, :, None] * alpha) + c * (mask[:, :, None] * alpha)
        img = np.clip(img + rng.normal(0, 0.012, img.shape), 0, 1)
        mat = np.full((h, w, 3), [0.92, 0.90, 0.86], dtype=np.float32)
        bx, by = int(w * 0.11), int(h * 0.10)
        mat[by:h - by, bx:w - bx] = img[by:h - by, bx:w - bx]
        mat[by:by + 3, bx:w - bx] *= 0.85
        mat[by:h - by, bx:bx + 3] *= 0.88
        im = bpy.data.images.new('art1', width=w, height=h, alpha=False)
        rgba = np.ones((h, w, 4), dtype=np.float32)
        rgba[:, :, :3] = mat[::-1]
        im.pixels.foreach_set(rgba.ravel())
        im.filepath_raw = str(p1)
        im.file_format = 'PNG'
        im.save()
        bpy.data.images.remove(im)

    p2 = art_dir / 'print_geometric.png'
    if not p2.exists():
        h, w = 900, 720
        y = np.linspace(0, 1, h, dtype=np.float32)[:, None]
        x = np.linspace(0, 1, w, dtype=np.float32)[None, :]
        img = np.full((h, w, 3), [0.91, 0.88, 0.82], dtype=np.float32)
        arch = ((x - 0.50) ** 2 / 0.095 + np.maximum(0, 0.44 - y) ** 2 / 0.065 <= 1.0) & (y >= 0.22) & (y <= 0.78) & (np.abs(x - 0.50) <= 0.308)
        img[arch] = [0.68, 0.38, 0.26]
        circ = ((x - 0.38) ** 2 + (y - 0.58) ** 2) <= 0.022
        img[circ] = [0.16, 0.17, 0.18]
        rect = (x >= 0.48) & (x <= 0.78) & (y >= 0.52) & (y <= 0.74)
        img[rect] = [0.79, 0.72, 0.59]
        rng = np.random.default_rng(7)
        img = np.clip(img + rng.normal(0, 0.01, img.shape), 0, 1)
        im = bpy.data.images.new('art2', width=w, height=h, alpha=False)
        rgba = np.ones((h, w, 4), dtype=np.float32)
        rgba[:, :, :3] = img[::-1]
        im.pixels.foreach_set(rgba.ravel())
        im.filepath_raw = str(p2)
        im.file_format = 'PNG'
        im.save()
        bpy.data.images.remove(im)
    return p1, p2


def make_interior_plaster(name, base_color=(0.86, 0.83, 0.78, 1.0), roughness=0.80, bump_strength=0.03):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    bsdf = nt.nodes.new('ShaderNodeBsdfPrincipled')
    bsdf.inputs['Base Color'].default_value = base_color
    bsdf.inputs['Roughness'].default_value = roughness
    nt.links.new(bsdf.outputs['BSDF'], out.inputs['Surface'])

    tc = nt.nodes.new('ShaderNodeTexCoord')
    noise = nt.nodes.new('ShaderNodeTexNoise')
    noise.inputs['Scale'].default_value = 42.0
    noise.inputs['Detail'].default_value = 6.0
    noise.inputs['Roughness'].default_value = 0.65
    bump = nt.nodes.new('ShaderNodeBump')
    bump.inputs['Strength'].default_value = bump_strength
    bump.inputs['Distance'].default_value = 0.004
    nt.links.new(tc.outputs['Object'], noise.inputs['Vector'])
    nt.links.new(noise.outputs['Fac'], bump.inputs['Height'])
    nt.links.new(bump.outputs['Normal'], bsdf.inputs['Normal'])
    return mat


def make_woven_rug_mat(name):
    """Procedural geometric woven wool rug with subtle linear rib texture and fiber bump."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    bsdf = nt.nodes.new('ShaderNodeBsdfPrincipled')
    bsdf.inputs['Roughness'].default_value = 0.95
    if 'Sheen Weight' in bsdf.inputs:
        bsdf.inputs['Sheen Weight'].default_value = 0.35
    nt.links.new(bsdf.outputs['BSDF'], out.inputs['Surface'])

    tc = nt.nodes.new('ShaderNodeTexCoord')
    wave = nt.nodes.new('ShaderNodeTexWave')
    wave.wave_type = 'BANDS'
    wave.bands_direction = 'Y'
    wave.inputs['Scale'].default_value = 6.5
    wave.inputs['Distortion'].default_value = 0.6
    wave.inputs['Detail'].default_value = 3.0
    nt.links.new(tc.outputs['Object'], wave.inputs['Vector'])

    mix = nt.nodes.new('ShaderNodeMix')
    mix.data_type = 'RGBA'
    mix.inputs['A'].default_value = (0.58, 0.54, 0.48, 1.0)
    mix.inputs['B'].default_value = (0.44, 0.41, 0.37, 1.0)
    nt.links.new(wave.outputs['Fac'], mix.inputs['Factor'])
    nt.links.new(mix.outputs['Result'], bsdf.inputs['Base Color'])

    noise = nt.nodes.new('ShaderNodeTexNoise')
    noise.inputs['Scale'].default_value = 120.0
    noise.inputs['Detail'].default_value = 8.0
    bump = nt.nodes.new('ShaderNodeBump')
    bump.inputs['Strength'].default_value = 0.25
    bump.inputs['Distance'].default_value = 0.008
    nt.links.new(tc.outputs['Object'], noise.inputs['Vector'])
    nt.links.new(noise.outputs['Fac'], bump.inputs['Height'])
    nt.links.new(bump.outputs['Normal'], bsdf.inputs['Normal'])
    return mat


def make_pbr_mat(name, diffuse_path=None, normal_path=None, base_color=(0.7, 0.7, 0.7, 1.0),
                 roughness=0.55, metallic=0.0, uv_scale=(1.0, 1.0, 1.0), normal_strength=0.6,
                 tint=None):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    bsdf = nt.nodes.new('ShaderNodeBsdfPrincipled')
    bsdf.inputs['Base Color'].default_value = base_color
    bsdf.inputs['Roughness'].default_value = roughness
    bsdf.inputs['Metallic'].default_value = metallic
    nt.links.new(bsdf.outputs['BSDF'], out.inputs['Surface'])

    if diffuse_path or normal_path:
        tc = nt.nodes.new('ShaderNodeTexCoord')
        mp = nt.nodes.new('ShaderNodeMapping')
        mp.inputs['Scale'].default_value = uv_scale
        nt.links.new(tc.outputs['Object'], mp.inputs['Vector'])

        if diffuse_path and Path(diffuse_path).exists():
            tex = nt.nodes.new('ShaderNodeTexImage')
            tex.image = bpy.data.images.load(str(diffuse_path), check_existing=True)
            tex.projection = 'BOX'
            tex.projection_blend = 0.2
            nt.links.new(mp.outputs['Vector'], tex.inputs['Vector'])
            if tint is not None:
                mix = nt.nodes.new('ShaderNodeMix')
                mix.data_type = 'RGBA'
                mix.blend_type = 'MULTIPLY'
                mix.inputs['Factor'].default_value = 1.0
                mix.inputs['B'].default_value = (*tint, 1.0)
                nt.links.new(tex.outputs['Color'], mix.inputs['A'])
                nt.links.new(mix.outputs['Result'], bsdf.inputs['Base Color'])
            else:
                nt.links.new(tex.outputs['Color'], bsdf.inputs['Base Color'])

        if normal_path and Path(normal_path).exists():
            ntex = nt.nodes.new('ShaderNodeTexImage')
            ntex.image = bpy.data.images.load(str(normal_path), check_existing=True)
            ntex.image.colorspace_settings.name = 'Non-Color'
            ntex.projection = 'BOX'
            ntex.projection_blend = 0.2
            nmap = nt.nodes.new('ShaderNodeNormalMap')
            nmap.inputs['Strength'].default_value = normal_strength
            nt.links.new(mp.outputs['Vector'], ntex.inputs['Vector'])
            nt.links.new(ntex.outputs['Color'], nmap.inputs['Color'])
            nt.links.new(nmap.outputs['Normal'], bsdf.inputs['Normal'])
    return mat


def make_emissive_mat(name, color=(1.0, 0.80, 0.55, 1.0), strength=6.0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    bsdf = nt.nodes.new('ShaderNodeBsdfPrincipled')
    bsdf.inputs['Base Color'].default_value = color
    bsdf.inputs['Roughness'].default_value = 0.35
    bsdf.inputs['Emission Color'].default_value = color
    bsdf.inputs['Emission Strength'].default_value = strength
    nt.links.new(bsdf.outputs['BSDF'], out.inputs['Surface'])
    return mat


def make_image_mat(name, img_path, roughness=0.42):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    bsdf = nt.nodes.new('ShaderNodeBsdfPrincipled')
    bsdf.inputs['Roughness'].default_value = roughness
    tex = nt.nodes.new('ShaderNodeTexImage')
    tex.image = bpy.data.images.load(str(img_path), check_existing=True)
    nt.links.new(tex.outputs['Color'], bsdf.inputs['Base Color'])
    nt.links.new(bsdf.outputs['BSDF'], out.inputs['Surface'])
    return mat


def add_box(name, center, size, mat, rot_z=0.0, bevel=0.0):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=center)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = size
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    obj.rotation_euler = (0.0, 0.0, rot_z)
    if bevel > 0.0:
        mod = obj.modifiers.new('Bevel', 'BEVEL')
        mod.width = bevel
        mod.segments = 2
    if obj.data.materials:
        obj.data.materials[0] = mat
    else:
        obj.data.materials.append(mat)
    return obj


def add_pleated_curtain(name, x_base, y_center, width_y, z_bot, z_top, mat, folds=4.5, seed=0):
    """Build a realistic sinusoidal pleated cloth drapery mesh with gentle lower flare."""
    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    bm = bmesh.new()
    ny, nz = 44, 24
    verts = []
    for iz in range(nz + 1):
        v = iz / nz  # 0 at bottom, 1 at top rod
        z = z_bot + v * (z_top - z_bot)
        # Curtains hang slightly wider & softer toward the floor
        flare = 1.0 + 0.14 * (1.0 - v) ** 1.4
        row = []
        for iy in range(ny + 1):
            u = iy / ny
            y = y_center + (u - 0.5) * width_y * flare
            pleat = 0.042 * math.sin(u * folds * 2.0 * math.pi + seed) * (0.75 + 0.35 * (1.0 - v))
            ripple = 0.008 * math.sin(u * 17.0 + v * 5.0 + seed)
            x = x_base + pleat + ripple
            row.append(bm.verts.new((x, y, z)))
        verts.append(row)
    for iz in range(nz):
        for iy in range(ny):
            bm.faces.new((verts[iz][iy], verts[iz][iy + 1], verts[iz + 1][iy + 1], verts[iz + 1][iy]))
    bm.to_mesh(mesh)
    bm.free()
    for p in mesh.polygons:
        p.use_smooth = True
    solid = obj.modifiers.new('Solidify', 'SOLIDIFY')
    solid.thickness = 0.006
    obj.data.materials.append(mat)
    return obj


def import_gltf_placed(asset_name, location, rot_z_deg=0.0, scale=1.0):
    gltf_path = ASSETS_DIR / asset_name / f'{asset_name}.gltf'
    if not gltf_path.exists():
        print(f'Warning: missing asset {gltf_path}', flush=True)
        return None
    before = set(bpy.context.scene.objects)
    bpy.ops.import_scene.gltf(filepath=str(gltf_path))
    added = [o for o in bpy.context.scene.objects if o not in before]
    roots = [o for o in added if o.parent not in added]
    parent = bpy.data.objects.new(f'asset_{asset_name}', None)
    bpy.context.collection.objects.link(parent)
    for r in roots:
        r.parent = parent
    parent.location = location
    parent.rotation_euler = (0.0, 0.0, math.radians(rot_z_deg))
    parent.scale = (scale, scale, scale)
    return parent


def cct_to_linear_rgb(kelvin):
    """Planckian Kelvin color temperature (2200K-10000K) -> normalized linear RGB tint."""
    t = float(np.clip(kelvin, 2200.0, 10000.0)) / 100.0
    if t <= 66.0:
        r = 1.0
        g = np.clip((99.4708025861 * math.log(max(t, 1.0)) - 161.1195681661) / 255.0, 0.0, 1.0)
        b = 0.0 if t <= 19.0 else np.clip((138.5177312231 * math.log(t - 10.0) - 305.0447927307) / 255.0, 0.0, 1.0)
    else:
        r = np.clip((329.698727446 * ((t - 60.0) ** -0.1332047592)) / 255.0, 0.0, 1.0)
        g = np.clip((288.1221695283 * ((t - 60.0) ** -0.0755148492)) / 255.0, 0.0, 1.0)
        b = 1.0
    srgb = np.array([r, g, b], dtype=np.float64)
    lin = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    lin /= max(float(lin.max()), 1e-6)
    return (float(lin[0]), float(lin[1]), float(lin[2]))


def ray_box_hit(origin, direction, bounds=(-2.35, 2.45, -2.00, 2.65, 0.0, 2.95), inset=0.05):
    """Intersect ray (origin + t*dir, t>0) with interior of studio room bounding box."""
    ox, oy, oz = [float(v) for v in origin]
    dx, dy, dz = [float(v) for v in direction]
    x0, x1, y0, y1, z0, z1 = bounds
    x0 += inset; x1 -= inset; y0 += inset; y1 -= inset; z0 += inset; z1 -= inset
    best_t = 1e9
    hit_axis = 'Z'
    for d, o, lo, hi, ax in [(dx, ox, x0, x1, 'X'), (dy, oy, y0, y1, 'Y'), (dz, oz, z0, z1, 'Z')]:
        if abs(d) < 1e-6:
            continue
        t = ((hi if d > 0 else lo) - o) / d
        if 0.15 < t < best_t:
            best_t = t
            hit_axis = ax
    hit = np.array([ox + dx * best_t, oy + dy * best_t, oz + dz * best_t], dtype=np.float64)
    hit[0] = np.clip(hit[0], x0, x1)
    hit[1] = np.clip(hit[1], y0, y1)
    hit[2] = np.clip(hit[2], max(z0, 1.35), z1)
    return hit, hit_axis


def build_studio_scene(mood='daylight', n_frames=480, fps=30, lighting=None, eye_height=1.42):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps = max(1, int(round(fps)))
    scene.render.fps_base = scene.render.fps / float(fps)

    # Extract measured physical lighting from real dual-camera HDR probe (when provided)
    key_cct = float(lighting.get('keyCCT', 5600.0)) if (lighting and mood == 'daylight') else (5600.0 if mood == 'daylight' else 3200.0)
    fill_cct = float(lighting.get('fillCCT', 5600.0)) if (lighting and mood == 'daylight') else (5400.0 if mood == 'daylight' else 3000.0)
    kf_ratio = float(lighting.get('keyToFillRatio', 2.2)) if lighting else 2.2
    win_tint = cct_to_linear_rgb(key_cct)
    fill_tint = cct_to_linear_rgb(fill_cct)
    # Cool-neutral crisp plaster when real room is daylight (>=5200K) so wall & face white-balance match seamlessly!
    cool_blend = float(np.clip((fill_cct - 4200.0) / 1800.0, 0.0, 1.0)) if mood == 'daylight' else 0.0

    # World HDRI (soft natural trees/sky visible through the studio window)
    world = bpy.data.worlds.new('StudioWorld')
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputWorld')
    bg = nt.nodes.new('ShaderNodeBackground')
    env = nt.nodes.new('ShaderNodeTexEnvironment')
    hdr_name = 'arboretum/arboretum.hdr' if mood == 'daylight' else 'misty_pines/misty_pines.hdr'
    hdr_path = ASSETS_DIR / hdr_name
    if hdr_path.exists():
        env.image = bpy.data.images.load(str(hdr_path), check_existing=True)
        tc = nt.nodes.new('ShaderNodeTexCoord')
        mp = nt.nodes.new('ShaderNodeMapping')
        mp.inputs['Rotation'].default_value = (math.radians(-6.0), 0.0, math.radians(-18.0))
        nt.links.new(tc.outputs['Generated'], mp.inputs['Vector'])
        nt.links.new(mp.outputs['Vector'], env.inputs['Vector'])
        nt.links.new(env.outputs['Color'], bg.inputs['Color'])
        bg.inputs['Strength'].default_value = 2.4 if mood == 'daylight' else 0.70
    else:
        bg.inputs['Color'].default_value = (0.78, 0.84, 0.90, 1.0)
        bg.inputs['Strength'].default_value = 2.0
    nt.links.new(bg.outputs['Background'], out.inputs['Surface'])

    # Materials (wall white-balance subtly harmonized to measured real-room fill CCT so walls & face never clash!)
    plaster_col = (
        0.79 + 0.05 * cool_blend,
        0.76 + 0.07 * cool_blend,
        0.71 + 0.11 * cool_blend,
        1.0,
    )
    ceil_col = (
        0.86 + 0.04 * cool_blend,
        0.84 + 0.06 * cool_blend,
        0.80 + 0.10 * cool_blend,
        1.0,
    )
    m_plaster = make_interior_plaster('WarmPlaster', base_color=plaster_col, roughness=0.82, bump_strength=0.03)
    m_ceiling = make_interior_plaster('CeilingPlaster', base_color=ceil_col, roughness=0.86, bump_strength=0.02)
    m_walnut = make_pbr_mat(
        'WalnutWood',
        ASSETS_DIR / 'walnut_veneer/Diffuse.jpg',
        ASSETS_DIR / 'walnut_veneer/nor_gl.jpg',
        roughness=0.40,
        uv_scale=(0.55, 0.55, 0.55),
        normal_strength=0.32,
        tint=(0.68, 0.58, 0.49),
    )
    m_oak = make_pbr_mat(
        'OakFloor',
        ASSETS_DIR / 'oak_veneer_01/Diffuse.jpg',
        ASSETS_DIR / 'oak_veneer_01/nor_gl.jpg',
        roughness=0.44,
        uv_scale=(0.45, 0.45, 0.45),
        normal_strength=0.28,
        tint=(0.78, 0.70, 0.60),
    )
    m_felt = make_pbr_mat('AcousticFelt', base_color=(0.045, 0.045, 0.05, 1.0), roughness=0.95)
    m_black_metal = make_pbr_mat('MatteBlackMetal', base_color=(0.04, 0.04, 0.045, 1.0), roughness=0.36, metallic=0.85)
    m_brass = make_pbr_mat('BrushedBrass', base_color=(0.78, 0.61, 0.33, 1.0), roughness=0.28, metallic=0.92)
    m_trim = make_pbr_mat('WarmWhiteTrim', base_color=(0.88, 0.86, 0.82, 1.0), roughness=0.42)
    m_curtain = make_interior_plaster('LinenCurtain', base_color=(0.84, 0.80, 0.74, 1.0), roughness=0.92, bump_strength=0.06)
    c_bsdf = m_curtain.node_tree.nodes.get('Principled BSDF')
    if c_bsdf and 'Sheen Weight' in c_bsdf.inputs:
        c_bsdf.inputs['Sheen Weight'].default_value = 0.65
    m_cushion = make_interior_plaster('LinenCushion', base_color=(0.82, 0.78, 0.72, 1.0), roughness=0.90, bump_strength=0.08)
    m_rug = make_woven_rug_mat('WovenRug')
    m_lamp_shade = make_emissive_mat(
        'LampShade',
        (1.0, 0.88, 0.72, 1.0) if (mood == 'daylight' and cool_blend > 0.5) else (1.0, 0.78, 0.48, 1.0),
        strength=(3.5 if cool_blend > 0.5 else 7.0) if mood == 'daylight' else 11.5,
    )
    m_recessed_bulb = make_emissive_mat(
        'RecessedLight',
        (1.0, 0.94, 0.86, 1.0) if (mood == 'daylight' and cool_blend > 0.5) else (1.0, 0.88, 0.72, 1.0),
        strength=5.5 if (mood == 'daylight' and cool_blend > 0.5) else 7.5,
    )
    m_fan_dome = make_emissive_mat(
        'FanGlassDome',
        (1.0, 0.95, 0.88, 1.0) if (mood == 'daylight' and cool_blend > 0.5) else (1.0, 0.90, 0.75, 1.0),
        strength=3.0 if (mood == 'daylight' and cool_blend > 0.5) else 3.6,
    )
    m_shelf_led = make_emissive_mat(
        'ShelfLED',
        (1.0, 0.88, 0.70, 1.0) if (mood == 'daylight' and cool_blend > 0.5) else (1.0, 0.80, 0.52, 1.0),
        strength=(2.0 if cool_blend > 0.5 else 3.2) if mood == 'daylight' else 5.8,
    )

    art1_path, art2_path = generate_artwork_textures(STUDIO_DIR / 'Art')
    m_art1 = make_image_mat('ArtMistyForest', art1_path, roughness=0.38)
    m_art2 = make_image_mat('ArtGeometric', art2_path, roughness=0.42)

    W_L, W_R = -2.35, 2.45
    W_F, W_B = -2.00, 2.65
    H = 2.95
    cx = 0.5 * (W_L + W_R)
    cy = 0.5 * (W_F + W_B)

    # Floor, Ceiling, Walls
    add_box('Floor', (cx, cy, -0.05), (W_R - W_L + 0.4, W_B - W_F + 0.4, 0.10), m_oak)
    add_box('Ceiling', (cx, cy, H + 0.05), (W_R - W_L + 0.4, W_B - W_F + 0.4, 0.10), m_ceiling)
    add_box('WallBack', (cx, W_B + 0.08, H / 2), (W_R - W_L + 0.4, 0.16, H + 0.2), m_plaster)
    add_box('WallLeft', (W_L - 0.08, cy, H / 2), (0.16, W_B - W_F + 0.4, H + 0.2), m_plaster)
    add_box('WallFront', (cx, W_F - 0.08, H / 2), (W_R - W_L + 0.4, 0.16, H + 0.2), m_plaster)

    # Right Wall (+X) WITH LARGE ARCHITECTURAL STUDIO WINDOW
    win_y0, win_y1 = -0.45, 1.85
    win_z0, win_z1 = 0.58, 2.58
    add_box('WallRightBottom', (W_R + 0.12, cy, win_z0 / 2), (0.24, W_B - W_F + 0.4, win_z0), m_plaster)
    add_box('WallRightTop', (W_R + 0.12, cy, 0.5 * (win_z1 + H)), (0.24, W_B - W_F + 0.4, H - win_z1), m_plaster)
    add_box('WallRightBackPier', (W_R + 0.12, 0.5 * (win_y1 + W_B), 0.5 * (win_z0 + win_z1)),
            (0.24, W_B - win_y1 + 0.2, win_z1 - win_z0), m_plaster)
    add_box('WallRightFrontPier', (W_R + 0.12, 0.5 * (W_F + win_y0), 0.5 * (win_z0 + win_z1)),
            (0.24, win_y0 - W_F + 0.2, win_z1 - win_z0), m_plaster)

    # Window Casing, Oak Sill, Anti-Aliased Substantive Mullions, Wood Blinds & Real Pleated Curtains
    wy_c = 0.5 * (win_y0 + win_y1)
    wz_c = 0.5 * (win_z0 + win_z1)
    wy_len = win_y1 - win_y0
    wz_len = win_z1 - win_z0
    add_box('WinSill', (W_R + 0.06, wy_c, win_z0 + 0.02), (0.30, wy_len + 0.16, 0.048), m_oak, bevel=0.004)
    add_box('WinTopTrim', (W_R - 0.01, wy_c, win_z1 + 0.04), (0.045, wy_len + 0.18, 0.085), m_trim, bevel=0.003)
    add_box('WinLeftTrim', (W_R - 0.01, win_y0 - 0.04, wz_c), (0.045, 0.085, wz_len + 0.12), m_trim, bevel=0.003)
    add_box('WinRightTrim', (W_R - 0.01, win_y1 + 0.04, wz_c), (0.045, 0.085, wz_len + 0.12), m_trim, bevel=0.003)
    # Substantive 5.2cm architectural bronze/black mullions (eliminates thin-line moiré aliasing!)
    for my in np.linspace(win_y0 + 0.03, win_y1 - 0.03, 4):
        add_box(f'MullionV_{my:.2f}', (W_R + 0.11, float(my), wz_c), (0.055, 0.052, wz_len), m_black_metal, bevel=0.003)
    for mz in np.linspace(win_z0 + 0.03, win_z1 - 0.03, 4):
        add_box(f'MullionH_{mz:.2f}', (W_R + 0.11, wy_c, float(mz)), (0.055, wy_len, 0.052), m_black_metal, bevel=0.003)
    # Warm slatted wood blinds in top quarter
    for k in range(14):
        bz = win_z1 - 0.04 - k * 0.040
        slat = add_box(f'Blind_{k}', (W_R + 0.05, wy_c, bz), (0.048, wy_len - 0.04, 0.008), m_trim)
        slat.rotation_euler = (0.0, math.radians(-20.0), 0.0)
    # Black curtain rod + realistic sinusoidal pleated linen cloth drapery panels (clear of oak windowsill!)
    bpy.ops.mesh.primitive_cylinder_add(radius=0.015, depth=wy_len + 0.65, location=(W_R - 0.16, wy_c, win_z1 + 0.12),
                                        rotation=(math.radians(90), 0, 0))
    bpy.context.active_object.data.materials.append(m_black_metal)
    add_pleated_curtain('CurtainPanelL', W_R - 0.17, win_y0 - 0.02, 0.44, 0.02, win_z1 + 0.10, m_curtain, folds=4.0, seed=0.3)
    add_pleated_curtain('CurtainPanelR', W_R - 0.17, win_y1 + 0.02, 0.44, 0.02, win_z1 + 0.10, m_curtain, folds=4.0, seed=1.9)

    # Upholstered walnut bench + textured geometric woven wool area rug below the window
    add_box('WindowBenchTop', (W_R - 0.24, wy_c, 0.42), (0.44, 1.55, 0.042), m_walnut, bevel=0.006)
    add_box('WindowBenchCushion', (W_R - 0.24, wy_c, 0.48), (0.40, 1.48, 0.082), m_cushion, bevel=0.025)
    for by in [wy_c - 0.64, wy_c + 0.64]:
        add_box(f'BenchLeg_{by:.2f}', (W_R - 0.24, by, 0.20), (0.36, 0.042, 0.40), m_black_metal, bevel=0.004)
    add_box('AreaRug', (0.35, 0.75, 0.007), (2.95, 2.35, 0.014), m_rug, bevel=0.005)

    # Cleanly overlapping Stepped Crown Molding & Baseboards (zero corner gap seams!)
    add_box('CrownBack', (cx, W_B - 0.03, H - 0.05), (W_R - W_L + 0.16, 0.06, 0.10), m_trim)
    add_box('CrownLeft', (W_L + 0.03, cy, H - 0.05), (0.06, W_B - W_F + 0.16, 0.10), m_trim)
    add_box('CrownRight', (W_R - 0.03, cy, H - 0.05), (0.06, W_B - W_F + 0.16, 0.10), m_trim)
    add_box('CrownBack2', (cx, W_B - 0.045, H - 0.024), (W_R - W_L + 0.18, 0.09, 0.048), m_trim)
    add_box('CrownLeft2', (W_L + 0.045, cy, H - 0.024), (0.09, W_B - W_F + 0.18, 0.048), m_trim)
    add_box('CrownRight2', (W_R - 0.045, cy, H - 0.024), (0.09, W_B - W_F + 0.18, 0.048), m_trim)
    add_box('CrownCornerLB', (W_L + 0.055, W_B - 0.055, H - 0.05), (0.16, 0.16, 0.105), m_trim)
    add_box('CrownCornerRB', (W_R - 0.055, W_B - 0.055, H - 0.05), (0.16, 0.16, 0.105), m_trim)
    add_box('CrownFront', (cx, W_F + 0.03, H - 0.05), (W_R - W_L + 0.16, 0.06, 0.10), m_trim)
    add_box('CrownFront2', (cx, W_F + 0.045, H - 0.024), (W_R - W_L + 0.18, 0.09, 0.048), m_trim)
    add_box('CrownCornerLF', (W_L + 0.055, W_F + 0.055, H - 0.05), (0.16, 0.16, 0.105), m_trim)
    add_box('CrownCornerRF', (W_R - 0.055, W_F + 0.055, H - 0.05), (0.16, 0.16, 0.105), m_trim)
    add_box('BaseBack', (cx, W_B - 0.015, 0.065), (W_R - W_L + 0.10, 0.03, 0.13), m_trim)
    add_box('BaseFront', (cx, W_F + 0.015, 0.065), (W_R - W_L + 0.10, 0.03, 0.13), m_trim)
    add_box('BaseLeft', (W_L + 0.015, cy, 0.065), (0.03, W_B - W_F + 0.10, 0.13), m_trim)
    add_box('BaseRight', (W_R - 0.015, cy, 0.065), (0.03, W_B - W_F + 0.10, 0.13), m_trim)

    # FRONT WALL (-Y) ARCHITECTURAL DRESSING (for full 360-degree camera spins)
    fw_x0, fw_x1 = -1.35, 0.45
    add_box('FrontFeltPanel', (0.5 * (fw_x0 + fw_x1), W_F + 0.012, H / 2),
            (fw_x1 - fw_x0, 0.024, H - 0.10), m_felt)
    for idx, sx in enumerate(np.linspace(fw_x0 + 0.025, fw_x1 - 0.025, 32)):
        add_box(f'FrontSlat_{idx}', (float(sx), W_F + 0.035, H / 2), (0.028, 0.026, H - 0.12), m_walnut, bevel=0.002)
    # Floating walnut media console + warm accent shelf + LED strip
    add_box('FrontConsole', (-0.45, W_F + 0.24, 0.62), (1.72, 0.42, 0.28), m_walnut, bevel=0.006)
    for fx in [-1.05, -0.45, 0.15]:
        add_box(f'FrontConsPull_{fx:.2f}', (fx, W_F + 0.458, 0.66), (0.14, 0.016, 0.014), m_brass)
    add_box('FrontShelfTop', (-0.45, W_F + 0.15, 1.56), (1.42, 0.24, 0.036), m_walnut, bevel=0.004)
    add_box('FrontShelfLED', (-0.45, W_F + 0.09, 1.538), (1.32, 0.012, 0.006), m_shelf_led)
    # Framed minimalist gallery art + brass wall sconce on right bay of front wall
    fa_x, fa_y, fa_z = 1.28, W_F + 0.042, 1.66
    add_box('FrontArtFrame', (fa_x, fa_y - 0.012, fa_z), (0.86, 0.032, 1.04), m_walnut, bevel=0.004)
    bpy.ops.mesh.primitive_plane_add(size=1.0, location=(fa_x, fa_y + 0.008, fa_z), rotation=(math.radians(90), 0, math.radians(180)))
    f_canvas = bpy.context.active_object
    f_canvas.scale = (0.78, 0.96, 1.0)
    f_canvas.data.materials.append(m_art2)
    # Sculptural warm table lamp on console + subtle floor lamp in front-left corner
    fl_x, fl_y, fl_z = -1.78, W_F + 0.48, 0.0
    bpy.ops.mesh.primitive_cylinder_add(radius=0.14, depth=0.025, location=(fl_x, fl_y, 0.0125))
    bpy.context.active_object.data.materials.append(m_black_metal)
    bpy.ops.mesh.primitive_cylinder_add(radius=0.014, depth=1.52, location=(fl_x, fl_y, 0.77))
    bpy.context.active_object.data.materials.append(m_brass)
    bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=16, radius=0.145, location=(fl_x, fl_y, 1.62))
    fl_orb = bpy.context.active_object
    for p in fl_orb.data.polygons:
        p.use_smooth = True
    fl_orb.data.materials.append(m_lamp_shade)
    bpy.ops.object.light_add(type='POINT', location=(fl_x, fl_y + 0.14, 1.62))
    fl_light = bpy.context.active_object
    fl_light.data.energy = (14.0 if cool_blend > 0.5 else 26.0) if mood == 'daylight' else 44.0
    fl_light.data.color = (1.0, 0.84, 0.66) if (mood == 'daylight' and cool_blend > 0.5) else (1.0, 0.76, 0.48)
    fl_light.data.shadow_soft_size = 0.20
    # Decorative books + ceramic accent on FrontShelfTop
    add_box('FrontDecorBook1', (-0.82, W_F + 0.16, 1.69), (0.04, 0.18, 0.22), m_black_metal, bevel=0.002)
    add_box('FrontDecorBook2', (-0.77, W_F + 0.16, 1.71), (0.036, 0.19, 0.26), m_trim, bevel=0.002)
    add_box('FrontDecorBook3', (-0.72, W_F + 0.16, 1.68), (0.042, 0.17, 0.20), m_brass, bevel=0.002)

    # Recessed Ceiling Downlights
    for rx, ry in [(-0.85, 1.65), (1.15, 2.05), (1.85, 1.15), (-0.85, 0.55), (0.95, 0.35)]:
        bpy.ops.mesh.primitive_cylinder_add(radius=0.068, depth=0.012, location=(rx, ry, H - 0.004))
        bpy.context.active_object.data.materials.append(m_trim)
        bpy.ops.mesh.primitive_cylinder_add(radius=0.046, depth=0.010, location=(rx, ry, H - 0.008))
        bpy.context.active_object.data.materials.append(m_recessed_bulb)

    # Sleek modern walnut + matte-black ceiling fan with gentle realistic slow rotation & frosted glass dome!
    fan_x, fan_y, fan_z = 0.55, 1.55, H - 0.30
    bpy.ops.mesh.primitive_cylinder_add(radius=0.016, depth=0.30, location=(fan_x, fan_y, H - 0.15))
    bpy.context.active_object.data.materials.append(m_black_metal)
    bpy.ops.mesh.primitive_cylinder_add(radius=0.055, depth=0.035, location=(fan_x, fan_y, H - 0.018))
    bpy.context.active_object.data.materials.append(m_black_metal)
    bpy.ops.mesh.primitive_cylinder_add(radius=0.10, depth=0.075, location=(fan_x, fan_y, fan_z))
    bpy.context.active_object.data.materials.append(m_black_metal)
    # Soft curved frosted-glass light dome
    bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=12, radius=0.082, location=(fan_x, fan_y, fan_z - 0.032))
    dome = bpy.context.active_object
    dome.scale = (1.0, 1.0, 0.45)
    bpy.ops.object.transform_apply(scale=True)
    for p in dome.data.polygons:
        p.use_smooth = True
    dome.data.materials.append(m_fan_dome)

    fan_hub = bpy.data.objects.new('FanRotor', None)
    bpy.context.collection.objects.link(fan_hub)
    fan_hub.location = (fan_x, fan_y, fan_z + 0.005)
    for k in range(3):
        ang = math.radians(38.0 + k * 120.0)
        bx = math.cos(ang) * 0.38
        by = math.sin(ang) * 0.38
        blade = add_box(f'FanBlade_{k}', (bx, by, 0.0), (0.60, 0.115, 0.010), m_walnut, rot_z=ang, bevel=0.004)
        blade.rotation_euler = (math.radians(7.0), 0.0, ang)
        blade.parent = fan_hub
    # Slow, subtle natural fan rotation (~14 deg/sec, linear interpolation)
    fan_hub.rotation_euler = (0.0, 0.0, 0.0)
    fan_hub.keyframe_insert(data_path='rotation_euler', frame=0)
    total_rad = math.radians(14.0 * n_frames / max(fps, 1))
    fan_hub.rotation_euler = (0.0, 0.0, total_rad)
    fan_hub.keyframe_insert(data_path='rotation_euler', frame=max(1, n_frames - 1))
    if fan_hub.animation_data and fan_hub.animation_data.action:
        for fc in getattr(fan_hub.animation_data.action, 'fcurves', []):
            for kp in fc.keyframe_points:
                kp.interpolation = 'LINEAR'

    # BACK WALL FEATURE 1: Vertical Walnut Wood-Slat Acoustic Wall + Framed Art + Credenza
    slat_x0, slat_x1 = -1.55, 0.72
    add_box('AcousticFeltPanel', (0.5 * (slat_x0 + slat_x1), W_B - 0.012, H / 2),
            (slat_x1 - slat_x0, 0.024, H - 0.10), m_felt)
    for idx, sx in enumerate(np.linspace(slat_x0 + 0.025, slat_x1 - 0.025, 42)):
        add_box(f'Slat_{idx}', (float(sx), W_B - 0.035, H / 2), (0.028, 0.026, H - 0.12), m_walnut, bevel=0.002)

    art_x, art_y, art_z = -0.35, W_B - 0.062, 1.66
    art_w, art_h = 0.82, 1.02
    add_box('ArtFrameBack', (art_x, art_y + 0.01, art_z), (art_w + 0.06, 0.032, art_h + 0.06), m_black_metal, bevel=0.003)
    bpy.ops.mesh.primitive_plane_add(size=1.0, location=(art_x, art_y - 0.008, art_z), rotation=(math.radians(90), 0, 0))
    canvas = bpy.context.active_object
    canvas.scale = (art_w, art_h, 1.0)
    canvas.data.materials.append(m_art1)

    add_box('CredenzaBody', (-0.40, W_B - 0.26, 0.48), (1.85, 0.44, 0.52), m_walnut, bevel=0.006)
    for d_idx, dx in enumerate([-1.08, -0.63, -0.17, 0.28]):
        add_box(f'CredDoor_{d_idx}', (dx, W_B - 0.485, 0.48), (0.43, 0.018, 0.46), m_walnut, bevel=0.004)
        add_box(f'CredPull_{d_idx}', (dx + (0.16 if d_idx % 2 == 0 else -0.16), W_B - 0.502, 0.55), (0.012, 0.018, 0.11), m_brass)
    for lx in [-1.22, -0.40, 0.42]:
        for ly in [W_B - 0.10, W_B - 0.42]:
            add_box(f'CredLeg_{lx:.1f}_{ly:.1f}', (lx, ly, 0.11), (0.032, 0.032, 0.22), m_black_metal)

    # BACK WALL FEATURE 2: Built-In Walnut Bookshelf with Books, Warm Lamp & LED Accent
    sh_x0, sh_x1 = 0.86, 2.28
    sh_cx = 0.5 * (sh_x0 + sh_x1)
    sh_w = sh_x1 - sh_x0
    sh_d = 0.36
    sh_y = W_B - sh_d / 2
    add_box('ShelfBackPanel', (sh_cx, W_B - 0.015, 1.36), (sh_w + 0.02, 0.02, 2.72), m_walnut)
    for ux in [sh_x0, sh_cx, sh_x1]:
        add_box(f'ShelfUpright_{ux:.2f}', (ux, sh_y, 1.36), (0.034, sh_d, 2.72), m_walnut, bevel=0.004)
    for sz in [0.10, 0.52, 0.94, 1.36, 1.78, 2.20, 2.66]:
        add_box(f'ShelfBoard_{sz:.2f}', (sh_cx, sh_y, sz), (sh_w + 0.034, sh_d, 0.030), m_walnut, bevel=0.004)
        if sz in (1.36, 1.78, 2.20):
            add_box(f'ShelfLED_{sz:.2f}', (sh_cx, W_B - 0.08, sz - 0.018), (sh_w - 0.08, 0.012, 0.006), m_shelf_led)

    book_palette = [
        (0.14, 0.24, 0.22), (0.62, 0.30, 0.20), (0.84, 0.79, 0.70), (0.16, 0.21, 0.31),
        (0.74, 0.58, 0.30), (0.24, 0.22, 0.21), (0.45, 0.52, 0.40), (0.55, 0.24, 0.24),
    ]
    book_mats = [make_pbr_mat(f'BookMat_{k}', base_color=(*c, 1.0), roughness=0.72) for k, c in enumerate(book_palette)]
    rng = random.Random(108)
    for bay_x0, bay_x1, sz in [
        (sh_x0 + 0.05, sh_cx - 0.05, 0.94), (sh_cx + 0.05, sh_x1 - 0.05, 0.94),
        (sh_x0 + 0.05, sh_cx - 0.05, 1.36), (sh_x0 + 0.05, sh_cx - 0.05, 1.78),
        (sh_cx + 0.05, sh_x1 - 0.05, 1.78), (sh_x0 + 0.05, sh_cx - 0.05, 2.20),
    ]:
        cursor = bay_x0 + rng.uniform(0.01, 0.06)
        limit = bay_x1 - rng.uniform(0.08, 0.24)
        while cursor < limit:
            bw = rng.uniform(0.022, 0.044)
            bh = rng.uniform(0.21, 0.31)
            bd = rng.uniform(0.17, 0.23)
            add_box(f'Book_{cursor:.2f}_{sz:.2f}', (cursor + bw / 2, sh_y + 0.02, sz + 0.016 + bh / 2),
                    (bw - 0.002, bd, bh), rng.choice(book_mats))
            cursor += bw + rng.uniform(0.001, 0.004)

    lamp_x, lamp_y, lamp_z = sh_cx + 0.36, sh_y - 0.01, 1.376
    bpy.ops.mesh.primitive_cylinder_add(radius=0.062, depth=0.14, location=(lamp_x, lamp_y, lamp_z + 0.07))
    bpy.context.active_object.data.materials.append(m_brass)
    bpy.ops.mesh.primitive_cylinder_add(radius=0.105, depth=0.17, location=(lamp_x, lamp_y, lamp_z + 0.22))
    bpy.context.active_object.data.materials.append(m_lamp_shade)
    bpy.ops.object.light_add(type='POINT', location=(lamp_x, lamp_y - 0.08, lamp_z + 0.20))
    lamp_light = bpy.context.active_object
    lamp_light.data.energy = (15.0 if cool_blend > 0.5 else 28.0) if mood == 'daylight' else 48.0
    lamp_light.data.color = (1.0, 0.84, 0.66) if (mood == 'daylight' and cool_blend > 0.5) else (1.0, 0.74, 0.44)
    lamp_light.data.shadow_soft_size = 0.14

    # LEFT WALL FEATURES
    add_box('LeftShelf', (W_L + 0.14, 0.65, 1.58), (0.26, 1.02, 0.036), m_walnut, bevel=0.004)
    art2_x, art2_y, art2_z = W_L + 0.032, 1.84, 1.74
    add_box('ArtFrame2', (art2_x - 0.012, art2_y, art2_z), (0.032, 0.74, 0.90), m_walnut, bevel=0.004)
    bpy.ops.mesh.primitive_plane_add(size=1.0, location=(art2_x + 0.008, art2_y, art2_z),
                                     rotation=(math.radians(90), 0, math.radians(-90)))
    canvas2 = bpy.context.active_object
    canvas2.scale = (0.68, 0.84, 1.0)
    canvas2.data.materials.append(m_art2)
    sc_x, sc_y, sc_z = W_L + 0.08, 0.92, 2.04
    bpy.ops.mesh.primitive_cylinder_add(radius=0.055, depth=0.22, location=(sc_x, sc_y, sc_z))
    bpy.context.active_object.data.materials.append(m_lamp_shade)
    bpy.ops.mesh.primitive_cylinder_add(radius=0.025, depth=0.06, location=(W_L + 0.03, sc_y, sc_z),
                                        rotation=(0, math.radians(90), 0))
    bpy.context.active_object.data.materials.append(m_brass)
    bpy.ops.object.light_add(type='POINT', location=(sc_x + 0.10, sc_y, sc_z))
    sc_l = bpy.context.active_object
    sc_l.data.energy = (10.0 if cool_blend > 0.5 else 18.0) if mood == 'daylight' else 32.0
    sc_l.data.color = (1.0, 0.86, 0.70) if (mood == 'daylight' and cool_blend > 0.5) else (1.0, 0.78, 0.50)
    sc_l.data.shadow_soft_size = 0.18

    # IMPORT CC0 POLYHAVEN 3D MODELS
    import_gltf_placed('potted_plant_01', (1.92, 1.85, 0.0), rot_z_deg=25, scale=1.22)
    import_gltf_placed('potted_plant_02', (1.28, W_B - 0.24, 2.215), rot_z_deg=-40, scale=0.68)
    import_gltf_placed('potted_plant_02', (-1.85, 2.05, 0.0), rot_z_deg=110, scale=1.15)
    import_gltf_placed('potted_plant_04', (W_L + 0.14, 0.45, 1.598), rot_z_deg=15, scale=1.15)
    import_gltf_placed('mid_century_lounge_chair', (-1.42, 1.48, 0.0), rot_z_deg=-132, scale=0.95)
    import_gltf_placed('ceramic_vase_02', (-0.98, W_B - 0.24, 0.74), rot_z_deg=20, scale=1.15)
    import_gltf_placed('ceramic_vase_04', (sh_cx + 0.42, sh_y, 2.216), rot_z_deg=-15, scale=1.0)
    import_gltf_placed('vintage_video_camera', (sh_x0 + 0.36, sh_y - 0.02, 1.796), rot_z_deg=-155, scale=1.45)
    import_gltf_placed('filmstrip_projector_8mm', (0.12, W_B - 0.26, 0.74), rot_z_deg=-145, scale=0.82)
    import_gltf_placed('potted_plant_01', (1.90, W_F + 0.50, 0.0), rot_z_deg=-140, scale=1.18)
    import_gltf_placed('ceramic_vase_02', (-0.12, W_F + 0.24, 0.76), rot_z_deg=-30, scale=1.08)
    import_gltf_placed('ceramic_vase_04', (-0.98, W_F + 0.24, 0.76), rot_z_deg=35, scale=0.95)

    # STUDIO LIGHTING RIG (driven by real dual-camera HDR Lighting.json when available!)
    # Note: Blender AREA lights emit along local -Z; Ry(+90 deg) @ [0,0,-1] = [-1,0,0] (inward from +X window into room).
    bpy.ops.object.light_add(type='AREA', location=(W_R + 0.25, wy_c, wz_c + 0.05), rotation=(0, math.radians(90), 0))
    win_l = bpy.context.active_object
    win_l.data.shape = 'RECTANGLE'
    win_l.data.size = wz_len * 0.92
    win_l.data.size_y = wy_len * 0.92
    # Scale window energy cleanly with measured real-room key-to-fill contrast ratio
    win_scale = float(np.clip(kf_ratio / 1.9, 0.85, 1.85)) if lighting else 1.0
    win_l.data.energy = (160.0 * win_scale) if mood == 'daylight' else 30.0
    win_l.data.color = win_tint if (lighting and mood == 'daylight') else ((0.94, 0.96, 1.0) if mood == 'daylight' else (0.68, 0.78, 1.0))
    if hasattr(win_l.data, 'spread'):
        win_l.data.spread = math.radians(102.0)

    bpy.ops.object.light_add(type='AREA', location=(0.0, 1.0, H - 0.12), rotation=(0, 0, 0))
    top_l = bpy.context.active_object
    top_l.data.shape = 'RECTANGLE'
    top_l.data.size = 2.6
    top_l.data.size_y = 2.2
    top_l.data.energy = (36.0 / max(win_scale ** 0.5, 0.8)) if mood == 'daylight' else 32.0
    top_l.data.color = fill_tint if (lighting and mood == 'daylight') else ((1.0, 0.94, 0.88) if mood == 'daylight' else (1.0, 0.80, 0.56))

    bpy.ops.object.light_add(type='AREA', location=(-0.6, -0.8, 1.5),
                             rotation=(math.radians(82), 0, math.radians(-20)))
    fill_l = bpy.context.active_object
    fill_l.data.shape = 'RECTANGLE'
    fill_l.data.size = 2.0
    fill_l.data.size_y = 1.6
    fill_l.data.energy = (24.0 / max(win_scale ** 0.6, 0.8)) if mood == 'daylight' else 26.0
    fill_l.data.color = fill_tint if (lighting and mood == 'daylight') else ((1.0, 0.96, 0.92) if mood == 'daylight' else (1.0, 0.78, 0.54))

    # Place physical 3D architectural linear/accent fixtures at EVERY secondary real-room emitter
    # detected by the rear+front HDR light probe (e.g. the user's actual overhead LED tube light!)
    if lighting and mood == 'daylight':
        for idx_em, em in enumerate(lighting.get('emitters', [])[1:3]):
            d_al = np.asarray(em.get('directionAligned', [0.0, 0.0, 1.0]), dtype=np.float64)
            if np.linalg.norm(d_al) < 1e-4:
                continue
            d_al /= np.linalg.norm(d_al)
            em_cct = float(em.get('cct', fill_cct))
            em_col = cct_to_linear_rgb(em_cct)
            em_pow = float(np.clip(em.get('relativePower', 0.45), 0.15, 1.0))
            hit, ax = ray_box_hit((0.0, 0.0, eye_height), d_al, bounds=(W_L, W_R, W_F, W_B, 0.0, H), inset=0.06)
            # Sleek architectural recessed linear LED fixture housing + diffuser at the exact measured 3D location
            m_em = make_emissive_mat(f'MatchedEmitterMat_{idx_em}', (*em_col, 1.0), strength=6.5 * em_pow + 2.5)
            bar_len = 1.15
            if ax == 'Z':
                # Ceiling recessed architectural linear LED cove bar oriented perpendicular to speaker ray
                yaw_bar = math.atan2(d_al[1], d_al[0]) + math.pi * 0.5
                add_box(f'MatchedLinearHousing_{idx_em}', (hit[0], hit[1], H - 0.014), (bar_len + 0.04, 0.075, 0.026), m_black_metal, rot_z=yaw_bar, bevel=0.003)
                add_box(f'MatchedLinearDiffuser_{idx_em}', (hit[0], hit[1], H - 0.028), (bar_len, 0.052, 0.010), m_em, rot_z=yaw_bar)
                light_loc = (hit[0], hit[1], H - 0.06)
            else:
                # Wall-mounted architectural linear wall-washer bar: offset diffuser inward along wall normal so it is visible!
                yaw_bar = 0.0 if ax == 'Y' else math.pi * 0.5
                inward = np.array([
                    (-1.0 if d_al[0] > 0 else 1.0) if ax == 'X' else 0.0,
                    (-1.0 if d_al[1] > 0 else 1.0) if ax == 'Y' else 0.0,
                    0.0,
                ], dtype=np.float64)
                diff_pos = hit + inward * 0.022
                add_box(f'MatchedWallHousing_{idx_em}', (hit[0], hit[1], hit[2]), (bar_len + 0.04, 0.045, 0.045), m_black_metal, rot_z=yaw_bar, bevel=0.003)
                add_box(f'MatchedWallDiffuser_{idx_em}', (diff_pos[0], diff_pos[1], diff_pos[2]), (bar_len, 0.018, 0.028), m_em, rot_z=yaw_bar)
                light_loc = tuple(hit + inward * 0.08)

            # Aim matching Cycles AREA light directly from the real emitter position toward the speaker
            bpy.ops.object.light_add(type='AREA', location=light_loc)
            em_l = bpy.context.active_object
            em_l.name = f'MatchedEmitterLight_{idx_em}'
            em_l.data.shape = 'RECTANGLE'
            em_l.data.size = bar_len
            em_l.data.size_y = 0.12
            em_l.data.energy = 115.0 * em_pow
            em_l.data.color = em_col
            if hasattr(em_l.data, 'spread'):
                em_l.data.spread = math.radians(115.0)
            to_speaker = np.array([0.0 - light_loc[0], 0.0 - light_loc[1], eye_height - light_loc[2]], dtype=np.float64)
            from mathutils import Vector
            v_aim = Vector((float(to_speaker[0]), float(to_speaker[1]), float(to_speaker[2]))).normalized()
            em_l.rotation_mode = 'QUATERNION'
            em_l.rotation_quaternion = v_aim.to_track_quat('-Z', 'Y')
    return scene


def configure_render(scene, w, h, engine, samples):
    scene.render.engine = engine
    scene.render.resolution_x = w
    scene.render.resolution_y = h
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'RGB'
    scene.render.image_settings.compression = 15

    scene.view_settings.view_transform = 'AgX'
    try:
        scene.view_settings.look = 'AgX - Medium Contrast'
    except Exception:
        scene.view_settings.look = 'None'
    scene.view_settings.exposure = 0.25

    if engine == 'CYCLES':
        prefs = bpy.context.preferences.addons['cycles'].preferences
        gpu_ready = False
        for backend in ('METAL', 'CUDA', 'OPTIX', 'HIP'):
            try:
                prefs.compute_device_type = backend
                prefs.get_devices()
                devs = [d for d in prefs.devices if d.type == backend]
                if devs:
                    for d in prefs.devices:
                        d.use = (d.type == backend)
                    gpu_ready = True
                    break
            except Exception:
                continue
        scene.cycles.device = 'GPU' if gpu_ready else 'CPU'
        scene.cycles.samples = samples
        scene.cycles.seed = 0
        scene.cycles.use_animated_seed = False
        scene.cycles.use_adaptive_sampling = True
        scene.cycles.adaptive_threshold = 0.032
        scene.cycles.use_denoising = True
        scene.cycles.denoiser = 'OPENIMAGEDENOISE'
        scene.cycles.denoising_input_passes = 'RGB_ALBEDO_NORMAL'
        if hasattr(scene.cycles, 'denoising_use_gpu'):
            scene.cycles.denoising_use_gpu = gpu_ready
        if hasattr(scene.cycles, 'denoising_prefilter'):
            scene.cycles.denoising_prefilter = 'FAST'
        scene.cycles.max_bounces = 4
        scene.cycles.diffuse_bounces = 2
        scene.cycles.glossy_bounces = 1
        scene.cycles.transmission_bounces = 1
        scene.cycles.transparent_max_bounces = 4
        scene.render.use_persistent_data = True
    else:
        scene.eevee.taa_render_samples = max(16, samples)
        if hasattr(scene.eevee, 'use_raytracing'):
            scene.eevee.use_raytracing = True
        if hasattr(scene.eevee, 'use_shadows'):
            scene.eevee.use_shadows = True


def keyframe_camera_path(scene, cam_obj, frames, w_px, h_px, heading_deg, eye_height, fstop, focus, focus_track=None):
    room_scale = compute_room_scale(frames, heading_deg, eye_height)
    if room_scale > 1.01:
        print(f'Large walk detected: scaling camera trajectory by 1/{room_scale:.2f} to stay inside studio walls.', flush=True)
    cam_obj.rotation_mode = 'QUATERNION'
    scene.frame_start = 0
    scene.frame_end = len(frames) - 1
    cam = cam_obj.data
    # Exact 35mm full-frame portrait/landscape fit: sensor_width=36mm mapped to max(w_px, h_px)
    cam.sensor_fit = 'AUTO'
    cam.sensor_width = 36.0
    cam.clip_start = 0.05
    cam.clip_end = 50.0
    cam.dof.use_dof = True
    cam.dof.aperture_fstop = fstop

    prev_q = None
    for i, fd in enumerate(frames):
        R_bl, T_bl = pose_matrix_numpy(fd['R'], fd['T'], heading_deg, eye_height, room_scale=room_scale)
        M = Matrix((
            (R_bl[0, 0], R_bl[0, 1], R_bl[0, 2], T_bl[0]),
            (R_bl[1, 0], R_bl[1, 1], R_bl[1, 2], T_bl[1]),
            (R_bl[2, 0], R_bl[2, 1], R_bl[2, 2], T_bl[2]),
            (0.0, 0.0, 0.0, 1.0),
        ))
        loc, quat, _ = M.decompose()
        if prev_q is not None and prev_q.dot(quat) < 0.0:
            quat = -quat
        prev_q = quat.copy()
        cam_obj.location = loc
        cam_obj.rotation_quaternion = quat
        cam_obj.keyframe_insert(data_path='location', frame=i)
        cam_obj.keyframe_insert(data_path='rotation_quaternion', frame=i)

        lens_mm, sx, sy = intrinsics_to_blender(fd['K'], w_px, h_px, sensor_width_mm=36.0)
        cam.lens = lens_mm
        cam.shift_x = sx
        cam.shift_y = sy
        f_dist = float(np.clip(focus_track[i], 0.25, 3.0)) if (focus_track is not None and i < len(focus_track)) else focus
        cam.dof.focus_distance = f_dist
        cam.keyframe_insert(data_path='lens', frame=i)
        cam.keyframe_insert(data_path='shift_x', frame=i)
        cam.keyframe_insert(data_path='shift_y', frame=i)
        cam.dof.keyframe_insert(data_path='focus_distance', frame=i)
    scene.frame_set(0)


def apply_render_mode(scene, mode):
    """Optional architectural Clay or 6-DoF Metric Wireframe override for VFX breakdowns."""
    if mode == 'beauty':
        return

    def _set_flat_world(color, strength):
        if scene.world and scene.world.use_nodes:
            nt = scene.world.node_tree
            nt.nodes.clear()
            out = nt.nodes.new('ShaderNodeOutputWorld')
            bg = nt.nodes.new('ShaderNodeBackground')
            bg.inputs['Color'].default_value = (*color, 1.0)
            bg.inputs['Strength'].default_value = strength
            nt.links.new(bg.outputs['Background'], out.inputs['Surface'])

    if mode == 'clay':
        mat = bpy.data.materials.new('VFXStudioClay')
        mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()
        out = nt.nodes.new('ShaderNodeOutputMaterial')
        bsdf = nt.nodes.new('ShaderNodeBsdfPrincipled')
        bsdf.inputs['Base Color'].default_value = (0.72, 0.73, 0.75, 1.0)
        bsdf.inputs['Roughness'].default_value = 0.88
        nt.links.new(bsdf.outputs['BSDF'], out.inputs['Surface'])
        scene.view_layers[0].material_override = mat
        # Pure neutral clay studio lighting (no outdoor color HDRI or warm tinted lamps)
        _set_flat_world((0.82, 0.84, 0.86), 1.35)
        for obj in list(bpy.data.objects):
            if obj.type == 'LIGHT':
                obj.data.color = (1.0, 1.0, 1.0)
    elif mode == 'wireframe':
        mat = bpy.data.materials.new('VFXWireframeMesh')
        mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()
        out = nt.nodes.new('ShaderNodeOutputMaterial')
        bsdf = nt.nodes.new('ShaderNodeBsdfPrincipled')
        bsdf.inputs['Base Color'].default_value = (0.014, 0.022, 0.036, 1.0)
        bsdf.inputs['Roughness'].default_value = 0.92
        wf = nt.nodes.new('ShaderNodeWireframe')
        wf.use_pixel_size = True
        wf.inputs['Size'].default_value = 1.10
        em = nt.nodes.new('ShaderNodeEmission')
        em.inputs['Color'].default_value = (0.24, 0.84, 1.0, 1.0)
        em.inputs['Strength'].default_value = 2.6
        mix = nt.nodes.new('ShaderNodeMixShader')
        nt.links.new(wf.outputs['Fac'], mix.inputs['Fac'])
        nt.links.new(bsdf.outputs['BSDF'], mix.inputs[1])
        nt.links.new(em.outputs['Emission'], mix.inputs[2])
        nt.links.new(mix.outputs['Shader'], out.inputs['Surface'])
        # Assign per-object (not material_override) so our luminous 6-DoF MetricGrid keeps its own shader!
        for obj in list(bpy.data.objects):
            if obj.type == 'MESH':
                obj.data.materials.clear()
                obj.data.materials.append(mat)
        # Clean dark slate void outside window (no outdoor lake/trees leaking into wireframe pass)
        _set_flat_world((0.010, 0.016, 0.026), 0.35)
        for obj in list(bpy.data.objects):
            if obj.type == 'LIGHT':
                obj.data.color = (0.85, 0.94, 1.0)
                obj.data.energy *= 0.25

        # Crisp 0.5m world-space 6-DoF metric grid across floor AND all four walls (visible at eye level!)
        grid_mat = make_emissive_mat('MetricGrid', (0.79, 0.97, 0.55, 1.0), strength=3.4)
        W_L, W_R, W_F, W_B, H = -2.35, 2.45, -2.00, 2.65, 2.95
        t_bar = 0.0065
        # Floor grid
        for gx in np.arange(-2.0, 2.5, 0.5):
            add_box(f'GridFloorX_{gx:.1f}', (float(gx), 0.32, 0.018), (t_bar, 4.5, t_bar), grid_mat)
        for gy in np.arange(-1.5, 2.6, 0.5):
            add_box(f'GridFloorY_{gy:.1f}', (0.05, float(gy), 0.018), (4.6, t_bar, t_bar), grid_mat)
        # Horizontal eye-level metric bands on all 4 walls (z = 0.5, 1.0, 1.5, 2.0, 2.5 m)
        for gz in (0.5, 1.0, 1.5, 2.0, 2.5):
            add_box(f'GridBackH_{gz:.1f}', (0.05, W_B - 0.004, gz), (4.7, t_bar, t_bar), grid_mat)
            add_box(f'GridFrontH_{gz:.1f}', (0.05, W_F + 0.004, gz), (4.7, t_bar, t_bar), grid_mat)
            add_box(f'GridLeftH_{gz:.1f}', (W_L + 0.004, 0.32, gz), (t_bar, 4.5, t_bar), grid_mat)
            add_box(f'GridRightH_{gz:.1f}', (W_R - 0.004, 0.32, gz), (t_bar, 4.5, t_bar), grid_mat)
        # Vertical 0.5m metric ticks on all 4 walls
        for gx in np.arange(-2.0, 2.5, 0.5):
            add_box(f'GridBackV_{gx:.1f}', (float(gx), W_B - 0.004, H * 0.5), (t_bar, t_bar, H - 0.1), grid_mat)
            add_box(f'GridFrontV_{gx:.1f}', (float(gx), W_F + 0.004, H * 0.5), (t_bar, t_bar, H - 0.1), grid_mat)
        for gy in np.arange(-1.5, 2.6, 0.5):
            add_box(f'GridLeftV_{gy:.1f}', (W_L + 0.004, float(gy), H * 0.5), (t_bar, t_bar, H - 0.1), grid_mat)
            if gy < -0.45 or gy > 1.85:
                add_box(f'GridRightV_{gy:.1f}', (W_R - 0.004, float(gy), H * 0.5), (t_bar, t_bar, H - 0.1), grid_mat)


def export_studio_env_probe(scene, env_path, eye_height=1.42):
    """Render a 256x128 32-bit linear 360x180 equirectangular HDRI at the speaker's 3D position.

    Orientation: camera looks along +X (center u=0.5 -> +X window, u=0.75 -> +Y back wall,
    u=0.25 -> -Y front wall, v=0 -> +Z ceiling, v=1 -> -Z floor), matching light_probe.py exactly.
    """
    env_path = Path(env_path)
    env_path.parent.mkdir(parents=True, exist_ok=True)
    prev_cam = scene.camera
    prev_engine = scene.render.engine
    prev_rx, prev_ry = scene.render.resolution_x, scene.render.resolution_y
    prev_fmt = scene.render.image_settings.file_format
    prev_depth = scene.render.image_settings.color_depth
    prev_samples = scene.cycles.samples
    prev_mb = scene.render.use_motion_blur
    prev_denoise = scene.cycles.use_denoising

    # EEVEE does not support PANO EQUIRECTANGULAR cameras; always probe with Cycles cleanly!
    # Also make scene AREA lights visible to the PANO probe camera so the probe measures true
    # incident radiance arriving at the speaker (direct lights + bounces), then restore immediately.
    scene.render.engine = 'CYCLES'
    prev_light_vis = []
    for obj in bpy.data.objects:
        if obj.type == 'LIGHT' and getattr(obj.data, 'type', None) in ('AREA', 'POINT'):
            prev_light_vis.append((obj, bool(getattr(obj, 'visible_camera', False))))
            if hasattr(obj, 'visible_camera'):
                obj.visible_camera = True
    bpy.ops.object.camera_add(location=(0.0, 0.0, eye_height))
    pano = bpy.context.active_object
    pano.name = 'StudioEnvProbeCam'
    pano.data.type = 'PANO'
    if hasattr(pano.data, 'panorama_type'):
        pano.data.panorama_type = 'EQUIRECTANGULAR'
    elif hasattr(pano.data, 'cycles') and hasattr(pano.data.cycles, 'panorama_type'):
        pano.data.cycles.panorama_type = 'EQUIRECTANGULAR'
    # Local -Z forward -> world +X; local +Y up -> world +Z; local +X right -> world -Y
    # In Blender equirectangular, u increases left-to-right (towards +X_local = -Y_world), so rotate +90 Z then flip or:
    # Let's align: rotation_euler = (pi/2, 0, -pi/2) -> camera forward (-Z_local) = +X, camera right (+X_local) = -Y, camera up (+Y_local) = +Z.
    # Wait: in equirect_directions, u=0.75 is phi=+pi/2 (+Y_world) while u increases rightward!
    # So we flip horizontally after loading OR store in exact canonical orientation via numpy if needed.
    pano.rotation_euler = (math.pi * 0.5, 0.0, -math.pi * 0.5)
    scene.camera = pano
    scene.render.resolution_x = 256
    scene.render.resolution_y = 128
    scene.render.use_motion_blur = False
    scene.render.image_settings.file_format = 'OPEN_EXR'
    scene.render.image_settings.color_depth = '32'
    if scene.render.engine == 'CYCLES':
        scene.cycles.samples = 32
        scene.cycles.use_denoising = False
    scene.frame_set(0)
    scene.render.filepath = str(env_path.resolve())
    bpy.ops.render.render(write_still=True)
    # Also save exact 32-bit float linear RGB .npy (flipped to match canonical equirect_directions: u=0.5 +X, u=0.75 +Y)
    im = bpy.data.images.load(str(env_path.resolve()), check_existing=False)
    ew, eh = im.size[0], im.size[1]
    pix = np.empty(ew * eh * 4, dtype=np.float32)
    im.pixels.foreach_get(pix)
    bpy.data.images.remove(im)
    rgb = np.maximum(pix.reshape(eh, ew, 4)[::-1, ::-1, :3], 0.0).copy()
    np.save(env_path.with_suffix('.npy'), rgb)
    print(f'Exported 360 HDR StudioEnv probe -> {env_path} (+ .npy)', flush=True)

    # Restore render settings, light camera visibility & camera cleanly
    for obj, was_vis in prev_light_vis:
        if hasattr(obj, 'visible_camera'):
            obj.visible_camera = was_vis
    bpy.data.objects.remove(pano, do_unlink=True)
    scene.camera = prev_cam
    scene.render.engine = prev_engine
    scene.render.resolution_x = prev_rx
    scene.render.resolution_y = prev_ry
    scene.render.image_settings.file_format = prev_fmt
    scene.render.image_settings.color_depth = prev_depth
    scene.render.use_motion_blur = prev_mb
    scene.cycles.samples = prev_samples
    scene.cycles.use_denoising = prev_denoise


def main():
    args = parse_args()
    cam_doc = json.loads(Path(args.camera).read_text())
    w_full, h_full = cam_doc['dimensions']
    frames = cam_doc['frames']
    fps = cam_doc.get('fps', 30)
    rw = max(64, int(round(w_full * args.scale / 2.0)) * 2)
    rh = max(64, int(round(h_full * args.scale / 2.0)) * 2)

    lighting = None
    if args.lighting and Path(args.lighting).is_file():
        lighting = json.loads(Path(args.lighting).read_text())
    eff_heading = float(args.heading) if args.heading is not None else float(lighting.get('autoStudioHeadingDeg', 0.0) if lighting else 0.0)

    focus_track = None
    if args.focus_track and Path(args.focus_track).is_file():
        focus_track = np.load(args.focus_track)

    scene = build_studio_scene(mood=args.mood, n_frames=len(frames), fps=fps, lighting=lighting, eye_height=args.eye_height)
    apply_render_mode(scene, args.render_mode)
    configure_render(scene, rw, rh, args.engine, args.samples)

    if args.export_env and args.render_mode == 'beauty':
        export_studio_env_probe(scene, args.export_env, eye_height=args.eye_height)

    if args.motion_blur > 0.0:
        scene.render.use_motion_blur = True
        scene.render.motion_blur_shutter = args.motion_blur
        if hasattr(scene.render, 'motion_blur_position'):
            scene.render.motion_blur_position = 'CENTER'

    bpy.ops.object.camera_add()
    cam_obj = bpy.context.active_object
    cam_obj.name = 'DepthStageCamera'
    scene.camera = cam_obj
    keyframe_camera_path(
        scene, cam_obj, frames, w_full, h_full,
        eff_heading, args.eye_height, args.fstop, args.focus, focus_track=focus_track,
    )
    if args.render_mode == 'wireframe':
        cam_obj.data.dof.use_dof = False

    if args.save_blend:
        Path(args.save_blend).parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(Path(args.save_blend).resolve()))
        print(f'Saved reusable studio scene to {args.save_blend}', flush=True)

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    indices = [int(x) for x in args.frames.split(',') if x.strip()] if args.frames.strip() else list(range(len(frames)))

    t0 = time.monotonic()
    rendered = 0
    for k, i in enumerate(indices):
        out_path = out_dir / f'{i:06d}.png'
        if out_path.exists() and not args.frames.strip():
            continue
        scene.frame_set(i)
        scene.render.filepath = str(out_path.resolve())
        bpy.ops.render.render(write_still=True)
        rendered += 1
        if rendered % 15 == 0 or k + 1 == len(indices):
            dt = time.monotonic() - t0
            rate = rendered / max(dt, 1e-3)
            eta = (len(indices) - (k + 1)) / max(rate, 1e-3)
            print(f'Studio3D render {k + 1}/{len(indices)} (frame {i}) | {rate:.2f} fps | ETA {eta:.0f}s', flush=True)
    print(f'Finished rendering {rendered} frames ({rw}x{rh}, {args.engine}) in {time.monotonic() - t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
