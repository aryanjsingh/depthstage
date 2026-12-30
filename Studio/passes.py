"""Render genuine clay and visible topology passes from the solved Blender file.

Example: blender -b Studio3D.blend -P passes.py -- --out /tmp/passes --start 185 --end 318
The development .blend remains intact. All overrides are in memory.
"""
from pathlib import Path
import argparse, sys, time
import bpy

def select_metal(scene):
    prefs=bpy.context.preferences.addons['cycles'].preferences
    for kind in ['METAL','OPTIX','CUDA','HIP']:
        try:
            prefs.compute_device_type=kind
            prefs.get_devices()
            if not any(d.type==kind for d in prefs.devices):continue
            for d in prefs.devices:d.use=(d.type==kind)
            scene.cycles.device='GPU'
            return
        except Exception:continue
    scene.cycles.device='CPU'

def setup(s,width,height,kind):
    s.render.engine='CYCLES'
    select_metal(s)
    s.camera.data.dof.use_dof=False
    s.render.use_motion_blur=False
    s.render.resolution_x=width
    s.render.resolution_y=height
    s.render.resolution_percentage=100
    s.render.use_persistent_data=True
    s.render.image_settings.file_format='PNG'
    s.render.image_settings.color_mode='RGB'
    s.render.image_settings.color_depth='8'
    s.render.image_settings.compression=10
    s.cycles.use_animated_seed=False
    s.cycles.seed=18
    s.render.fps=30
    s.cycles.samples=6
    s.cycles.use_denoising=True
    s.cycles.max_bounces=3
    s.cycles.diffuse_bounces=2
    s.cycles.glossy_bounces=1
    mat=bpy.data.materials.new('Proof '+kind)
    mat.use_nodes=True
    net=mat.node_tree
    if kind=='wire':
        s.cycles.use_denoising=False
        s.cycles.samples=4
        s.cycles.max_bounces=0
        s.cycles.use_adaptive_sampling=False
        s.view_settings.view_transform='Standard'
        s.view_settings.look='None'
        s.view_settings.exposure=0.
        net.nodes.clear()
        out=net.nodes.new('ShaderNodeOutputMaterial')
        light=net.nodes.new('ShaderNodeEmission')
        wire=net.nodes.new('ShaderNodeWireframe')
        wire.use_pixel_size=True
        wire.inputs['Size'].default_value=.88*width/810
        tint=net.nodes.new('ShaderNodeMixRGB')
        tint.inputs[1].default_value=(.0028,.0058,.009,1.)
        tint.inputs[2].default_value=(.71,.87,.93,1.)
        net.links.new(wire.outputs[0],tint.inputs[0])
        net.links.new(tint.outputs[0],light.inputs[0])
        net.links.new(light.outputs[0],out.inputs[0])
        world=bpy.data.worlds.new('Proof void')
        world.color=(.0028,.0058,.009)
        s.world=world
        # No beveled micro-triangles around planar cabinets in the topology view.
        for obj in s.objects:
            for mod in obj.modifiers:
                if mod.type=='BEVEL':mod.show_render=False
    else:
        shell=net.nodes.get('Principled BSDF')
        shell.inputs['Base Color'].default_value=(.60,.60,.60,1)
        shell.inputs['Roughness'].default_value=.90
        s.view_settings.view_transform='AgX'
        s.view_settings.look='AgX - Medium High Contrast'
        s.view_settings.exposure=.08
        for obj in s.objects:
            if obj.type=='LIGHT':obj.data.color=(1.,.989,.973)
    bpy.context.view_layer.material_override=mat
    return mat

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--kind',choices=['wire','clay'],required=True)
    p.add_argument('--start',type=int,default=174)
    p.add_argument('--end',type=int,default=320)
    p.add_argument('--frames',nargs='+',type=int)
    p.add_argument('--width',type=int,default=810)
    p.add_argument('--height',type=int,default=1440)
    opts=p.parse_args(sys.argv[sys.argv.index('--')+1:])
    s=bpy.context.scene
    setup(s,opts.width,opts.height,opts.kind)
    dest=opts.out/opts.kind;dest.mkdir(parents=True,exist_ok=True)
    indices=opts.frames or list(range(opts.start,opts.end+1))
    t0=time.perf_counter()
    for q,i in enumerate(indices):
        f=dest/f'{i:06d}.png'
        if f.exists() and f.stat().st_size>2000:continue
        s.frame_set(i)
        s.render.filepath=str(f.resolve())
        bpy.ops.render.render(write_still=True)
        if q%20==0:print(f'{opts.kind} {i} at {time.perf_counter()-t0:.2f}s',flush=True)

if __name__=='__main__':main()
