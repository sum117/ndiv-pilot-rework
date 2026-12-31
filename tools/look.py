"""Workbench/EEVEE-free clay turnaround of any FBX/GLB. blender -b -P tools/look.py -- in out.png [zoom]"""

import bpy, sys, math
from mathutils import Vector

src, out = sys.argv[sys.argv.index('--') + 1 :][:2]
extra = sys.argv[sys.argv.index('--') + 3 :]
bpy.ops.wm.read_factory_settings(use_empty=True)
(bpy.ops.wm.fbx_import if src.endswith('fbx') else bpy.ops.import_scene.gltf)(filepath=src)
sc = bpy.context.scene
sc.render.engine = 'BLENDER_WORKBENCH'
sh = sc.display.shading
sh.light = 'MATCAP'
sh.studio_light = 'clay_studio.exr'
sh.show_cavity = True
sh.color_type = 'SINGLE'
sh.single_color = (0.75, 0.75, 0.75)
sc.view_settings.view_transform = 'Standard'
wire = 'wire' in extra
ob = [o for o in bpy.data.objects if o.type == 'MESH']
P = [o.matrix_world @ v.co for o in ob for v in o.data.vertices]
mn = Vector([min(p[i] for p in P) for i in range(3)])
mx = Vector([max(p[i] for p in P) for i in range(3)])
c = (mn + mx) / 2
H = mx.z - mn.z
if wire:
    for o in ob:
        d = o.copy()
        d.data = o.data.copy()
        sc.collection.objects.link(d)
        m = d.modifiers.new('w', 'WIREFRAME')
        m.thickness = 0.0012 * H
        m.use_replace = True
        m.use_even_offset = False
        d.color = (0, 0, 0, 1)
        o.color = (0.8, 0.8, 0.8, 1)
    sh.color_type = 'OBJECT'
cam = bpy.data.cameras.new('c')
cam.type = 'ORTHO'
co = bpy.data.objects.new('c', cam)
sc.collection.objects.link(co)
sc.camera = co
tgt, scale = c, H * 1.06
if 'head' in extra:
    tgt = Vector((c.x, c.y, mn.z + H * 0.925))
    scale = H * 0.19
if 'hand' in extra:
    tgt = Vector((c.x, mx.y - H * 0.05, mn.z + H * 0.79))
    scale = H * 0.15
sc.render.resolution_x = sc.render.resolution_y = 700
front = float(next((e[2:] for e in extra if e.startswith('f=')), '0'))
from pathlib import Path

fs = []
import tempfile

t = tempfile.mkdtemp()
for i, a in enumerate([0, 45, 90, 180] if 'hand' not in extra else [0, 60, 120, 180]):
    r = math.radians(front + a)
    d = Vector((math.cos(r), math.sin(r), 0))
    if 'hand' in extra:
        d = Vector((math.cos(math.radians(a)), 0, math.sin(math.radians(a))))
    co.location = tgt + d * 5
    co.rotation_euler = (-d).to_track_quat('-Z', 'Y').to_euler()
    cam.ortho_scale = scale
    sc.render.filepath = f'{t}/{i}.png'
    bpy.ops.render.render(write_still=True)
    fs.append(sc.render.filepath)
import subprocess

subprocess.run(['magick', *fs, '+append', out])
