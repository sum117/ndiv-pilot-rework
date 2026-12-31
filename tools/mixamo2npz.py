"""Blender: a Mixamo FBX without skin to plain arrays, metres, Y up, facing +Z. mixamo2npz.py -- in.fbx out.npz"""

import bpy, sys, numpy as np

src, out = sys.argv[sys.argv.index('--') + 1 :]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath=src, automatic_bone_orientation=False)
a = next(o for o in bpy.data.objects if o.type == 'ARMATURE')
act = a.animation_data.action
f0, f1 = (int(round(v)) for v in act.frame_range)
C = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1.0]])
names = [b.name.split(':')[-1] for b in a.data.bones]
W = np.array(a.matrix_world)
rest = np.stack([C @ W @ np.array(b.matrix_local) for b in a.data.bones])
tail = np.stack([(C @ W @ np.array([*b.tail_local, 1.0]))[:3] for b in a.data.bones])
M = []
for f in range(f0, f1 + 1):
    bpy.context.scene.frame_set(f)
    M.append(np.stack([C @ np.array(a.matrix_world) @ np.array(a.pose.bones[b.name].matrix) for b in a.data.bones]))
np.savez(
    out,
    names=names,
    rest=rest,
    tail=tail,
    M=np.stack(M),
    fps=bpy.context.scene.render.fps / bpy.context.scene.render.fps_base,
    parent=[b.parent.name.split(':')[-1] if b.parent else '' for b in a.data.bones],
)
