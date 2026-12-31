"""Tripo FBX -> npz with verts (game axes: +X her left, +Y up, +Z front), polygon list. Height is 1.0, soles at 0."""

import bpy, sys, numpy as np

src, dst = sys.argv[sys.argv.index('--') + 1 :]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath=src)
V = []
F = []
n = 0
for o in bpy.context.scene.objects:
    if o.type != 'MESH':
        continue
    M = np.array(o.matrix_world)
    v = np.array([p.co for p in o.data.vertices])
    v = v @ M[:3, :3].T + M[:3, 3]
    V.append(v)
    F += [[i + n for i in p.vertices] for p in o.data.polygons]
    n += len(v)
V = np.concatenate(V)
V = np.stack([V[:, 0], V[:, 2], -V[:, 1]], 1)
lo, hi = V.min(0), V.max(0)
print('raw', lo, hi)
L = max(len(f) for f in F)
P = np.full((len(F), L), -1, int)
for i, f in enumerate(F):
    P[i, : len(f)] = f
np.savez(dst, V=V, F=P)
