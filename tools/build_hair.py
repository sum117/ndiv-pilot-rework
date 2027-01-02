"""Blender: unwraps a wig. build_hair.py -- female_hair_ponytail
Layers of hair that lie over each other look the same way, so the projection puts them into one island on the same texels. apart() divides such an island. Locks that have a strip of the texture already ("uv" in the mesh, see strips() in hair_compose) keep it, and the rest goes below them."""

import bpy, sys, os, numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from tools import project, soft


def apart(F, uv, N=1400):
    """Texture coordinates in which no island covers itself: each grows from face to face until the next face would fall on one it has, which then starts another island. uv holds one row per polygon corner."""
    at = np.cumsum([0] + [len(f) for f in F])
    key = np.round(uv * 1e5).astype(int)
    side = {}
    near = [[] for _ in F]
    for i, f in enumerate(F):
        for k in range(len(f)):
            a, b = at[i] + k, at[i] + (k + 1) % len(f)
            e = frozenset(((f[k], *key[a]), (f[(k + 1) % len(f)], *key[b])))
            j = side.setdefault(e, i)
            if j != i:
                near[i].append(j)
                near[j].append(i)

    def texels(i):
        P = uv[at[i] : at[i + 1]] * N
        out = []
        for k in range(1, len(P) - 1):
            (ax, ay), (bx, by), (cx, cy) = p = P[[0, k, k + 1]]
            D = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)
            if abs(D) < 1e-9:
                continue
            (x0, y0), (x1, y1) = np.floor(p.min(0) - 0.5).astype(int), np.ceil(p.max(0) + 0.5).astype(int)
            X, Y = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
            v = ((X - ax) * (cy - ay) - (cx - ax) * (Y - ay)) / D
            w = ((bx - ax) * (Y - ay) - (X - ax) * (by - ay)) / D
            m = (1 - v - w > 1e-3) & (v > 1e-3) & (w > 1e-3)
            out += zip((X[m] - 0.5).astype(int).tolist(), (Y[m] - 0.5).astype(int).tolist())
        return set(out)

    own = [texels(i) for i in range(len(F))]
    chart = np.full(len(F), -1)
    n = 0
    for s in sorted(range(len(F)), key=lambda i: -len(own[i])):
        if chart[s] >= 0:
            continue
        have = set(own[s])
        chart[s] = n
        todo = [s]
        while todo:
            for j in near[todo.pop(0)]:
                if chart[j] < 0 and not have & own[j]:
                    chart[j] = n
                    have |= own[j]
                    todo.append(j)
        n += 1
    print('islands', n)
    c = np.repeat(chart, np.diff(at))
    return uv + np.stack([c % 64, c // 64], 1) * 2.0


if __name__ == '__main__':
    n = sys.argv[sys.argv.index('--') + 1]
    d = np.load(f'{ROOT}/work/mesh/{n}.npz')
    V = d['V']
    F = [[int(i) for i in f[f >= 0]] for f in d['F']]
    every = F
    mend = project.hair(n).get('mend')
    if mend:  # a hollow or a fold in the raw mesh, which would tear the picture on it
        V = soft.relax(V, np.array([[f[0], f[k], f[k + 1]] for f in F for k in range(1, len(f) - 1)]), mend)
    given = d['uv'] if 'uv' in d else np.full((sum(map(len, F)), 2), np.nan)
    free = np.isnan(given[:, 0])
    F = [f for f, a in zip(F, np.cumsum([0] + [len(f) for f in F])) if free[a]]
    L = sum(map(len, F))
    bpy.ops.wm.read_factory_settings(use_empty=True)
    me = bpy.data.meshes.new('h')
    me.from_pydata([(v[0], -v[2], v[1]) for v in V], [], F)
    ob = bpy.data.objects.new('h', me)
    bpy.context.collection.objects.link(ob)
    bpy.context.view_layer.objects.active = ob
    ob.select_set(True)
    me.uv_layers.new(name='UVMap')
    edit = lambda: (bpy.ops.object.mode_set(mode='EDIT'), bpy.ops.mesh.select_all(action='SELECT'))
    uv = np.zeros(L * 2)
    edit()
    bpy.ops.uv.smart_project(angle_limit=np.radians(62), island_margin=0.004, area_weight=0.3, correct_aspect=False)
    bpy.ops.object.mode_set(mode='OBJECT')
    me.uv_layers[0].data.foreach_get('uv', uv)
    me.uv_layers[0].data.foreach_set('uv', apart(F, uv.reshape(-1, 2).copy()).ravel())
    edit()
    bpy.ops.uv.select_all(action='SELECT')
    bpy.ops.uv.average_islands_scale()
    bpy.ops.uv.pack_islands(rotate=True, scale=True, margin_method='FRACTION', margin=0.004, shape_method='CONCAVE')
    bpy.ops.object.mode_set(mode='OBJECT')
    me.uv_layers[0].data.foreach_get('uv', uv)
    uv = uv.reshape(-1, 2)
    if not free.all():
        uv[:, 1] *= given[~free, 1].min()
    given[free] = uv
    F = every
    np.savez(
        f'{ROOT}/work/body/{n}.npz',
        V=V,
        Fi=np.concatenate(F),
        Fn=np.array([len(f) for f in F]),
        uv=given,
        lab=np.array(['hair'] * len(F)),
        isheadF=np.zeros(len(F), bool),
    )
    print('OK', len(V), len(F))
