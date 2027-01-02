"""Blender: builds one dressed body from the Tripo meshes. Head swap, part labels, UVs, joints, weights.
blender -b --factory-startup -P tools/build_body.py -- female_casual"""

import bpy, bmesh, sys, os, json, numpy as np
from mathutils import Vector

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools import project
from tools.project import ROOT

name = sys.argv[sys.argv.index('--') + 1]
BODY = project.split(name)[0]
cfg = project.body(name)
O = project.outfit(name)
J = cfg['joints']
H = cfg['height']
NK = cfg['neck']


def load(n):
    d = np.load(f'{ROOT}/work/mesh/{BODY}_{n}.npz')
    return d['V'] * H, [list(f[f >= 0]) for f in d['F']]


def normals(V, F):
    N = []
    for f in F:
        P = V[f]
        a = np.cross(P, np.roll(P, -1, 0)).sum(0)
        N.append(a / (np.linalg.norm(a) + 1e-12))
    return np.array(N)


def edges(F):
    E = {}
    for i, f in enumerate(F):
        for a, b in zip(f, f[1:] + f[:1]):
            E.setdefault((min(a, b), max(a, b)), []).append(i)
    return E


def comps(n, pairs):
    p = list(range(n))

    def find(a):
        while p[a] != a:
            p[a] = p[p[a]]
            a = p[a]
        return a

    for a, b in pairs:
        p[find(a)] = find(b)
    return np.array([find(i) for i in range(n)])


def submesh(V, F, keep):
    F = [f for f, k in zip(F, keep) if k]
    u = sorted({i for f in F for i in f})
    m = {a: i for i, a in enumerate(u)}
    return V[u], [[m[i] for i in f] for f in F]


V, F = load(O['mesh'])
# --- raised parts that the mesh and the drawing place differently: move the mesh, on its own surface, to where the drawing has them (both sides)
for g in O.get('reshape', []):
    fr = np.array([q[:3] for q in g['points']])
    to = np.array([q[3:] for q in g['points']])
    quad = lambda x, y: np.stack([x**0, x, y, x * x, x * y, y * y], -1)
    hold = np.concatenate([fr, np.array(g['hold'])])
    k = np.linalg.lstsq(quad(hold[:, 0], hold[:, 1]), hold[:, 2], rcond=None)[0]
    print('reshape', g['name'], 'surface fit off by at most %.4f' % np.abs(quad(hold[:, 0], hold[:, 1]) @ k - hold[:, 2]).max())
    for sx in (1, -1):
        d = np.linalg.norm(V[None] - (fr * [sx, 1, 1])[:, None], axis=2)
        i = d.argmin(1)
        assert d.min(1).max() < 0.004, (g['name'], d.min(1))
        W = np.c_[to[:, 0] * sx, to[:, 1], V[i, 2] + quad(to[:, 0], to[:, 1]) @ k - quad(fr[:, 0], fr[:, 1]) @ k]
        for a, w in zip(i, W):
            V[np.linalg.norm(V - V[a], axis=1) < 1e-5] = w
if 'cut' in O:
    from tools import tailor

    F = tailor.drop(V, F, O['cut'].get('drop', []))
Vb, Fb = load(cfg['head_from'])


# --- head swap: every outfit wears the same head
def head_faces(V, F):
    C = np.array([V[f].mean(0) for f in F])
    N = normals(V, F)
    pr = []
    for e, fs in edges(F).items():
        if len(fs) != 2:
            continue
        a, b = fs
        ang = np.degrees(np.arccos(np.clip(N[a] @ N[b], -1, 1)))
        m = V[list(e)].mean(0)
        if (C[b] - C[a]) @ N[a] > 0 and ang > 28 and NK['crease'][0] < m[1] < NK['crease'][1] and abs(m[0]) < 0.085:
            continue
        pr.append((a, b))
    c = comps(len(F), pr)
    return c == c[C[:, 1].argmax()]


Cb = np.array([Vb[f].mean(0) for f in Fb])
pr = [fs for fs in edges(Fb).values() if len(fs) == 2 and min(Cb[fs[0]][1], Cb[fs[1]][1]) > cfg['neck_cut']]
c = comps(len(Fb), pr)
Hv, Hf = submesh(Vb, Fb, c == c[Cb[:, 1].argmax()])
if O['mesh'] != cfg['head_from']:
    k = ~head_faces(V, F)
    k &= np.array([V[f].mean(0)[1] < NK['body_below'] for f in F])
    V, F = submesh(V, F, k)
    t = np.clip((NK['fit_from'] - Hv[:, 1]) / (NK['fit_from'] - NK['fit_to']), 0, 1)
    t = t * t * (3 - 2 * t)
    sx, sz = (1 - (1 - k) * t for k in O['neck_fit'])
    cz = NK['centre_z']
    Hv = Hv.copy()
    under = Hv[:, 2] < 0.045
    Hv[:, 0] = np.where(under, Hv[:, 0] * sx, Hv[:, 0])
    Hv[:, 2] = np.where(under, cz + (Hv[:, 2] - cz) * sz, Hv[:, 2])
    Hv[:, 2] += O['head_dz']
else:
    V, F = submesh(V, F, c != c[Cb[:, 1].argmax()])
if 'ears' in O:
    from tools import tailor

    Hv = tailor.flat_ears(Hv, O['ears'])
if 'head_shape' in O:
    from tools import tailor

    Hv = tailor.pull(Hv, O['head_shape'])
if 'width' in O.get('cut', {}):
    V, F, _ = tailor.close(V, F, np.ones(len(F), bool), O['cut'])
nb = len(V)
isheadV = np.r_[np.zeros(nb, bool), np.ones(len(Hv), bool)]
V = np.concatenate([V, Hv])
isheadF = np.r_[np.zeros(len(F), bool), np.ones(len(Hf), bool)]
F = F + [[i + nb for i in f] for f in Hf]
C = np.array([V[f].mean(0) for f in F])
N = normals(V, F)
E = edges(F)
dz = O['head_dz']


# --- joints from cross-sections of this very mesh
def centre(axis, at, sel):
    P = []
    for a, b in E:
        p, q = V[a], V[b]
        if (p[axis] - at) * (q[axis] - at) <= 0 and abs(p[axis] - q[axis]) > 1e-9:
            x = p + (q - p) * (at - p[axis]) / (q[axis] - p[axis])
            if sel(x):
                P.append(x)
    P = np.array(P)
    return (P.min(0) + P.max(0)) / 2


arm = lambda x: centre(0, x, lambda p: p[1] > 1.30)
leg = lambda y: centre(1, y, lambda p: 0 < p[0] < 0.23)
j = {}
j['root'] = np.zeros(3)
sh, el, wr = arm(J['shoulder_x']), arm(J['elbow_x']), arm(J['wrist_x'])
at = cfg['shoulder_read_at']
sh[1] = arm(at['height'])[1] - 0.002
sh[2] = arm(at['depth'])[2]
kn, an = leg(J['knee_y']), leg(J['ankle_y'])
th = leg(0.80)
hipz = leg(0.86)[2]
hz = lambda y: centre(1, y, lambda p: abs(p[0]) < 0.2)[2]
j['pelvis'] = np.array([0, J['pelvis_y'], hipz - 0.005])
for k, y in zip(('spine_01', 'spine_02', 'spine_03'), J['spine_y']):
    j[k] = np.array([0, y, hz(y) - 0.012])
j['neck_01'] = np.array([0, J['neck_y'], -0.040 + dz])
j['Head'] = np.array([0, J['head_y'], -0.018 + dz])
cl = np.array(J['clavicle'])
cl[2] = dz + 0.0
j['clavicle_l'] = cl
j['upperarm_l'], j['lowerarm_l'], j['hand_l'] = sh, el, wr
j['thigh_l'] = np.array([J['hip_x'], J['hip_y'], hipz])
j['calf_l'] = kn + [0, 0, -0.004]
j['foot_l'] = an
j['ball_l'] = np.array([an[0] + 0.012, J['ball_y'], J['ball_z'] + dz * 0.5])
j['ball_leaf_l'] = np.array([an[0] + 0.02, J['ball_y'], J['toe_z'] + dz * 0.5])


# fingers: connected pieces of the mesh past the finger webs
def finger_comps(xc):
    pr = [e for e in E if V[e[0]][0] > xc and V[e[1]][0] > xc and min(V[e[0]][1], V[e[1]][1]) > 1.30]
    c = comps(len(V), pr)
    r = []
    for k in np.unique(c[(V[:, 0] > xc)]):
        i = np.nonzero(c == k)[0]
        if len(i) > 5:
            r.append(i)
    return r


best = None
for xc in np.arange(*cfg['finger_webs'], 0.002):
    r = [i for i in finger_comps(xc) if np.ptp(V[i, 0]) > 0.04 and V[i, 0].max() > 0.80]
    if len(r) == 4:
        best = (xc, r)
        break
xc, fing = best
fing = sorted(fing, key=lambda i: -V[i, 2].mean())
fv = {}
for f, i in zip(('index', 'middle', 'ring', 'pinky'), fing):
    P = V[i]
    tip = P[P[:, 0] > P[:, 0].max() - 0.004].mean(0)
    base = P[P[:, 0] < P[:, 0].min() + 0.006].mean(0)
    d = tip - base
    L = np.ptp(V[np.concatenate(fing), 0])
    d = d * (cfg['finger_share'][f] * cfg['finger_length'] / np.linalg.norm(d))
    base = tip - d
    j[f + '_01_l'] = base
    j[f + '_02_l'] = base + d * 0.44
    j[f + '_03_l'] = base + d * 0.72
    j[f + '_04_leaf_l'] = tip
    fv[f] = i
infing = set(np.concatenate(fing).tolist())
thumbsel = [
    i
    for i in range(len(V))
    if i not in infing and V[i][0] > 0.70 and V[i][2] > j['index_01_l'][2] + 0.014 and 1.3 < V[i][1] < wr[1] - 0.010
]
TP = V[thumbsel]
tip = TP[TP[:, 0] > TP[:, 0].max() - 0.006].mean(0)
tb = wr + np.array([0.036, -0.014, 0.030])
d = tip - tb
j['thumb_01_l'] = tb
j['thumb_02_l'] = tb + d * 0.42
j['thumb_03_l'] = tb + d * 0.72
j['thumb_04_leaf_l'] = tip
fv['thumb'] = np.array(thumbsel)
for k in [k for k in j if k.endswith('_l')]:
    j[k[:-2] + '_r'] = j[k] * [-1, 1, 1]
print('JOINTS', {k: [round(float(t), 3) for t in v] for k, v in j.items() if not k.endswith('_r')})
print('web x %.3f' % xc)
if 'sleeve_head' in O:
    # A sleeve drawn on a raised arm stands up at the shoulder and puffs once the arm hangs. Its upper half runs in one falling curve from the shoulder to the sleeve.
    x0, x1 = O['sleeve_head']
    cy = lambda x: np.interp(x, [x0, x1], [arm(max(x0, 0.215))[1], arm(x1)[1]])
    cz = lambda x: np.interp(x, [x0, x1], [arm(max(x0, 0.215))[2], arm(x1)[2]])
    a_ = np.abs(V[:, 0])
    th_ = np.arctan2(V[:, 1] - cy(a_), V[:, 2] - cz(a_))
    r_ = np.hypot(V[:, 1] - cy(a_), V[:, 2] - cz(a_))
    on_ = (V[:, 1] > 1.3) & ~isheadV

    def ring(x, q):
        k = np.nonzero(on_ & (np.abs(a_ - x) < 0.014))[0]
        w = np.exp(-(((np.angle(np.exp(1j * (q[:, None] - th_[k])))) / 0.22) ** 2)) + 1e-9
        return (w * r_[k]).sum(1) / w.sum(1)

    m_ = np.nonzero(on_ & (a_ > x0) & (a_ < x1))[0]
    q = th_[m_]
    t = (a_[m_] - x0) / (x1 - x0)
    ra, rb = ring(x0, q), ring(x1, q)
    goal = rb + (ra - rb) * (1 - t) ** 2.2
    up = np.clip((np.sin(q) + 0.15) / 0.6, 0, 1)
    up = up * up * (3 - 2 * up)
    new = r_[m_] + (goal - r_[m_]) * up
    print('sleeve head moved by at most %.4f' % np.abs(new - r_[m_]).max())
    V[m_, 1], V[m_, 2] = cy(a_[m_]) + new * np.sin(q), cz(a_[m_]) + new * np.cos(q)
# --- part labels
zc_leg = {}


def legz(y):
    k = round(y / 0.02)
    if k not in zc_leg:
        try:
            zc_leg[k] = leg(max(0.13, min(0.92, k * 0.02)))
        except Exception:
            zc_leg[k] = leg(0.9)
    return zc_leg[k]


torz = {k: hz(k * 0.02) for k in range(47, 77)}
torz.update({k: torz[47] for k in range(36, 47)})
lab = []
for i in range(len(F)):
    c, n = C[i], N[i]
    s = 'L' if c[0] > 0 else 'R'
    ax = abs(c[0])
    if isheadF[i]:
        fy = cfg['face']['y']
        if c[2] - dz > cfg['face']['z_min'] and fy[0] < c[1] < fy[1] and n[2] > 0.05 and n[1] > -0.75:
            l = 'face'
        else:
            l = 'head' + s
    elif ax > J['wrist_x'] - 0.004 and c[1] > 1.3:
        l = ('handT' if n[1] > 0 else 'handB') + s
    elif ax > 0.185 and c[1] > 1.36:
        a = arm(min(max(ax, 0.21), 0.655))
        l = ('armF' if c[2] > a[2] else 'armB') + s
    elif c[1] < O['boot_top']:
        a = legz(max(c[1], 0.14))
        l = (
            'sole' + s
            if (n[1] < -0.3 and c[1] < 0.035) or (c[1] < 0.016 and np.ptp(V[F[i], 1]) < 0.02)
            else ('bootO' if ax > (legz(0.14)[0] if c[1] < 0.1 else a[0]) else 'bootI') + s
        )
    elif c[1] < O['waist']:
        if c[1] < 0.92:
            z0 = legz(c[1])[2]
        else:
            z0 = torz[round(c[1] / 0.02)]
        l = ('legF' if c[2] > z0 else 'legB') + s
    else:
        l = 'torsoF' if c[2] > torz[min(76, round(c[1] / 0.02))] else 'torsoB'
    lab.append(l)
nbr = [[] for _ in F]
for fs in E.values():
    if len(fs) == 2:
        nbr[fs[0]].append(fs[1])
        nbr[fs[1]].append(fs[0])
fixed = [l[:4] in ('sole',) for l in lab]
for _ in range(6):
    new = list(lab)
    for i, l in enumerate(lab):
        if fixed[i] or not nbr[i]:
            continue
        k = [lab[q] for q in nbr[i]]
        m = max(set(k), key=k.count)
        if m != l and k.count(m) > len(k) / 2 and m[:4] != 'sole':
            new[i] = m
    lab = new
lab = np.array(lab)
# --- Blender mesh, seams, UVs
bpy.ops.wm.read_factory_settings(use_empty=True)
me = bpy.data.meshes.new('body')
B = lambda v: (v[0], -v[2], v[1])
me.from_pydata([B(v) for v in V], [], F)
ob = bpy.data.objects.new('body', me)
bpy.context.collection.objects.link(ob)
bpy.context.view_layer.objects.active = ob
ob.select_set(True)
me.uv_layers.new(name='UVMap')
eidx = {tuple(sorted(e.vertices)): e.index for e in me.edges}
for e, fs in E.items():
    if len(fs) != 2 or lab[fs[0]] != lab[fs[1]]:
        me.edges[eidx[e]].use_seam = True
bpy.ops.object.mode_set(mode='EDIT')
bpy.ops.mesh.select_all(action='SELECT')
bpy.ops.uv.unwrap(method='MINIMUM_STRETCH', fill_holes=False, iterations=60, margin=0.002)
isl = comps(len(F), [fs for fs in E.values() if len(fs) == 2 and lab[fs[0]] == lab[fs[1]]])
for how in ('ANGLE_BASED', 'CONFORMAL'):  # a piece that came out much longer than it is on the body is unwrapped in another way
    bpy.ops.object.mode_set(mode='OBJECT')
    me.uv_layers[0].data.foreach_get('uv', (uv := np.zeros(len(me.loops) * 2)))
    at = np.array([p.loop_start for p in me.polygons])
    bad = []
    for k in np.unique(isl):
        f = np.nonzero(isl == k)[0]
        q = np.concatenate([uv.reshape(-1, 2)[at[i] : at[i] + len(F[i])] for i in f])
        flat = (
            sum(abs(np.cross(*(np.c_[t[1:3] - t[0], np.zeros(2)]))[2]) for i in f for t in [uv.reshape(-1, 2)[at[i] : at[i] + len(F[i])]])
            / 2
        )
        solid = np.ptp(V[np.unique(np.concatenate([F[i] for i in f]))], 0)
        area = sum(np.linalg.norm(np.cross(V[F[i][1]] - V[F[i][0]], V[F[i][2]] - V[F[i][0]])) for i in f) / 2
        if np.ptp(q, 0).max() / (flat + 1e-12) ** 0.5 > 4 * np.linalg.norm(solid) / area**0.5:
            bad.append(k)
    for i, p in enumerate(me.polygons):
        p.select = isl[i] in bad
    bpy.ops.object.mode_set(mode='EDIT')
    if not bad:
        break
    print('unwrapped again', how, [lab[np.nonzero(isl == k)[0][0]] for k in bad])
    bpy.ops.uv.unwrap(method=how, fill_holes=False, margin=0.002)
bpy.ops.mesh.select_all(action='SELECT')
bpy.ops.uv.select_all(action='SELECT')
bpy.ops.uv.average_islands_scale()
bpy.ops.object.mode_set(mode='OBJECT')
uv = np.zeros(len(me.loops) * 2)
me.uv_layers[0].data.foreach_get('uv', uv)
uv = uv.reshape(-1, 2)
D = cfg['density']
key = lambda l: (
    'face'
    if l == 'face'
    else 'hand'
    if l.startswith('hand')
    else 'head'
    if l.startswith('head')
    else 'sole'
    if l.startswith('sole')
    else 'boot'
    if l.startswith('boot')
    else 'body'
)
ls = np.array([p.loop_start for p in me.polygons])
lt = np.array([p.loop_total for p in me.polygons])
lf = np.repeat(np.arange(len(F)), lt)
for k in np.unique(isl):
    m = isl[lf] == k
    d = D.get(key(lab[np.nonzero(isl == k)[0][0]]), 1.0)
    c0 = uv[m].mean(0)
    uv[m] = c0 + (uv[m] - c0) * d
me.uv_layers[0].data.foreach_set('uv', uv.ravel())
me.update()
bpy.ops.object.mode_set(mode='EDIT')
bpy.ops.mesh.select_all(action='SELECT')
bpy.ops.uv.select_all(action='SELECT')
bpy.ops.uv.pack_islands(rotate=True, scale=True, margin_method='FRACTION', margin=0.006, shape_method='CONCAVE')
bpy.ops.object.mode_set(mode='OBJECT')
me.uv_layers[0].data.foreach_get('uv', (uv := np.zeros(len(me.loops) * 2)))
uv = uv.reshape(-1, 2)
A = 0
for p in range(len(F)):
    q = uv[ls[p] : ls[p] + lt[p]]
    A += abs(np.cross(np.c_[q, np.zeros(len(q))], np.c_[np.roll(q, -1, 0), np.zeros(len(q))]).sum(0)[2]) / 2
print('islands', len(np.unique(isl)), 'uv used %.2f' % A, 'verts', len(V), 'faces', len(F), 'tris', sum(len(f) - 2 for f in F))
# --- weights: bone heat on the closed source mesh, then carried over
ad = bpy.data.armatures.new('rig')
ao = bpy.data.objects.new('rig', ad)
bpy.context.collection.objects.link(ao)
bpy.context.view_layer.objects.active = ao
bpy.ops.object.mode_set(mode='EDIT')
tails = {'pelvis': 'spine_01', 'spine_01': 'spine_02', 'spine_02': 'spine_03', 'spine_03': 'neck_01', 'neck_01': 'Head'}
for s in ('_l', '_r'):
    tails.update(
        {
            'clavicle' + s: 'upperarm' + s,
            'upperarm' + s: 'lowerarm' + s,
            'lowerarm' + s: 'hand' + s,
            'hand' + s: 'middle_01' + s,
            'thigh' + s: 'calf' + s,
            'calf' + s: 'foot' + s,
            'foot' + s: 'ball' + s,
            'ball' + s: 'ball_leaf' + s,
        }
    )
for b, t in tails.items():
    e = ad.edit_bones.new(b)
    e.head = B(j[b])
    e.tail = B(j[t])
e = ad.edit_bones.new('Head')
e.head = B(j['Head'])
e.tail = B(j['Head'] + np.array([0, 0.2, 0]))
bpy.ops.object.mode_set(mode='OBJECT')
src = O['mesh']
Vs, Fs = load(src)
Es = edges(Fs)
cs = comps(len(Vs), list(Es))
big = np.bincount(cs).argmax()
apart = (cs != big).mean() > 0.05
if not apart:
    Vs, Fs = submesh(Vs, Fs, [cs[f[0]] == big for f in Fs])
ms = bpy.data.meshes.new('src')
ms.from_pydata([B(v) for v in Vs], [], Fs)
so = bpy.data.objects.new('src', ms)
bpy.context.collection.objects.link(so)
for x in bpy.context.selected_objects:
    x.select_set(False)
if apart:
    # torso, legs and boots are separate pieces: bone heat needs one closed skin around all of them
    bpy.context.view_layer.objects.active = so
    so.select_set(True)
    ms.remesh_voxel_size = 0.009
    ms.remesh_voxel_adaptivity = 0
    bpy.ops.object.voxel_remesh()
    ms = so.data
    Vs = np.array([(v.co[0], v.co[2], -v.co[1]) for v in ms.vertices])
    Fs = [list(f.vertices) for f in ms.polygons]
    print('pieces fused for the weights:', len(Vs), 'points')
so.select_set(True)
ao.select_set(True)
bpy.context.view_layer.objects.active = ao
bpy.ops.object.parent_set(type='ARMATURE_AUTO')
bn = [g.name for g in so.vertex_groups]
Ws = np.zeros((len(Vs), len(bn)))
for v in ms.vertices:
    for g in v.groups:
        Ws[v.index, g.group] = g.weight
print('heat: unweighted verts', int((Ws.sum(1) < 1e-4).sum()), 'of', len(Vs))
lost = Ws.sum(1) < 1e-4
if lost.any() and not lost.all():
    # bone heat leaves points out that see no bone, such as the top of a raised pad: they take the weights around them
    Vn = np.array(Vs)
    good = np.nonzero(~lost)[0]
    for i in np.nonzero(lost)[0]:
        Ws[i] = Ws[good[np.linalg.norm(Vn[good] - Vn[i], axis=1).argmin()]]
    a, b = np.array(list(edges(Fs))).T
    a, b = np.r_[a, b], np.r_[b, a]
    k = lost[a]
    a, b = a[k], b[k]
    n = np.maximum(np.bincount(a, minlength=len(Vs)), 1)[:, None]
    for _ in range(200):
        s = np.zeros_like(Ws)
        np.add.at(s, a, Ws[b])
        Ws[lost] = (s / n)[lost]
from mathutils.bvhtree import BVHTree
from mathutils.interpolate import poly_3d_calc

bvh = BVHTree.FromPolygons([Vector(v) for v in Vs], Fs)
W = np.zeros((len(V), len(bn)))
for i, v in enumerate(V):
    p, _, fi, _ = bvh.find_nearest(Vector(v))
    f = Fs[fi]
    w = poly_3d_calc([Vector(Vs[k]) for k in f], p)
    W[i] = sum(a * Ws[k] for a, k in zip(w, f))
if cfg.get('round_off'):
    from tools.round_off import round_off, crease

    V, F, uv, lab, isheadF, isheadV, W = round_off(V, F, np.array(uv), lab, isheadF, isheadV, W, crease(O), cfg['round_off'])
np.savez(
    f'{ROOT}/work/body/{name}.npz',
    V=V,
    Fi=np.concatenate(F),
    Fn=np.array([len(f) for f in F]),
    uv=uv,
    lab=lab,
    ishead=isheadV,
    isheadF=isheadF,
    W=W,
    wb=np.array(bn),
    jn=np.array(list(j)),
    jp=np.array(list(j.values())),
    **{'fv_' + k: np.array(v) for k, v in fv.items()},
)
print('OK', name)
