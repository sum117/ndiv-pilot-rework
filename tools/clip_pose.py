"""What the game's code makes of a clip before a pilot shows it (scripts/set4_pilot.gd: _lib, pack_clip, _convert, drive), on arrays. clip_fit.py works on the result, so a clip is judged as it is seen.
clip_pose.py DUMP libs=DIR : compares this with the bone poses that the game's own code gave (tools/clip_run.py)."""

import sys, os, json, struct, numpy as np

sys.path.insert(0, __file__.rsplit('/', 2)[0])
from tools.project import ROOT
from scipy.spatial.transform import Rotation as R, Slerp

SRC = ROOT + '/source/quaternius/'
LIB = {
    'ual': ('ual', 'UAL1_Standard.glb'),
    'ual2': ('ual2', 'UAL2.glb'),
    'hand': ('hand', 'UAL_Hand.glb'),
    'smoke': ('hand', 'UAL_Smoke.glb'),
    'drill': ('hand', 'UAL_Drill.glb'),
}
FIN = ('thumb', 'index', 'middle', 'ring', 'pinky')
TRUNK = ('pelvis', 'spine_01', 'spine_02', 'spine_03', 'neck_01', 'Head')
LEGS = tuple(b + s for b in ('thigh', 'calf', 'foot', 'ball') for s in ('_l', '_r'))
ARMS = tuple(b + s for b in ('clavicle', 'upperarm', 'lowerarm', 'hand') for s in ('_l', '_r'))
UPPER = ('spine_01', 'spine_02', 'spine_03', 'neck_01', 'Head', *ARMS)
HEAD_UP, CLAV, IDLE, SIT, TALK = 25.0, 0.6, 0.6, 0.5, 0.25
isfin = lambda b: b.split('_')[0] in FIN


def ease(q, rest, k):
    return rest * R.from_rotvec((rest.inv() * q).as_rotvec() * (1 - k))


def at(key, q, t):
    """Rotations at the times t; a key with one frame stands still."""
    if len(key) < 2:
        return R.from_quat(np.repeat(q[:1], len(t), 0))
    return Slerp(key, R.from_quat(q))(np.clip(t, key[0], key[-1]))


class Lib:
    """Skeleton and clips of a library (GLB), read without a glTF module: those take seconds for a file with 130 clips."""

    def __init__(s, path):
        b = open(path, 'rb').read()
        n, _ = struct.unpack('<II', b[12:20])
        s.g = g = json.loads(b[20 : 20 + n])
        m, _ = struct.unpack('<II', b[20 + n : 28 + n])
        s.blob = b[28 + n : 28 + n + m]
        N = g['nodes']
        s.name = [x.get('name', '') for x in N]
        s.parent = [-1] * len(N)
        for i, x in enumerate(N):
            for c in x.get('children', []):
                s.parent[c] = i
        s.bones = [s.name[j] for j in g['skins'][0]['joints']]
        s.idx = {s.name[j]: j for j in g['skins'][0]['joints']}
        s.T = np.array([x.get('translation', [0, 0, 0]) for x in N], float)
        s.Q = np.array([x.get('rotation', [0, 0, 0, 1]) for x in N], float)
        s.S = np.array([x.get('scale', [1, 1, 1]) for x in N], float)
        s.anim = {a['name']: a for a in g.get('animations', [])}
        s.order = []
        go = lambda i: (s.order.append(i), [go(c) for c in N[i].get('children', [])])
        [go(r) for r in g['scenes'][g.get('scene', 0)]['nodes']]

    def acc(s, i):
        a = s.g['accessors'][i]
        v = s.g['bufferViews'][a['bufferView']]
        k = {'SCALAR': 1, 'VEC3': 3, 'VEC4': 4}[a['type']]
        assert a['componentType'] == 5126 and not v.get('byteStride')
        return np.frombuffer(s.blob, np.float32, a['count'] * k, v.get('byteOffset', 0) + a.get('byteOffset', 0)).reshape(-1, k)

    def fk(s):
        M = [None] * len(s.name)
        for i in s.order:
            m = np.eye(4)
            m[:3, :3] = R.from_quat(s.Q[i]).as_matrix() * s.S[i]
            m[:3, 3] = s.T[i]
            M[i] = m if s.parent[i] < 0 else M[s.parent[i]] @ m
        return M

    def clip(s, n):
        a = s.anim[n]
        return {
            (s.name[c['target']['node']], c['target']['path']): (
                s.acc(a['samplers'][c['sampler']]['input'])[:, 0],
                s.acc(a['samplers'][c['sampler']]['output']),
            )
            for c in a['channels']
        }


class Track:
    """A clip as it is in a library: local rotations and the pelvis' place, at even times. length: seconds, loop: the last time is the first again."""

    def __init__(s, q, p, t):
        s.q, s.p, s.t = q, p, np.asarray(t, float)

    def cut(s, t):
        L = s.t[-1]
        t = np.asarray(t, float)
        return Track(
            {b: Slerp(s.t, x)(np.clip(t, 0, L)) if len(s.t) > 1 else x[np.zeros(len(t), int)] for b, x in s.q.items()},
            np.stack([np.interp(t, s.t, s.p[:, k]) for k in range(3)], 1),
            t,
        )

    def take(s, idx):
        """Exact subset by keyframe indices without constructing Slerp interpolators."""
        return Track({b: x[idx] for b, x in s.q.items()}, s.p[idx], s.t[idx])


def save(T, p):
    np.savez(p, t=T.t, p=T.p, names=list(T.q), q=np.stack([T.q[b].as_quat() for b in T.q]))


def load(p):
    d = np.load(p)
    return Track({str(b): R.from_quat(x) for b, x in zip(d['names'], d['q'])}, d['p'], d['t'])


_L = {}


def library(k, libs=None):
    d, f = LIB[k]
    p = f'{libs}/{f}' if libs and os.path.exists(f'{libs}/{f}') else SRC + f'{d}/{f}'
    if p not in _L:
        _L[p] = Lib(p)
    return _L[p]


def full(rig, n):
    return next((a for a in (n, n + '_Loop') if a in rig.anim), None)


def read(k, name, libs=None, fps=30.0):
    u = library(k, libs)
    c = u.clip(full(u, name))
    L = max(float(x[0][-1]) for x in c.values())
    n = max(1, int(round(L * fps)))
    t = np.linspace(0, L, n + 1)
    q = {}
    for b in u.bones:
        x = c.get((b, 'rotation'))
        q[b] = at(x[0].astype(float), x[1].astype(float), t) if x is not None else R.from_quat(np.repeat(u.Q[u.idx[b]][None], len(t), 0))
    x = c.get(('pelvis', 'translation'))
    p = np.repeat(u.T[u.idx['pelvis']][None], len(t), 0) if x is None else np.stack([np.interp(t, x[0], x[1][:, j]) for j in range(3)], 1)
    T = Track(q, p, t)
    T.has = {b for b, _ in c}
    return T


def loc(rig, b):
    if hasattr(rig, '_loc'):
        return rig._loc[b]
    return R.from_quat(rig.Q[rig.idx[b]])


def undo(T, rig, mode, pack):
    """The other way round: what must stand in the library so that the game shows T."""
    q = dict(T.q)
    u = library(pack)
    prep(rig)
    up = R.from_matrix(rig.rest_w[rig.name[rig.parent[rig.idx['Head']]]])
    ax = up.inv().apply([1, 0, 0])
    t = T.t
    q['Head'] = R.from_rotvec(ax * np.radians(HEAD_UP)) * q['Head']
    if mode != 'drill':
        for s in ('_l', '_r'):
            q['clavicle' + s] = ease(q['clavicle' + s], loc(rig, 'clavicle' + s), 1 - 1 / (1 - CLAV))
    P = T.p.copy()
    y = rig.T[rig.idx['pelvis']]
    if mode == 'idle':
        q['Head'] = R.from_rotvec(-ax * np.radians(HEAD_UP * IDLE)) * q['Head']
        P[:, 1] = y[1] + (P[:, 1] - y[1]) / (1 - IDLE)
        t = t * 0.55
    if mode == 'sit':
        t = t * 0.6
    if mode in ('idle', 'sit', 'talk'):
        k = {'idle': IDLE, 'sit': SIT, 'talk': TALK}[mode]
        for b in TRUNK + (LEGS if mode == 'idle' else ()):
            q[b] = ease(q[b], loc(rig, b), 1 - 1 / (1 - k))
    return Track(q, P - y + u.T[u.idx['pelvis']], t)


def game(T, rig, mode, pack):
    """mode: idle, sit, talk (seated and talking), plain, drill. rig: the pilot's own file. The time is the game's: idle and sit run slower."""
    u = library(pack)
    t = T.t
    q = dict(T.q)
    if mode in ('idle', 'sit', 'talk'):
        for b in TRUNK:
            q[b] = ease(q[b], loc(rig, b), {'idle': IDLE, 'sit': SIT, 'talk': TALK}[mode])
    M = [None] * len(rig.name)
    up = R.from_matrix(rig.rest_w[rig.name[rig.parent[rig.idx['Head']]]])
    ax = up.inv().apply([1, 0, 0])
    if mode == 'idle':
        q['Head'] = R.from_rotvec(ax * np.radians(HEAD_UP * IDLE)) * q['Head']
        t = t / 0.55
    if mode == 'sit':
        t = t / 0.6
    if mode != 'drill':
        for s in ('_l', '_r'):
            q['clavicle' + s] = ease(q['clavicle' + s], loc(rig, 'clavicle' + s), CLAV)
    q['Head'] = R.from_rotvec(-ax * np.radians(HEAD_UP)) * q['Head']
    pr = u.rest_w[u.name[u.parent[u.idx['pelvis']]]]
    po = u.rest_o[u.name[u.parent[u.idx['pelvis']]]]
    W = T.p @ pr.T + po + (rig.rest_o['pelvis'] - u.rest_o['pelvis'])
    rr = rig.rest_w[rig.name[rig.parent[rig.idx['pelvis']]]]
    ro = rig.rest_o[rig.name[rig.parent[rig.idx['pelvis']]]]
    if mode == 'idle':
        for b in LEGS:
            q[b] = ease(q[b], loc(rig, b), IDLE)
    P = (W - ro) @ rr
    if mode == 'idle':
        P[:, 1] += (rig.T[rig.idx['pelvis']][1] - P[:, 1]) * IDLE  # (the root bone lies down: this is her place front to back)
    return Track(q, P, t)


def prep(rig):
    if not hasattr(rig, 'rest_w'):
        M = rig.fk()
        rig.rest_w = {b: m[:3, :3] / np.linalg.norm(m[:3, :3], axis=0) for b, m in zip(rig.name, M)}
        rig.rest_o = {b: m[:3, 3] for b, m in zip(rig.name, M)}
        rig._loc = {b: R.from_quat(rig.Q[rig.idx[b]]) for b in rig.bones}
        rig._loc_mat = {b: rig._loc[b].as_matrix() for b in rig.bones}
    return rig


_lib = library


def library(k, libs=None):
    return prep(_lib(k, libs))


def over(base, top, bones):
    """An upper body clip over another. Both already as the game shows them, at the same times."""
    return Track({**base.q, **{b: top.q[b] for b in bones if b in top.q}}, base.p, base.t)


def world(T, rig, fig):
    """(frames, bones, 3, 4) in the order of the figure's bones."""
    n = len(T.t)
    G = np.zeros((n, fig.n, 3, 4))
    prep(rig)
    loc_mat = rig._loc_mat
    for i, b in enumerate(fig.names):
        l = T.q[b].as_matrix() if b in T.q and not isfin(b) else loc_mat[b]
        p = fig.parent[i]
        if p < 0:
            m = rig.parent[rig.idx[b]]
            A = (
                np.c_[rig.rest_w[rig.name[m]], rig.rest_o[rig.name[m]]][None].repeat(n, 0)
                if m >= 0
                else np.repeat(np.eye(4)[None, :3], n, 0)
            )
        else:
            A = G[:, p]
        G[:, i, :, :3] = A[:, :, :3] @ l
        if b == 'pelvis':
            G[:, i, :, 3] = np.einsum('nij,nj->ni', A[:, :, :3], T.p) + A[:, :, 3]
        else:
            G[:, i, :, 3] = A[:, :, :3] @ rig.T[rig.idx[b]] + A[:, :, 3]
    return G


def takes(dump):
    """(entry, (frames, bones, 3, 4)) of every take in a dump of clip_run.py. The bones are in the order of e['bones'], which is the engine's, not the file's."""
    B = np.fromfile(dump + '.bin', np.float32).reshape(-1, 3, 4).astype(float)
    for e in json.load(open(dump + '.json')):
        n = len(e['bones'])
        yield e, B[e['start'] : e['start'] + e['frames'] * n].reshape(-1, n, 3, 4)


# a case of config/clip_cases.json: which clip, in which mode, over what
def case(c):
    """[(pack, clip, mode, bones or None)], the lowest first"""
    k = c['kind']
    base = (
        ('ual', 'Sitting_Talking' if c.get('talk') else 'Sitting_Idle', 'talk' if c.get('talk') else 'sit')
        if c.get('sit')
        else (
            'ual',
            'Jog_Fwd' if c.get('move', 0) > 0.62 else 'Walk' if c.get('move', 0) > 0.05 else 'Idle_Talking' if c.get('talk') else 'Idle',
            'idle' if not c.get('move') and not c.get('talk') else 'plain',
        )
    )
    if k == 'state':
        return [(*base, None)]
    if k in ('clip', 'over'):
        n = c.get('clip') or c['up']
        p, n = n.split('/') if '/' in n else ('ual', n)
        return [(p, n, 'plain', None)] if k == 'clip' else [(*base, None), (p, n, 'plain', UPPER)]
    if k == 'drill':
        return [('drill', c['pose'].capitalize(), 'drill', None)]
    if k == 'hold':
        cig = c['thing'] in ('cig', 'cigar')
        n = ('Smoke_Drag' if c.get('go') else 'Smoke_Rest') if cig else ('Sip_R' if c.get('go') else 'Hold_R')
        return [(*base, None), ('smoke' if cig else 'hand', n, 'plain', tuple(b for b in UPPER if b.endswith('_r')))]
    return [(*base, None)] if k == 'salute' else None


def show(c, rig, body, libs=None, phase=0.0, tracks=None, times=None):
    """The case as the game shows it on this pilot. tracks {(pack, clip): Track} stand in for the library's."""
    get = lambda p, n: (tracks or {}).get((p, n)) or read(p, n, libs)
    L = [(p, n + ('_' + body[0] if n == 'Sip_R' else ''), m, b) for p, n, m, b in case(c)]
    G = [game(get(p, n), rig, m, p) for p, n, m, _ in L]
    top = G[-1]
    t = top.t if times is None else np.asarray(times, float)
    wrap = lambda T, t: T.cut(np.mod(t, T.t[-1]) if T.t[-1] > 0 else t * 0)
    out = wrap(G[0], t + (phase if len(G) > 1 else 0)) if times is not None or len(G) > 1 else G[0]
    for g, (_, _, _, b) in zip(G[1:], L[1:]):
        out = over(out, wrap(g, t) if times is not None else g, b)
    return out


if __name__ == '__main__':
    from tools.clip_body import Figure
    from tools.clipcheck import GLB

    k = dict(a.split('=', 1) for a in sys.argv[2:])
    T = list(takes(sys.argv[1]))
    C = {c['id']: c for g in json.load(open(ROOT + '/config/clip_cases.json')).values() for c in g}
    for m in ('female_casual', 'male_uniform'):
        f = Figure(f'{ROOT}/out/{GLB[m]}.glb')
        for e, g in T:
            if e['model'] != m or case(C[e['case']]) is None or C[e['case']]['kind'] == 'salute':
                continue
            w = world(show(C[e['case']], prep(f.r), m, k.get('libs'), times=e['times'][: e['frames']]), f.r, f)
            g = g[:, [e['bones'].index(b) for b in f.names]]
            d = np.linalg.norm(w[..., 3] - g[..., 3], axis=2) * 1000
            d[:, [isfin(b) for b in f.names]] = 0
            o = d.max(0).argsort()[::-1][:4]
            a = np.degrees(R.from_matrix((np.swapaxes(w[..., :3], 2, 3) @ g[..., :3]).reshape(-1, 3, 3)).magnitude()).reshape(d.shape)
            a[:, [isfin(b) for b in f.names]] = 0
            i, j = np.unravel_index(a.argmax(), a.shape)
            print(
                '%-14s %-14s' % (m, e['case']),
                ', '.join('%s %.1f mm' % (f.names[k], d[:, k].max()) for k in o),
                '| turn %.1f deg %s %.2f s' % (a.max(), f.names[j], e['times'][i]),
            )
