"""Makes the clips for the pilots' own bodies: config/clips.json says where each comes from (a Mixamo clip or the game's own) and what it has to keep; here it is fitted to every body that plays it.
clip_fit.py OUT [clips=ual/Walk,ual2/Idle_Rail] [libs=DIR]      writes OUT/<pack>_<clip>.npz (what goes into the library) and says how far it had to go
The steps, the same for all clips: the source on the game's skeleton; the upper arms no further back than a shoulder goes, the collarbones carrying a share; the hands, forearms and upper arms pushed out of every body
and out of each other; wrists and elbows sharing a twist with the bone above; the soles on the floor, planted feet standing still at the speed of the game."""

import sys, os, glob, json, traceback, numpy as np

sys.path.insert(0, __file__.rsplit('/', 2)[0])
from tools.clip_body import Figure, Wall, inside, part, rim
from tools.clip_pose import *
from tools.rig import between, rotpart
from tools.arm_keys import arm

GLB = {
    'female_casual': 'female_casual_bob',
    'female_hardsuit': 'female_hardsuit_bob',
    'female_uniform': 'female_uniform_bob',
    'male_casual': 'male_casual_crewcut',
    'male_hardsuit': 'male_hardsuit_crewcut',
    'male_uniform': 'male_uniform_crewcut',
}
MAP = {'pelvis': 'Hips', 'spine_01': 'Spine', 'spine_02': 'Spine1', 'spine_03': 'Spine2', 'neck_01': 'Neck', 'Head': 'Head'}
for s, S in (('_l', 'Left'), ('_r', 'Right')):
    for b, m in (
        ('clavicle', 'Shoulder'),
        ('upperarm', 'Arm'),
        ('lowerarm', 'ForeArm'),
        ('hand', 'Hand'),
        ('thigh', 'UpLeg'),
        ('calf', 'Leg'),
        ('foot', 'Foot'),
        ('ball', 'ToeBase'),
    ):
        MAP[b + s] = S + m
NEXT = {
    'upperarm': ('lowerarm', 'ForeArm'),
    'lowerarm': ('hand', 'Hand'),
    'hand': ('middle_01', 'HandMiddle1'),
    'thigh': ('calf', 'Leg'),
    'calf': ('foot', 'Foot'),
}
CASES = [c for g in json.load(open(ROOT + '/config/clip_cases.json')).values() for c in g]
from tools.gltfrig import VANILLA

VAN = prep(
    Lib(VANILLA + 'apose_web_rigged.glb')
)  # the game's own pilot: a clip is set on its shoulders, so that every model in the game can wear it
_F = {}


def fig(m):
    if m not in _F:
        f = _F[m] = Figure(f'{ROOT}/work/fit/{GLB[m]}.glb')
        prep(f.r)
        f.head = f.F[np.isin(f.top, ('Head', 'neck'))[f.F].all(1)]
        f.probe, f.arm = {}, {}
        free = np.zeros(len(f.V), bool)
        for s in SIDES:
            free |= (f.side == s) & (
                np.isin(f.top, ('hand', 'lowerarm'))
                | (f.top == 'upperarm') & (np.linalg.norm(f.V - f.rest[f.col['upperarm' + s], :3, 3], axis=1) > 0.12)
            )
        f.wall = f.F[~free[f.F].any(1)]  # the body with the stumps of the arms: no hole at the armpit
        for s in SIDES:
            o = f.rest[f.col['upperarm' + s], :3, 3]
            arm = (f.side == s) & (np.isin(f.top, ('hand', 'lowerarm')) | (f.top == 'upperarm') & (np.linalg.norm(f.V - o, axis=1) > 0.13))
            i = np.flatnonzero(arm)
            i = i[::3]
            e = np.linalg.norm(f.V[i] - o, axis=1)
            up = f.top[i] == 'upperarm'
            soft_ = np.where(up, 0.018 * np.clip(1 - (e - 0.13) / 0.12, 0, 1), 0)  # (near the armpit two soft surfaces press on each other)
            d = np.maximum(Wall(f.V, f.wall, rim(f.wall) | (f.top[f.wall] == 'upperarm').any(1))(f.V[i])[0], 0)
            f.probe[s] = (i, d + soft_, up)
            f.arm[s] = f.F[((f.side == s) & np.isin(f.top, ('hand', 'lowerarm', 'upperarm')))[f.F].all(1)]
        f.w_i, x = np.unique(f.wall, return_inverse=True)
        f.w_f = x.reshape(-1, 3)
        f.w_r = rim(f.w_f) | (f.top[f.wall] == 'upperarm').any(1)  # (the stumps move with the arms and only close the hole)
        f.a_r = {}
        f.a_i, f.a_f = {}, {}
        for s in SIDES:
            f.a_i[s], x = np.unique(f.arm[s], return_inverse=True)
            f.a_f[s] = x.reshape(-1, 3)
            f.a_r[s] = rim(f.a_f[s])
        c = f.col
        own = lambda s, *k: f.W[:, [c[b] for b in f.names if part(b) in k and b.endswith(s)]].sum(1)
        f.share = {s: np.stack([own(s, 'upperarm', 'lowerarm', 'hand'), own(s, 'lowerarm', 'hand'), own(s, 'hand')], 1) for s in SIDES}
    return _F[m]


SIDES = ('_l', '_r')
JO = ('upperarm', 'lowerarm', 'hand')


# ---------------------------------------------------------------- the source
def mixamo(o, rig):
    """A Mixamo clip as a pilot should show it: turns of the bones carried over from its rest pose, the pelvis' travel by leg length. The result stands for the final pose; undo() takes the game's changes off."""
    d = np.load(f'{ROOT}/work/mixamo/{o["mixamo"]}.npz')
    n = list(d['names'])
    I = n.index
    M = d['M']
    r0 = d['rest']
    fps = float(d['fps'])
    a, b = o.get('part', [0, (len(M) - 1) / fps])
    M = M[int(round(a * fps)) : int(round(b * fps)) + 1]
    F = len(M)
    names = rig.bones
    par = {b: rig.name[rig.parent[rig.idx[b]]] for b in names}
    RW, RO = rig.rest_w, rig.rest_o
    u = library('ual')  # (the limbs by the library's own skeleton: the pilots' arms stand a little further out, and that is wanted)
    rp = lambda A: A[..., :3, :3] / np.linalg.norm(A[..., :3, :3], axis=-2, keepdims=True)
    D = np.einsum('fbij,bkj->fbik', rp(M), rp(r0))
    W = {}
    if o.get('mirror'):
        X = np.diag([-1.0, 1, 1])
    for b in names:
        if b == 'root' or b not in MAP:
            continue
        base, side = b[:-2], b[-2:]
        g = RW[b]
        mb = b
        if o.get('mirror') and side in SIDES:
            mb = base + ('_r' if side == '_l' else '_l')
        m = I(MAP[mb])
        if base in NEXT and side in SIDES:
            t, mt = NEXT[base]
            S = MAP[mb][:4] if MAP[mb].startswith('Left') else 'Right'
            v = r0[I(S + mt)][:3, 3] - r0[m][:3, 3]
            v = v * [-1, 1, 1] if o.get('mirror') else v
            g = between(u.rest_o[t + side] - u.rest_o[b], v) @ u.rest_w[b]
        W[b] = (X @ D[:, m] @ X if o.get('mirror') else D[:, m]) @ g
    h = I('Hips')
    P = (M[:, h, :3, 3] - r0[h][:3, 3]) * (RO['thigh_l'][1] - RO['foot_l'][1]) / (r0[I('LeftUpLeg')][1, 3] - r0[I('LeftFoot')][1, 3])
    P = P * [-1, 1, 1] if o.get('mirror') else P
    t = np.arange(F)
    if not o.get('travel'):
        P[:, [0, 2]] -= t[:, None] / max(F - 1, 1) * (P[-1] - P[0])[[0, 2]] if o.get('loop', True) else 0
    if o.get('centre', True):
        P[:, [0, 2]] -= P[:, [0, 2]].mean(0)
    turn = o.get('yaw', 0)
    if turn == 'front':
        x = (W['pelvis'] @ RW['pelvis'].T + W['spine_03'] @ RW['spine_03'].T)[:, :, 2].mean(0)
        turn = -np.degrees(np.arctan2(x[0], x[2]))
    yaw = R.from_rotvec([0, turn, 0], degrees=True).as_matrix()
    W = {b: yaw @ m for b, m in W.items()}
    P = P @ yaw.T
    if o.get('head_pitch') is not None:
        E = R.from_matrix(W['Head'] @ RW['Head'].T).as_rotvec(degrees=True)[:, 0].mean()
        W['Head'] = R.from_rotvec([o['head_pitch'] - E, 0, 0], degrees=True).as_matrix() @ W['Head']
    if o.get('chest'):
        W['spine_03'] = R.from_rotvec([o['chest'], 0, 0], degrees=True).as_matrix() @ W['spine_03']
    if o.get(
        'upright'
    ):  # the trunk's mean lean taken out: the game shows this clip with the trunk half way to rest in the base and as it is in the field, and the hands have to lie on the thighs in both
        up = o['upright']
        pa = W['pelvis']
        old = {b: W[b] for b in ('pelvis', 'spine_01', 'spine_02', 'spine_03') if b in W}
        for b, q in (('spine_01', 'pelvis'), ('spine_02', 'spine_01'), ('spine_03', 'spine_02')):
            l = R.from_matrix(np.swapaxes(old[q], 1, 2) @ old[b])
            r = R.from_matrix(RW[q].T @ RW[b])
            e = (r.inv() * l).as_rotvec()
            W[b] = pa @ (r * R.from_rotvec(e - e.mean(0) * up)).as_matrix()
            pa = W[b]
    if o.get('trunk'):
        lean = R.from_rotvec([o['trunk'], 0, 0], degrees=True).as_matrix()
        W.update(
            {b: lean @ m for b, m in W.items() if b in TRUNK and b != 'pelvis' or b[:-2] in ('clavicle', 'upperarm', 'lowerarm', 'hand')}
        )
    for s in SIDES:
        b = 'clavicle' + s
        r = R.from_matrix(RW['spine_03'].T @ RW[b])
        e = (r.inv() * R.from_matrix(np.transpose(W['spine_03'], (0, 2, 1)) @ W[b])).as_rotvec()
        W[b] = (
            W['spine_03'] @ (r * R.from_rotvec((e - e.mean(0)) * 0.4)).as_matrix()
        )  # (Mixamo measures the shoulder from an arm held level: only its movement is taken)
    q = {}
    for b in names:
        q[b] = (
            R.from_matrix(np.transpose(W[par[b]], (0, 2, 1)) @ W[b])
            if b in W and par[b] in W
            else R.from_matrix(np.swapaxes(np.repeat(RW[par[b]][None], F, 0), 1, 2) @ W[b])
            if b in W
            else loc(rig, b) * R.identity(F)
        )
    pr, po = RW[par['pelvis']], RO[par['pelvis']]
    return Track(q, (P + RO['pelvis'] - po) @ pr, t / fps / o.get('speed', 1.0))


def resample(T, L, loop, blend=0.0):
    """Keys at the 30ths of a second, as the game's import takes them, and one at the end. A loop that does not close is closed over `blend` seconds."""
    k = T.t[-1] / L
    t = np.append(np.arange(0, L - 1e-4, 1 / 30), L)
    X = T.cut(t * k)
    X.t = t
    if loop and blend:
        n = len(t)
        w = np.clip((t - (L - blend)) / blend, 0, 1)
        w = w * w * (3 - 2 * w)
        pre = t - L  # the end goes over into what comes before the start: here the start itself, held
        for b, q in X.q.items():
            X.q[b] = q * R.from_rotvec((q.inv() * q[np.zeros(n, int)]).as_rotvec() * w[:, None])
        X.p = X.p + (X.p[0] - X.p) * w[:, None]
    return X


def even(T, w, loop):
    """Takes the small jerks out of a clip: every bone's turn averaged over its neighbours in time, `w` frames wide (trunk, arms, legs)."""
    X = Track(dict(T.q), T.p, T.t)
    k = lambda b: w[0] if b in TRUNK else w[1] if b in ARMS else w[2]
    for b, q in T.q.items():
        if not isfin(b) and b != 'root' and k(b):
            m = q[:1]
            X.q[b] = m * R.from_rotvec(smooth((m.inv() * q).as_rotvec(), k(b), loop))
    X.p = smooth(T.p, w[0], loop)
    return X


def begin(T, one, f, rest):
    """A loop turned round so that it starts where the pilot stands most like `rest`, the idle: the game lays the first frame of a clip over the one before within 0.2 s."""
    c = [f.col[b + s] for b in ('calf', 'foot', 'ball', 'lowerarm', 'hand') for s in SIDES] + [f.col['Head']]
    G = gmat(one(T), f)[:-1][:, c][..., 3]
    d = np.linalg.norm(G - gmat(rest, f)[0][c][..., 3], axis=2)
    d = d.mean(1) + 0.5 * d.max(1)
    i = int(d.argmin())
    turn = np.r_[np.arange(i, len(T.t) - 1), np.arange(0, i + 1)]
    X = Track({b: q[turn] for b, q in T.q.items()}, T.p[turn], T.t)
    X.log = 'starts at frame %d of %d, %.1f cm from the idle instead of %.1f' % (i, len(T.t) - 1, 100 * d[i], 100 * d[0])
    return X


# ---------------------------------------------------------------- arms: anatomy
soft = lambda a, free, most: np.where(
    np.abs(a) <= free, a, np.sign(a) * (free + (most - free) * np.tanh((np.abs(a) - free) / (most - free)))
)


def gmat(T, f):
    return world(T, f.r, f)


def shoulders(T, f, o):
    """The upper arm at most BACK degrees behind the chest; the collarbone follows a quarter of a large swing. Forearm and hand keep their turn against the upper arm, so the elbow and the hand come forward with it."""
    G = gmat(T, f)
    c = f.col
    C = G[:, c['spine_03'], :, :3] @ f.r.rest_w['spine_03'].T
    T = Track(dict(T.q), T.p.copy(), T.t)
    most = o.get('back', 42.0)
    free = 26.0
    for s in SIDES:
        d = np.einsum('nji,nj->ni', C, unit(G[:, c['lowerarm' + s], :, 3] - G[:, c['upperarm' + s], :, 3]))
        a = np.degrees(np.arctan2(-d[:, 2], -d[:, 1]))
        level = np.hypot(d[:, 1], d[:, 2])  # an arm held level sideways has no angle
        want = np.where(a > 0, soft(a, free, most), a)
        turn = (want - a) * np.clip((level - 0.25) / 0.35, 0, 1)
        Y = C @ np.array([0, 1.0, 0])
        X = C @ np.array([1.0, 0, 0])
        sg = 1 if s == '_l' else -1
        sw = np.clip(np.abs(want) - 15, 0, None) * np.sign(want) * 0.25 * np.clip((level - 0.25) / 0.35, 0, 1)
        clav = R.from_rotvec(Y * np.radians(sw * sg)[:, None])  # back: the shoulder goes back
        new_c = clav * R.from_matrix(G[:, c['clavicle' + s], :, :3])
        up = R.from_rotvec(X * np.radians(turn)[:, None]) * R.from_matrix(G[:, c['upperarm' + s], :, :3])
        T.q['clavicle' + s] = R.from_matrix(np.transpose(G[:, c['spine_03'], :, :3], (0, 2, 1))) * new_c
        T.q['upperarm' + s] = new_c.inv() * up
    return T


unit = lambda v: v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


def twist(q, ax=np.array([0, 1.0, 0])):
    v = q.as_quat()
    p = v[:, :3] @ ax
    t = np.degrees(2 * np.arctan2(p, v[:, 3]))
    return (t + 180) % 360 - 180


ROLL = (
    50.0  # how far an upper arm may turn round its own axis against the collarbone; from about 60 the shoulder pinches like a sweet wrapper
)


def roll(rig, b, child, q):
    x = rig.T[rig.idx[child]]
    return np.degrees(np.unwrap(np.radians(twist(loc(rig, b).inv() * q, x / np.linalg.norm(x)))))


def hang(T, f, sides, bend=3.0, off=0.035):
    """Arms that hang as at attention: straight down from the shoulder with the elbow nearly straight, the hand beside the hip on the trouser seam, the palm to the thigh; forearm and hand share that turn."""
    G = gmat(T, f)
    c = f.col
    T = Track(dict(T.q), T.p, T.t)
    n = len(T.t)
    O = f.r.rest_o
    V = f.V[np.unique(f.trunk)]
    L = lambda b: loc(f.r, b)
    for s in sides:
        sg = 1.0 if s == '_l' else -1.0
        chest = R.from_matrix(G[:, c['spine_03'], :, :3])
        cl = chest * L('clavicle' + s)
        T.q['clavicle' + s] = L('clavicle' + s) * R.identity(n)
        G2 = gmat(T, f)
        S = G2[:, c['upperarm' + s], :, 3]
        a, b = O['lowerarm' + s] - O['upperarm' + s], O['hand' + s] - O['lowerarm' + s]
        reach = np.linalg.norm(a) + np.linalg.norm(b)
        hip = G2[:, c['pelvis'], :, 3] - O['pelvis']
        y = (S[:, 1] - reach * 0.98 - hip[:, 1]).mean()
        at = V[np.abs(V[:, 1] - y) < 0.03]
        wide = np.abs(at[:, 0]).max()
        seam = (at[:, 2].min() + at[:, 2].max()) / 2
        to = hip + np.array([sg * (wide + off), y, seam]) - S
        d = unit(to)
        out = np.repeat([[sg, 0, 0]], n, 0)
        out = unit(out - d * (out * d).sum(1, keepdims=True))
        fwd = np.cross(d, out) * sg
        fwd *= np.sign(fwd[:, 2:3])
        up0 = cl * L('upperarm' + s)
        swing = lambda q, v, w: (
            (lambda x, k: R.from_rotvec(unit(x) * np.arctan2(np.linalg.norm(x, axis=1), k)[:, None]))(
                np.cross(q.apply(v), w), (q.apply(v) * w).sum(1)
            )
            * q
        )
        th = np.radians(bend) / 2
        ua = d * np.cos(th) - fwd * np.sin(th)
        la = d * np.cos(th) + fwd * np.sin(th)
        up = swing(up0, f.r.T[f.r.idx['lowerarm' + s]], ua)
        lo = swing(up * L('lowerarm' + s), f.r.T[f.r.idx['hand' + s]], la)
        ha = lo * L('hand' + s)
        w = f.r.rest_w['hand' + s].T
        p = np.cross(w @ (O['index_01' + s] - O['hand' + s]), w @ (O['pinky_01' + s] - O['hand' + s])) * sg
        p = p * np.sign((f.r.rest_w['hand' + s] @ p) @ np.array([-sg, -1.0, 0]))
        q = unit(ha.apply(p))
        q = unit(q - la * (q * la).sum(1, keepdims=True))
        g = -out
        g = unit(g - la * (g * la).sum(1, keepdims=True))
        t = np.arctan2((np.cross(q, g) * la).sum(1), (q * g).sum(1))
        lo = R.from_rotvec(la * (t * 0.5)[:, None]) * lo
        ha = R.from_rotvec(la * t[:, None]) * ha
        T.q['upperarm' + s] = cl.inv() * up
        T.q['lowerarm' + s] = up.inv() * lo
        T.q['hand' + s] = lo.inv() * ha
        T.log = 'palm turned %.0f deg' % np.degrees(t.mean())
    return T


def rolls(figs, s, q):
    return np.stack([roll(g.r, 'upperarm' + s, 'lowerarm' + s, q) for g in figs])


def swivel(T, f, sides, figs):
    """An upper arm turned too far round its own axis: the elbow goes round the line from shoulder to wrist until it is not. The hand stays where it is. What is left with an elbow bent tight is turned back; the hand gives way by some 3 cm, or push() brings it back to what it touches."""
    T = Track(dict(T.q), T.p, T.t)
    G = gmat(T, f)
    c = f.col
    done = []
    for s in sides:
        cl, up, lo, ha = (R.from_matrix(G[:, c[b + s], :, :3]) for b in ('clavicle', 'upperarm', 'lowerarm', 'hand'))
        ax = unit(G[:, c['hand' + s], :, 3] - G[:, c['upperarm' + s], :, 3])
        q = lambda a: cl.inv() * (R.from_rotvec(ax * np.radians(a)) * up)
        A = np.arange(-70, 71, 2.0)
        worst = np.array([np.abs(rolls(figs, s, q(a))).max() for a in A])
        over = np.maximum(0, worst - ROLL) + 0.15 * np.abs(A)
        a = A[int(np.argmin(over))]
        if not a or worst[35] <= ROLL + 5:
            a = 0.0
        x = rolls(figs, s, q(a))
        x = x[np.abs(x).max(1).argmax()]
        back = np.sign(x) * np.maximum(0, np.abs(x) - ROLL - 6)
        if np.abs(back).max() > 1:
            k = f.r.T[f.r.idx['lowerarm' + s]]
            T.q['upperarm' + s] = q(a) * R.from_rotvec(-np.radians(back)[:, None] * k / np.linalg.norm(k))
            T.q['lowerarm' + s] = up.inv() * lo
            done.append('%s turned back %.0f deg' % (s[1:], np.abs(back).max()))
            continue
        if a:
            g = R.from_rotvec(ax * np.radians(a))
            T.q['upperarm' + s] = q(a)
            T.q['lowerarm' + s] = up.inv() * lo
            T.q['hand' + s] = (g * lo).inv() * ha
            done.append('%s %+d deg' % (s[1:], a))
    T.log = 'elbow round the arm: ' + ', '.join(done) if done else ''
    return T


def share(T, f, o, figs):
    """A twist of the hand above 25 degrees goes half into the forearm; one of the forearm above 30 goes three quarters into the upper arm, as far as that has room (ROLL). The bones' directions and the hand in the world stay."""
    T = Track(dict(T.q), T.p, T.t)
    Y = np.array([0, 1.0, 0])
    for s in SIDES:
        for ch, pa, free, k in (('hand', 'lowerarm', 25.0, 0.5), ('lowerarm', 'upperarm', 30.0, 0.75)):
            r0 = R.from_matrix(f.r.rest_w[pa + s].T @ f.r.rest_w[ch + s])
            rel = T.q[ch + s] * r0.inv()
            t = np.degrees(np.unwrap(np.radians(twist(rel))))
            m = np.sign(t) * np.clip(np.abs(t) - free, 0, None) * k
            if pa == 'upperarm':  # as much of it as keeps every outfit under the limit
                top = lambda k: np.abs(rolls(figs, s, T.q[pa + s] * R.from_rotvec(Y * np.radians(m * k)[:, None]))).max()
                m = m * next((k for k in np.arange(1, 0, -0.05) if top(k) <= max(ROLL + 6, top(0))), 0)
            g = R.from_rotvec(Y * np.radians(m)[:, None])
            T.q[pa + s] = T.q[pa + s] * g
            T.q[ch + s] = g.inv() * T.q[ch + s]
    return T


# ---------------------------------------------------------------- arms: out of the body
def push(T, ctx, o, loop, sides=SIDES, rounds=18):
    """Turns of the arm bones, the same for every body, that bring the arms out. ctx: [(figure, function T -> final pose)]. Gauss-Newton over all frames at once: depth against distance from the source, smooth in time."""
    n = len(T.t)
    m = n - 1 if loop else n
    stride = max(1, int(np.ceil(m / np.clip(8 * T.t[-1], 40, 90))))
    K = np.arange(0, m, stride)
    nk = len(K)
    S = len(sides)
    D = 9 * S
    gap = o.get('margin', 0.006)
    T = Track(dict(T.q), T.p, T.t)
    base = {b + s: T.q[b + s] for b in JO for s in sides}
    dev = {b + s: np.zeros((nk, 3)) for b in JO for s in sides}
    wk = o.get('keep', 12.0)
    wt = o.get('hold', 1.6)
    lam = np.array([2.2] * 3 + [3.0] * 3 + [2.6] * 3)
    sm = 14.0 * 30 / stride / 30
    log = []

    def spread(b):  # the corrections at the knots, over all frames
        x = dev[b]
        tk = K.astype(float)
        t = np.arange(n, dtype=float)
        if loop:
            tk = np.append(tk, m)
            x = np.r_[x, x[:1]]
        from scipy.interpolate import CubicSpline

        return R.from_rotvec(
            CubicSpline(tk, x, axis=0, bc_type='periodic' if loop else 'natural')(np.minimum(t, tk[-1]))
            if len(tk) > 2
            else np.repeat(x[:1], n, 0)
        )

    best_ = None
    ref = None
    walls = {}
    where = None
    touch = [[(b, h, f.r.rest_w[h].T @ np.asarray(x, float)) for b, h, x in o.get('touch', [])] for f, _ in ctx]
    for it in range(rounds):
        N = np.zeros((nk * D, nk * D))
        g = np.zeros(nk * D)
        worst = off = loose = 0
        for ci, (f, fin) in enumerate(ctx):
            G = gmat(fin(T.cut(T.t[K]) if n > 1 else T), f)
            c = f.col
            if it == 0:
                if ref is None:
                    ref = []
                ref.append({s: G[:, c['hand' + s], :, 3].copy() for s in sides})
            X_ = T.cut(T.t[K]) if n > 1 else T
            turn = [
                (
                    si * 9 + 3 * b,
                    most,
                    np.radians(roll(f.r, bn + s, ch + s, X_.q[bn + s])),
                    X_.q[bn + s].apply(unit(f.r.T[f.r.idx[ch + s]])),
                )
                for si, s in enumerate(sides)
                for b, (bn, ch, most) in enumerate((('upperarm', 'lowerarm', ROLL + 3), ('lowerarm', 'hand', 65.0)))
            ]
            for k in range(nk):
                B = np.einsum('nij,njk->nik', G[k], f.inv)
                A = []
                r = []
                if (ci, k) not in walls:
                    walls[ci, k] = Wall(f.part(B, f.w_i), f.w_f, f.w_r)
                near = np.linalg.norm(G[k, c['hand_l'], :, 3] - G[k, c['hand_r'], :, 3]) < 0.42
                arms = {s: Wall(f.part(B, f.a_i[s]), f.a_f[s], f.a_r[s]) for s in SIDES} if near else {}
                for si, s in enumerate(sides):
                    i, d0, up = f.probe[s]
                    q = f.part(B, i)
                    best = np.full(len(i), -9.0)
                    nn = np.zeros((len(i), 3))
                    hp = G[k, c['hand' + s], :, 3]
                    ax = G[k, c['pelvis'], :, 3]
                    top = G[k, c['spine_03'], :, 3]
                    ax = ax + (top - ax) * np.clip((hp - ax) @ (top - ax) / ((top - ax) @ (top - ax)), 0, 1)
                    fw = G[k, c['spine_03'], :, :3] @ f.r.rest_w['spine_03'].T
                    away = unit(
                        (hp - ax) * [1, 0, 1] + 0.02 * (fw @ np.array([1.0 if s == '_l' else -1, 0, 1.0]))
                    )  # a hand deep inside goes out the way it lies from the spine, all of it together
                    for wn, (wall, lim) in enumerate(
                        ((walls[ci, k], d0), *(((arms['_r' if s == '_l' else '_l'], 0 * d0),) if near else ()))
                    ):
                        d, cp = wall(q)
                        e = d - lim * 1.05
                        v = np.where((d > 0)[:, None], cp - q, q - cp)
                        v = unit(v)
                        u = (e > best) & (d < np.where(up, 0.07, 0.14))
                        x = G[k, c['spine_03'], :, :3] @ f.r.rest_w['spine_03'].T @ np.array([1.0 if s == '_l' else -1.0, 0, 0])
                        v = np.where((up & (v @ x < 0.5))[:, None], unit(v * 0.3 + x), v)  # an upper arm goes out sideways
                        if wn == 0:
                            v = np.where((~up & (d > 0.02) & (v @ away < 0.6))[:, None], unit(v * 0.3 + away), v)
                        best[u] = e[u]
                        nn[u] = v[u]
                    gp = np.where(up, -0.003, gap)
                    j = np.flatnonzero(best > -gp)
                    z = best.argmax()
                    where = (best[z], f.topb[i[z]], [round(float(v), 2) for v in f.V[i[z]]], float(T.t[K[k]])) if best[z] > worst else where
                    worst = max(worst, best.max())
                    if o.get('rest') and fin.main:  # hands that lie on the body: their nearest places down to it
                        h = np.flatnonzero(~up & (f.top[i] == 'hand') & (best > -0.2))
                        h = h[np.argsort(-best[h])[:6]]
                        if len(h) and best[h[0]] < -0.002:
                            J = np.zeros((len(h), D))
                            w = f.share[s][i[h]]
                            [
                                J.__setitem__(
                                    (slice(None), slice(si * 9 + b * 3, si * 9 + b * 3 + 3)),
                                    (np.cross(q[h] - G[k, c[bn + s], :, 3], nn[h]) @ G[k, f.parent[c[bn + s]], :, :3]) * w[:, b : b + 1],
                                )
                                for b, bn in enumerate(JO)
                            ]
                            A.append(J * 40)
                            r.append((best[h] + 0.001) * 40)
                            loose = max(loose, -best[h[0]])
                    if len(j) > 60:
                        j = j[np.argsort(-best[j])[:60]]
                    if len(j):
                        J = np.zeros((len(j), D))
                        w = f.share[s][i[j]]
                        for b, (bn) in enumerate(JO):
                            o_ = G[k, c[bn + s], :, 3]
                            Gp = G[k, f.parent[c[bn + s]], :, :3]
                            J[:, si * 9 + b * 3 : si * 9 + b * 3 + 3] = (np.cross(q[j] - o_, nn[j]) @ Gp) * w[:, b : b + 1]
                        w = 220 / np.sqrt(max(len(j), 8) / 8) * np.clip(np.linalg.norm(J, axis=1) / 0.10, 0, 1) ** 2
                        A.append(J * w[:, None])
                        r.append((best[j] + gp[j]) * w)  # (a point that a turn cannot take that way does not ask for a big one)
                    hp = G[k, c['hand' + s], :, 3]
                    J = np.zeros((3, D))
                    for b, bn in enumerate(JO[:2]):
                        Gp = G[k, f.parent[c[bn + s]], :, :3]
                        J[:, si * 9 + b * 3 : si * 9 + b * 3 + 3] = np.stack([np.cross(a, hp - G[k, c[bn + s], :, 3]) for a in Gp.T], 1)
                    A.append(J * wk)
                    r.append((ref[ci][s][k] - hp) * wk)
                for at, most, a_, x in turn:  # an upper arm or a forearm near its limit does not turn on
                    e = abs(a_[k]) - np.radians(most)
                    if e > 0:
                        J = np.zeros((1, D))
                        J[0, at : at + 3] = x[k] * np.sign(a_[k])
                        A.append(J * 60)
                        r.append(np.array([-e * 60]))
                for bone, base_, at_ in touch[ci]:  # a hand that has to stay on something: the brow, the ear
                    s = bone[-2:]
                    si = sides.index(s)
                    qp = G[k, c[bone], :, 3]
                    B0 = G[k, c[base_]]
                    tq = B0[:, :3] @ at_ + B0[:, 3]
                    J = np.zeros((3, D))
                    for b, bn in enumerate(JO[:2] + JO[2:] * (not bone.startswith('hand'))):
                        Gp = G[k, f.parent[c[bn + s]], :, :3]
                        J[:, si * 9 + b * 3 : si * 9 + b * 3 + 3] = np.stack([np.cross(a, qp - G[k, c[bn + s], :, 3]) for a in Gp.T], 1)
                    A.append(J * 90)
                    r.append((tq - qp) * 90)
                    off = max(off, np.linalg.norm(tq - qp))
                A = np.concatenate(A)
                r = np.concatenate(r)
                q = slice(k * D, k * D + D)
                N[q, q] += A.T @ A
                g[q] += A.T @ r
        nc = len(ctx)
        for k in range(nk):
            x = np.concatenate([dev[b + s][k] for s in sides for b in JO])
            L = np.tile(lam, S) ** 2 * nc * 0.6
            q = np.arange(k * D, k * D + D)
            N[q, q] += L
            g[q] -= L * x
            nb = [(k - 1) % nk, k, (k + 1) % nk] if loop else [k - 1, k, k + 1]
            if (loop and nk > 3) or (0 < k < nk - 1):
                y = [np.concatenate([dev[b + s][z] for s in sides for b in JO]) for z in nb]
                w = sm * sm * nc * 0.6
                e = y[0] - 2 * y[1] + y[2]
                for a, za in zip((1, -2, 1), nb):
                    ia = np.arange(za * D, za * D + D)
                    g[ia] -= w * a * e
                    for b_, zb in zip((1, -2, 1), nb):
                        N[ia, np.arange(zb * D, zb * D + D)] += w * a * b_
        x = np.linalg.solve(N + np.eye(nk * D) * 0.05 * nc, g).reshape(nk, D)
        x *= np.minimum(1, 0.25 / (np.abs(x).max() + 1e-9))
        log.append(worst)
        score = worst + off + loose * 0.5 + (0.0001 if o.get('touch') else 0.0002) * np.degrees(max(np.abs(v).max() for v in dev.values()))
        if best_ is None or score < best_[0]:
            best_ = (score, worst, where, {k: v.copy() for k, v in dev.items()}, loose)
        for si, s in enumerate(sides):
            for b, bn in enumerate(JO):
                dev[bn + s] += x[:, si * 9 + b * 3 : si * 9 + b * 3 + 3]
                T.q[bn + s] = spread(bn + s) * base[bn + s]
        if it > 3 and worst < 0.002 and log[-2] < 0.002 and off < 0.01:
            break
    _, worst, where, dev, _ = best_
    [T.q.__setitem__(k, spread(k) * base[k]) for k in dev]  # the best round, not the last
    T.log = 'arms out: deepest %.1f -> %.1f cm (%s), turned at most %.0f deg' % (
        100 * log[0],
        100 * worst,
        where,
        np.degrees(max(np.abs(v).max() for v in dev.values())),
    ) + (', hands at most %.1f cm off the body' % (100 * best_[4]) if o.get('rest') else '')
    return T


# ---------------------------------------------------------------- legs
def lift(T, f, d):
    """The pelvis moved in the world: d (frames, 3), metres."""
    r = f.r
    return Track(T.q, T.p + d @ r.rest_w[r.name[r.parent[r.idx['pelvis']]]], T.t)


def smooth(x, s, loop):
    from scipy.ndimage import gaussian_filter1d

    if s <= 0:
        return x
    return (
        np.r_[(y := gaussian_filter1d(x[:-1], s, axis=0, mode='wrap')), y[:1]] if loop else gaussian_filter1d(x, s, axis=0, mode='nearest')
    )


def soles(f, G):
    """(frames, points, 3) of both soles"""
    i = {s: f.sole[f.side[f.sole] == s] for s in SIDES}
    out = {}
    for s in SIDES:
        A = np.einsum('fnij,njk->fnik', G, f.inv)
        out[s] = np.einsum('ij,fjkl,il->fik', f.W[i[s]], A, np.c_[f.V[i[s]], np.ones(len(i[s]))])
    return out


def ground(T, ctx, o, loop):
    """The soles on the floor on every body alike: each frame ('stand'), or the whole clip by its lowest place ('lowest')."""
    y = np.mean([np.minimum(*(p[:, :, 1].min(1) for p in soles(f, gmat(fin(T), f)).values())) for f, fin in ctx], 0)
    d = -smooth(y, 2.5, loop) if o['floor'] == 'stand' else np.full(len(y), -np.sort(y)[max(0, int(0.03 * len(y)))])
    T2 = lift(T, ctx[0][0], np.c_[0 * d, d, 0 * d])
    T2.log = 'soles: %.1f to %.1f cm, moved %.1f to %.1f' % (100 * y.min(), 100 * y.max(), 100 * d.min(), 100 * d.max())
    return T2


def legs_to(T, f, G, c, ease=0.0):
    """The ankles moved by c {side: (frames,3)}; the feet keep their turn, the knees their direction."""
    T = Track(dict(T.q), T.p, T.t)
    k = f.col
    for s in SIDES:
        A, B, C = (G[:, k[b + s], :, 3] for b in ('thigh', 'calf', 'foot'))
        t = C + c[s]
        l1, l2 = np.linalg.norm(B - A, axis=1), np.linalg.norm(C - B, axis=1)
        d = np.linalg.norm(t - A, axis=1)
        m = (l1 + l2) * 0.998
        if ease:  # a leg that comes near its full length gets there slowly, or the knee snaps straight; one that the clip itself stretches further stays as it was
            g = np.maximum(m * (1 - ease), np.minimum(np.linalg.norm(C - A, axis=1), m * 0.9995))
            e = np.where(d > g, g + (m - g) * (1 - np.exp(-np.maximum(d - g, 0) / np.maximum(m - g, 1e-6))), d)
        else:
            e = np.minimum(d, m)
        t = A + (t - A) * (e / d)[:, None]
        d = e
        u = unit(t - A)
        w = unit(C - A)
        side = B - A
        side = (
            side - w * (side * w).sum(1, keepdims=True) + 0.03 * G[:, k['pelvis'], :, :3] @ f.r.rest_w['pelvis'].T @ np.array([0, 0, 1.0])
        )
        side = unit(side - u * (side * u).sum(1, keepdims=True))  # (a straight leg says nothing about the knee: it goes forward)
        ca = np.clip((l1**2 + d**2 - l2**2) / (2 * l1 * d), -1, 1)
        K = A + u * (l1 * ca)[:, None] + side * (l1 * np.sqrt(1 - ca**2))[:, None]

        def turn(a, b):
            a, b = unit(a), unit(b)
            x = np.cross(a, b)
            n = np.linalg.norm(x, axis=1)
            return R.from_rotvec(x / (n[:, None] + 1e-12) * np.arctan2(n, (a * b).sum(1))[:, None])

        th = turn(B - A, K - A) * R.from_matrix(G[:, k['thigh' + s], :, :3])
        ca0 = R.from_matrix(G[:, k['calf' + s], :, :3])
        ca_ = turn(C - B, t - K) * ca0
        T.q['thigh' + s] = R.from_matrix(np.swapaxes(G[:, k['pelvis'], :, :3], 1, 2)) * th
        T.q['calf' + s] = th.inv() * ca_
        T.q['foot' + s] = ca_.inv() * R.from_matrix(G[:, k['foot' + s], :, :3])
    return T


def speed(f, G, t):
    """How fast the soles go back while they carry her: the ground speed the clip was made for."""
    P = soles(f, G)
    v = []
    low = min(p[:, :, 1].min() for p in P.values())
    for p in P.values():
        for i in range(len(t) - 1):
            j = (p[i, :, 1] < low + 0.02) & (p[i + 1, :, 1] < low + 0.02)
            v += [-(p[i + 1, j, 2] - p[i, j, 2]).mean() / (t[i + 1] - t[i])] if j.sum() > 3 else []
    return float(np.median(v))


def plant(T, every, o, log):
    """A planted foot stands still on ground that goes by at o['ground'] m/s (on a pilot 1.84 m tall)."""
    ctx = every[:2]
    v = o['ground']
    n = len(T.t)
    dt = np.diff(T.t)
    tot = 0
    for it in range(4):
        cs = {s: np.zeros((n, 3)) for s in SIDES}
        slip = []
        for f, fin in ctx:
            G = gmat(fin(T), f)
            P = soles(f, G)
            for s in SIDES:
                p = P[s]
                y = p[:, :, 1].min(1)
                low = np.sort(y)[max(1, int(0.05 * n))]
                w = np.exp(-(p[:, :, 1] - y[:, None]) / 0.006)
                w /= w.sum(1, keepdims=True)
                z = p[:-1, :, 2]
                h = (np.roll(z, -1, 0) - np.roll(z, 1, 0)) / (2 * dt.mean())
                back = (w[:-1] * h).sum(1)
                on = np.append((y[:-1] < low + o.get('contact', 0.022)) & (back < -0.35 * v), False)
                on[-1] = on[0]  # frames where this foot carries: low, and going back with the ground
                st = [k for k in range(n - 1) if on[k] and not on[(k - 1) % (n - 1)]]
                done = False
                for a in st:
                    idx = [a]
                    while on[(idx[-1] + 1) % (n - 1)] and len(idx) < n - 1:
                        idx.append((idx[-1] + 1) % (n - 1))
                    if len(idx) < 3:
                        continue
                    e = [np.zeros(3)]
                    for i, j in zip(idx[:-1], idx[1:]):
                        ww = (w[i] + w[j]) / 2
                        h = dt[i % (n - 1)]
                        q = p[j if j else 0]
                        mv = (ww[:, None] * (q - p[i])).sum(0)
                        e.append(e[-1] + np.array([-mv[0], 0, -mv[2] - v * h]))
                    e = np.array(e)
                    slip.append(np.linalg.norm(np.ptp(e, axis=0)))
                    e -= (e.min(0) + e.max(0)) / 2
                    e[:, 1] = -y[idx]  # flat on the floor as well
                    if len(idx) < 0.3 * sum(on) or done:
                        continue
                    done = True
                    c = np.zeros((n - 1, 3))
                    c[idx] = e
                    # between two steps the correction goes back over the swing, softly: it leaves with the pace it had and arrives with the one it needs
                    k = len(idx)
                    g = n - 1 - k
                    u = (np.arange(1, g + 1) / (g + 1))[:, None]
                    a0, a1 = (e[-1] - e[-3]) / 2 * (g + 1), (e[2] - e[0]) / 2 * (g + 1)
                    a0, a1 = (np.clip(a, -0.05, 0.05) for a in (a0, a1))
                    c[[(idx[-1] + 1 + z) % (n - 1) for z in range(g)]] = (
                        (2 * u**3 - 3 * u**2 + 1) * e[-1] + (u**3 - 2 * u**2 + u) * a0 + (3 * u**2 - 2 * u**3) * e[0] + (u**3 - u**2) * a1
                    )
                    if o.get('soft'):
                        c = smooth(np.r_[c, c[:1]], o['soft'], True)[:-1]
                    cs[s][: n - 1] += c / len(ctx)
        for s in SIDES:
            cs[s][-1] = cs[s][0]
        if it == 0:
            log.append('planted foot slid %.1f cm a step' % (100 * max(slip, default=0)))
        f, fin = ctx[0]
        T = legs_to(T, f, gmat(fin(T), f), cs, o.get('knees', 0.0))
    log.append('now %.1f cm' % (100 * max(slip, default=0)))
    up = {s: np.zeros(n) for s in SIDES}
    for f, fin in every:  # the other foot goes over the floor, not through it, on every body
        for s, p in soles(f, gmat(fin(T), f)).items():
            up[s] = np.maximum(up[s], -0.004 - p[:, :, 1].min(1))
    from scipy.ndimage import maximum_filter1d

    f, fin = ctx[0]
    c = {s: np.c_[0 * u, smooth(np.append(maximum_filter1d(u[:-1], 3, mode='wrap'), 0), 1.0, True), 0 * u] for s, u in up.items()}
    log.append('swinging foot raised %.1f cm' % (100 * max(u.max() for u in up.values())))
    return legs_to(T, f, gmat(fin(T), f), c)


# ---------------------------------------------------------------- the lobby's sprint: a dance file (scripts/dance_clip.gd), turns of fifteen bones from the T-pose, for any body
FIG = {
    'hips': 'pelvis',
    'chest': 'spine_03',
    'head': 'Head',
    **{
        a + s: b + s
        for s in SIDES
        for a, b in (('arm', 'upperarm'), ('fore', 'lowerarm'), ('hand', 'hand'), ('thigh', 'thigh'), ('shin', 'calf'), ('foot', 'foot'))
    },
}
ROLES = list(FIG)
ROLE = {b: r for r, b in FIG.items()}
TURN = R.from_rotvec([0, np.pi, 0])  # the dancer faces -Z, the pilots +Z


def tpose(f):
    """Each bone's rest pose with the arms level and the legs straight down, as DanceClip.figure_rig makes it."""
    if hasattr(f, 'tp'):
        return f.tp
    f.tp = {}
    o = f.r.rest_o
    for r, b in FIG.items():
        fix = np.eye(3)
        like = r.replace('hand', 'fore')
        if like[:-2] in ('arm', 'fore', 'thigh', 'shin'):
            s = like[-2:]
            k = FIG[like][:-2]
            d = unit(o[{'upperarm': 'lowerarm', 'lowerarm': 'hand', 'thigh': 'calf', 'calf': 'foot'}[k] + s] - o[k + s])
            fix = between(d, np.array([1.0 if s == '_l' else -1.0, 0, 0]) if like[:3] in ('arm', 'for') else np.array([0, -1.0, 0]))
        f.tp[r] = R.from_matrix(fix @ f.r.rest_w[b])
    f.leg = np.linalg.norm(o['thigh_l'] - o['calf_l']) + np.linalg.norm(o['calf_l'] - o['foot_l'])
    f.ank = min(o['foot_l'][1], o['foot_r'][1])
    return f.tp


def figure(f, q, a, t):
    """DanceClip.apply_figure: world turns q {role: R} -> the pose of this body, the lower ankle a leg lengths up, the hips over the spot."""
    tp = tpose(f)
    n = len(t)
    L = {}
    W = {}
    sl = lambda x, y, k: x * R.from_rotvec((x.inv() * y).as_rotvec() * k)
    mid = {
        'spine_01': sl(q['hips'], q['chest'], 0.33),
        'spine_02': sl(q['hips'], q['chest'], 0.67),
        'neck_01': sl(q['chest'], q['head'], 0.5),
    }
    for b in f.names:
        pa = f.r.name[f.r.parent[f.r.idx[b]]]
        P = W.get(pa) or R.from_matrix(np.repeat(f.r.rest_w[pa][None], n, 0))
        W[b] = q[ROLE[b]] * tp[ROLE[b]] if b in ROLE else mid[b] * R.from_matrix(f.r.rest_w[b]) if b in mid else P * loc(f.r, b)
        L[b] = P.inv() * W[b]
    T = Track(L, np.repeat(f.r.T[f.r.idx['pelvis']][None], n, 0), t)
    G = gmat(T, f)
    low = np.minimum(G[:, f.col['foot_l'], 1, 3], G[:, f.col['foot_r'], 1, 3])
    return lift(T, f, np.c_[0 * t, f.ank + a * f.leg - low, 0 * t])


def dance(a):
    key, o, out, _ = a
    d = np.load(f'{ROOT}/work/mixamo/{o["mixamo"]}.npz')
    n = list(d['names'])
    I = n.index
    M = d['M']
    r0 = d['rest']
    fps = float(d['fps'])
    u = lambda A: A[..., :3, :3] / np.linalg.norm(A[..., :3, :3], axis=-2, keepdims=True)
    D = np.einsum('fbij,bkj->fbik', u(M), u(r0))
    t = np.arange(len(M)) / fps
    MX = {**MAP}
    q = {r: R.from_matrix(D[:, I(MX[b])]) for r, b in FIG.items()}
    leg = np.linalg.norm(r0[I('LeftUpLeg')][:3, 3] - r0[I('LeftLeg')][:3, 3]) + np.linalg.norm(
        r0[I('LeftLeg')][:3, 3] - r0[I('LeftFoot')][:3, 3]
    )
    h = (M[:, I('Hips'), :3, 3] - r0[I('Hips')][:3, 3]) / leg
    y = lambda A: np.minimum(A[..., I('LeftFoot'), 1, 3], A[..., I('RightFoot'), 1, 3])
    an = (y(M) - y(r0)) / leg
    log = []
    if o.get('head_pitch') is not None:
        E = q['head'].as_rotvec(degrees=True)[:, 0].mean()
        q['head'] = R.from_rotvec([o['head_pitch'] - E, 0, 0], degrees=True) * q['head']
    who = ['female_casual', 'male_casual', 'female_hardsuit', 'male_hardsuit']
    f0 = fig(who[0])
    [fig(w) for w in who]

    def roles(T):
        G = gmat(T, f0)
        return {r: R.from_matrix(G[:, f0.col[b], :, :3]) * tpose(f0)[r].inv() for r, b in FIG.items()}

    T = figure(f0, q, an, t)
    S = shoulders(T, f0, o)
    [S.q.__setitem__('clavicle' + s, T.q['clavicle' + s]) for s in SIDES]
    G = gmat(shoulders(T, f0, o), f0)  # (no key for the collarbone in these files: the whole turn is the upper arm's)
    for s in SIDES:
        S.q['upperarm' + s] = R.from_matrix(
            np.swapaxes(gmat(T, f0)[:, f0.col['clavicle' + s], :, :3], 1, 2) @ G[:, f0.col['upperarm' + s], :, :3]
        )
    high = lambda T: (np.minimum(*(gmat(T, f0)[:, f0.col['foot' + s], 1, 3] for s in SIDES)) - f0.ank) / f0.leg
    every = [(fig(w), lambda T, w=w: figure(fig(w), roles(T), high(T), T.t)) for w in who]
    n60 = int(round(t[-1] * 60))
    S = S.cut(np.linspace(0, t[-1], n60 + 1))
    h = np.stack([np.interp(S.t, t, h[:, k]) for k in range(3)], 1)
    t = S.t
    fps = n60 / t[-1]
    st = np.linalg.norm((h[-1] - h[0])[[0, 2]]) / t[-1]
    sp = speed(f0, gmat(S, f0), t) / f0.leg
    h[:, 2] = h[0, 2] + (h[:, 2] - h[0, 2]) * sp / st
    log.append(
        'the hips travel %.2f legs/s, the soles %.2f: travel set to the soles' % (st, sp)
    )  # the game takes the clip's speed from the travel of the hips
    S = plant(S, every, {'ground': sp * f0.leg, **o}, log)
    S = push(S, every, o, True)
    log.append(S.log)
    S = share(S, f0, o, [f0])
    an = high(S)
    q = roles(S)
    keys = []
    Q = {r: (TURN * q[r] * TURN.inv()).as_quat() for r in ROLES}
    for r in ROLES:
        for i in range(1, len(t)):
            Q[r][i] *= 1 if Q[r][i] @ Q[r][i - 1] >= 0 else -1
    for i in range(len(t)):
        keys.append(
            {
                'q': {r: [round(float(x), 5) for x in Q[r][i]] for r in ROLES},
                'h': [round(float(x), 4) for x in (-h[i, 0], h[i, 1], -h[i, 2])],
                'a': round(float(an[i]), 4),
            }
        )
    os.makedirs(out + '/dance', exist_ok=True)
    n_ = key.split('/')[1]
    json.dump(
        {'name': n_, 'src': o['mixamo'], 'fps': fps, 'leg_m': round(float(leg), 4), 'length': round(float(t[-1]), 3), 'keys': keys},
        open(f'{out}/dance/{n_}.json', 'w'),
        separators=(',', ':'),
    )
    return key + ': ' + '; '.join(log)


# ---------------------------------------------------------------- one clip
def name_of(pack, clip):
    return f'{pack}_{clip}'


def fit(a):
    key, o, out, libs = a
    pack, clip = key.split('/')
    log = []
    uses = [
        c
        for c in CASES
        if (x := case(c))
        and x[-1][0] == pack
        and x[-1][1] + ('' if pack != 'hand' else '') == clip.replace('Sip_R_f', 'Sip_R').replace('Sip_R_m', 'Sip_R')
    ]
    main = uses[0]
    mode = case(main)[-1][2]
    loop = o.get('loop', main.get('loop', True) and not main.get('go', False))
    who = (
        ['female_uniform', 'male_uniform']
        if pack == 'drill'
        else ['female_casual', 'male_casual', 'female_hardsuit', 'male_hardsuit'] + ['female_uniform', 'male_uniform'] * ('Sitting' in clip)
    )
    who = [w for w in who if not clip.startswith('Sip_R_') or w[0] == clip[-1]]
    rig = fig(who[0]).r
    f0 = fig(who[0])
    old = read(pack, clip, fps=30)
    L = old.t[-1]
    if 'mixamo' in o:
        F = mixamo({**o, 'loop': loop}, VAN)
        L = o.get('length', L if not o.get('own_length') else F.t[-1] * (0.55 if mode == 'idle' else 0.6 if mode == 'sit' else 1))
        raw = resample(undo(F, VAN, mode, pack), L, loop, o.get('blend', 0))
    else:
        raw = resample(old, L, False)
    if 'right_arm' in o:  # the right arm of another Mixamo clip, held still against the chest (`touch` moves it with the head)
        x = undo(mixamo({**o, **o['right_arm'], 'loop': False}, VAN), VAN, mode, pack)
        [raw.q.__setitem__(b + '_r', x.q[b + '_r'][np.zeros(len(raw.t), int)]) for b in ('clavicle',) + JO]
    if o.get('rate'):
        raw.t = raw.t / o['rate']
        raw = resample(raw, raw.t[-1], False)
    if o.get('even'):
        raw = even(raw, o['even'], loop)
    have = lambda p, n: (
        load(f'{out}/{name_of(p, n)}.npz') if os.path.exists(f'{out}/{name_of(p, n)}.npz') and (p, n) != (pack, clip) else read(p, n, libs)
    )
    ctx = []
    phases = o.get('phases', [0.0])
    for c in uses:
        x = case(c)
        for w in who:
            if c.get('only') and w.split('_')[0] not in c['only']:
                continue
            f = fig(w)
            if len(x) == 1:
                g_ = lambda T, f=f, m=x[0][2]: game(T, f.r, m, pack)
                g_.main = c is main
                ctx.append((f, g_))
            else:
                b = game(have(x[0][0], x[0][1]), f.r, x[0][2], x[0][0])
                for ph in phases:
                    ctx.append(
                        (f, lambda T, f=f, b=b, x=x, ph=ph: over(b.cut(np.mod(T.t + ph, b.t[-1])), game(T, f.r, x[-1][2], pack), x[-1][3]))
                    )
    seen = set()
    ctx = [z for z, c in zip(ctx, range(len(ctx)))]
    one = lambda T: game(T, rig, mode, pack) if len(case(main)) == 1 else ctx[0][1](T)
    if 'ground' in o and o.get('pace', 1):
        v0 = speed(f0, gmat(one(raw), f0), raw.t)
        k = (o['ground'] / v0) ** o.get('pace', 1.0)
        raw.t = raw.t / k
        raw = resample(raw, round(raw.t[-1] * 30) / 30, False)
        log.append('made for %.2f m/s, played %.2f times as fast' % (v0, k))
    if 'keys' in o:  # the right arm from key poses, over the clip it lies on as that one begins
        n = int(round((o.get('seconds') or L) * 30))
        t = np.linspace(0, n / 30, n + 1)
        raw = Track(
            {b: x[np.zeros(n + 1, int)] if o.get('seconds') else x for b, x in raw.q.items()},
            np.repeat(raw.p[:1], n + 1, 0) if o.get('seconds') else raw.p,
            t if o.get('seconds') else raw.t,
        )
        F = one(raw)
        turns, say = arm(f0, gmat(F, f0)[0], who[0], o['keys'], raw.t, o.get('prop', 'croaka_can'))
        F = Track({**F.q, **turns}, F.p, F.t)
        U = undo(F, rig, mode, pack)
        [raw.q.__setitem__(b, U.q[b]) for b in turns]
        log += ['at %.2f s %s' % z for z in say]
    if o.get('shoulders', True) and pack != 'drill' and 'keys' not in o:
        F = one(raw)
        S = shoulders(F, f0, o)
        U = undo(S, rig, mode, pack)
        [raw.q.__setitem__(b + s, U.q[b + s]) for b in ('clavicle', 'upperarm') for s in SIDES]
    if o.get('flat'):
        raw = flat(raw, [z for z in ctx if z[1].main], one, lambda T: undo(T, rig, mode, pack))
    if o.get('hang'):
        raw = hang(raw, f0, o['hang'])
        log.append(raw.log)
    if pack != 'drill' and 'keys' not in o:
        F = one(raw)
        S = swivel(F, f0, ('_r',) if pack in ('hand', 'smoke') else SIDES, [fig(w) for w in who])
        log.append(S.log)
        U = undo(S, rig, mode, pack)
        [raw.q.__setitem__(b + s, U.q[b + s]) for b in JO for s in SIDES if S.log]
    if o.get('seat'):
        raw = seat(raw, o, ctx, old, have)
    if o.get('straight'):
        raw = straight(raw, ctx, o['straight'])
    if o.get('floor'):
        raw = ground(raw, [z for z in ctx if z[0] in (f0, fig(who[1]) if len(who) > 1 else f0)], o, loop)
        log.append(raw.log)
    if o.get('tall'):  # the hips up over standing feet: the knees nearly straight, as the drawings stand
        F = gmat(ctx[0][1](raw), f0)
        raw = lift(raw, f0, np.repeat([[0, o['tall'], 0]], len(raw.t), 0))
        G = gmat(ctx[0][1](raw), f0)
        raw = legs_to(raw, f0, G, {s: F[:, f0.col['foot' + s], :, 3] - G[:, f0.col['foot' + s], :, 3] for s in SIDES})
        raw = ground(raw, [z for z in ctx if z[0] in (f0, fig(who[1]))], o, loop)  # (a leg that was straight already has lifted its foot)
    if 'ground' in o:
        raw = plant(raw, [(fig(w), lambda T, w=w: game(T, fig(w).r, mode, pack)) for w in who], o, log)
    sides = ('_r',) if pack in ('hand', 'smoke') else SIDES
    if o.get('push', True):
        raw = push(raw, ctx, o, loop, sides)
        log.append(raw.log)
    raw = share(raw, f0, o, [fig(w) for w in who])
    if o.get('begin'):
        raw = begin(raw, one, f0, game(have(pack, o['begin']), rig, 'idle', pack))
        log.append(raw.log)
    save(raw, f'{out}/{name_of(pack, clip)}.npz')
    return key + ': ' + '; '.join(l for l in log if l)


def tried(a):
    try:
        return dance(a) if a[0].startswith('dance/') else fit(a)
    except Exception:
        return a[0] + ' FAILED\n' + traceback.format_exc()[-1500:]


def flat(raw, ctx, one, back):
    """The soles flat on the floor under a pilot who stands: both feet turned until the soles lie as at rest, in the middle of all bodies; the legs reach the floor, and the hips come down where a leg is too short. one: the clip as the game shows it, back: the way back."""
    f0 = ctx[0][0]
    c = f0.col
    mean = lambda g: np.mean([g(f, fin) for f, fin in ctx], 0)

    def up(p):
        n = unit(np.cross(*np.linalg.svd(p - p.mean(0), full_matrices=False)[2][:2])[None])[0]
        return n * np.sign(n[1])

    for _ in range(5):

        def tilt(f, fin):
            P = soles(f, gmat(fin(raw), f))
            return [np.cross(up(P[s].mean(0)), up(f.V[f.sole[f.side[f.sole] == s]])) for s in SIDES]

        X = mean(tilt)
        T = one(raw)
        T = Track(dict(T.q), T.p, T.t)
        G = gmat(T, f0)
        W = lambda b: R.from_matrix(G[:, c[b], :, :3])
        for s, x in zip(SIDES, X):
            T.q['foot' + s] = W('calf' + s).inv() * (R.from_rotvec(x) * W('foot' + s))
        low = lambda: {s: np.outer(np.full(len(T.t), -np.median(p[:, :, 1].min(1))), [0, 1, 0]) for s, p in soles(f0, gmat(T, f0)).items()}
        T = legs_to(T, f0, gmat(T, f0), low())
        d = low()
        T = lift(T, f0, np.minimum(d['_l'], d['_r']))
        U = back(T)
        raw = Track({**raw.q, **{b + s: U.q[b + s] for b in ('thigh', 'calf', 'foot') for s in SIDES}}, U.p, raw.t)
    return raw


def straight(T, ctx, k):
    """The legs as at attention: k of the way from the clip's stance to the pilot's own straight one, the feet flat."""
    f, fin = ctx[0]
    G = gmat(fin(T), f)
    c = f.col
    T = Track(dict(T.q), T.p, T.t)
    up = R.from_matrix(G[:, c['pelvis'], :, :3])
    for s in SIDES:
        pa = up
        for b in ('thigh', 'calf', 'foot', 'ball'):
            w = R.from_matrix(G[:, c[b + s], :, :3])
            x = R.from_matrix(f.r.rest_w[b + s])
            x = w * R.from_rotvec((w.inv() * x).as_rotvec() * k)
            T.q[b + s] = pa.inv() * x
            pa = x
    return T


def seat(T, o, ctx, old, have):
    """Seated: the hips as far over the soles as the chairs of the base expect (o['seat'], m on a pilot 1.84 m tall), where the game's own clip has them; o['feet_of']: the feet where another seated clip has them."""
    f, fin = ctx[0]
    G = gmat(fin(T), f)
    P = soles(f, G)
    hip = G[:, f.col['pelvis'], :, 3]
    low = np.mean([p[:, :, 1].min(1).mean() for p in P.values()])
    d = {s: np.repeat([[0.0, -(o['seat'] - (hip[:, 1].mean() - low)), 0]], len(T.t), 0) for s in SIDES}
    was = gmat(fin(old), f)[:, f.col['pelvis'], :, 3].mean(0)
    if 'feet_of' in o:
        A = gmat(fin(have(*o['feet_of'].split('/'))), f)
        a = A[:, f.col['pelvis'], :, 3].mean(0)
        foot = {s: A[:, f.col['foot' + s], :, 3].mean(0) - a for s in SIDES}
        T = lift(T, f, (a * [1, 0, 1] + [0, o['seat'], 0] - hip.mean(0))[None].repeat(len(T.t), 0))
        G = gmat(fin(T), f)
        return legs_to(T, f, G, {s: a * [1, 0, 1] + [0, o['seat'], 0] + foot[s] - G[:, f.col['foot' + s], :, 3] for s in SIDES})
    T = legs_to(T, f, G, d)
    return lift(T, f, (np.array([was[0], o['seat'], was[2]]) - hip.mean(0))[None].repeat(len(T.t), 0))


def main(out, clips=None, libs=None):
    cfg = json.load(open(os.environ.get('CLIPS', ROOT + '/config/clips.json')))
    os.makedirs(out, exist_ok=True)
    from concurrent.futures import ProcessPoolExecutor

    J = [(k, o, out, libs) for k, o in cfg.items() if not clips or k in clips]
    steps = ('ual/Idle', 'ual/Sitting_Idle'), ('ual/Walk',)  # other clips look at these
    if not clips:
        [
            os.remove(p) for p in glob.glob(out + '/*.npz') if os.path.basename(p)[:-4] not in {name_of(*k.split('/')) for k in cfg}
        ]  # (a clip that is no longer fitted)
    with ProcessPoolExecutor(6) as ex:
        for part in (*([j for j in J if j[0] in x] for x in steps), [j for j in J if j[0] not in sum(steps, ())]):
            for r in ex.map(tried, part):
                print(r, flush=True)


if __name__ == '__main__':
    k = dict(a.split('=', 1) for a in sys.argv[2:])
    main(sys.argv[1], k.get('clips') and k['clips'].split(','), k.get('libs'))
