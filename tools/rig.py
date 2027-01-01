"""The game's 65-bone skeleton fitted to one body: rest pose, weights, grips, skinning."""

import hashlib, os, numpy as np, json, sys

sys.path.insert(0, __file__.rsplit('/', 2)[0])
from tools.gltfrig import Rig, VANILLA, UAL, R
from tools.grasp import grasp, rotations
from tools import project

FIN = ('index', 'middle', 'ring', 'pinky', 'thumb')
unit = lambda v: v / (np.linalg.norm(v) + 1e-12)


def between(a, b):
    a, b = unit(a), unit(b)
    c = np.cross(a, b)
    s = np.linalg.norm(c)
    return np.eye(3) if s < 1e-8 else R.from_rotvec(c / s * np.arctan2(s, a @ b)).as_matrix()


def rotpart(M):
    return M[:3, :3] / np.linalg.norm(M[:3, :3], axis=0)


class PilotRig:
    def __init__(s, name):
        cfg = s.cfg = project.body(name)
        s.outfit = project.outfit(name)
        s.van, s.ual = Rig(VANILLA + cfg['original'] + '.glb'), Rig(UAL)
        d = np.load(f'work/body/{name}.npz')
        s.j = j = dict(zip(d['jn'], d['jp']))
        s.names = [n for n in s.van.bones]
        s.parent = {b: s.van.name[s.van.parent[s.van.idx[b]]] for b in s.names}
        j['pelvis'] = j['pelvis'].copy()
        j['pelvis'][1] = cfg['joints']['pelvis_y']
        MU = s.ual.fk()
        U = {b: rotpart(MU[s.ual.idx[b]]) for b in s.names}
        PU = {b: MU[s.ual.idx[b]][:3, 3] for b in s.names}
        s.G = {}
        for b in s.names:
            side = b[-2:]
            D = np.eye(3)
            base = b[:-2]
            nxt = (
                {'upperarm': 'lowerarm', 'lowerarm': 'hand', 'hand': 'middle_01', 'thigh': 'calf', 'calf': 'foot'}.get(base)
                if side in ('_l', '_r')
                else None
            )
            if nxt:
                D = between(PU[nxt + side] - PU[b], j[nxt + side] - j[b])
            elif base in ('foot', 'ball', 'ball_leaf'):
                f = j['ball_leaf' + side] - j['foot' + side]
                u = PU['ball_leaf' + side] - PU['foot' + side]
                f[1] = u[1] = 0
                D = between(u, f)
            elif base.rsplit('_', 1)[0] in FIN or base.endswith('leaf'):
                f = base.split('_')[0]
                seq = ['01', '02', '03', '04_leaf']
                k = min(seq.index(base[len(f) + 1 :]), 2)
                D = between(
                    PU[f'{f}_{seq[k + 1]}{side}'] - PU[f'{f}_{seq[k]}{side}'], j[f'{f}_{seq[k + 1]}{side}'] - j[f'{f}_{seq[k]}{side}']
                )
            # her hips are wide for her shoulders: each arm segment hangs this many degrees further out than the clips' own mannequin
            out = {**cfg.get('arms_out', {}), **s.outfit.get('arms_out', {})}.get(base, 0) if side in ('_l', '_r') else 0
            if out:
                D = R.from_rotvec([0, 0, np.radians(-out if side == '_l' else out)]).as_matrix() @ D
            s.G[b] = D @ U[b]
        s.j0, s.G0 = dict(s.j), dict(s.G)
        s.rest_local()
        s.relax = None

    def relax_hands(s):
        """The game leaves the fingers in their rest pose, so the rest pose has to be a relaxed hand. Returns the bone moves to bake into the mesh."""
        rest = s.world()
        q = {}
        c = s.cfg['relaxed_hand']
        for side in ('_l', '_r'):
            jm = lambda b: s.j0[b + side]
            H = s.G0['hand' + side]
            back = -1.0 * unit(np.cross(jm('index_01') - jm('pinky_01'), jm('middle_02') - jm('middle_01')))
            palm = back if back[1] < 0 else -back
            for f in FIN:
                prev = np.eye(3)
                seq = ['01', '02', '03', '04_leaf']
                for k in range(3):
                    b = f'{f}_{seq[k]}{side}'
                    own = unit(jm(f'{f}_{seq[k + 1]}') - jm(f'{f}_{seq[k]}'))
                    if f == 'thumb':
                        ax = unit(np.cross(own, unit(jm('index_02') - jm('index_01'))))
                        D = R.from_rotvec(ax * np.radians(c['thumb_in'] if k == 0 else 0)).as_matrix()
                        fl = unit(np.cross(own, palm))
                        D = R.from_rotvec(ax * np.radians(c['thumb_flex'][k])).as_matrix() @ D
                    else:
                        D = R.from_rotvec(unit(np.cross(own, palm)) * np.radians(c[f][k])).as_matrix()
                    prev = prev @ D
                    p = s.parent[b]
                    q[b] = prev @ s.G0[b]
        loc = {}
        for b in s.names:
            if b in q or (b.split('_')[0] in FIN):
                p = s.parent[b]
                Gp = q.get(p, s.G0[p])
                g = q.get(b)
                loc[b] = R.from_matrix(Gp.T @ g).as_quat() if g is not None else s.Q[b]
        M = s.world(loc)
        A = {b: M[b] @ np.linalg.inv(rest[b]) for b in s.names}
        s.j = {b: M[b][:3, 3] for b in s.names}
        s.G = {b: M[b][:3, :3] for b in s.names}
        s.rest_local()
        s.relax = A
        return A

    def a_pose(s):
        """The game's wardrobe and its idle fixes expect the original rest pose: arms down in the A-pose, and the original's bone axes in the trunk. Returns the bone moves to bake into the mesh."""
        rest = s.world()
        MV = s.van.fk()
        pv = lambda b: MV[s.van.idx[b]][:3, 3]
        M = {b: rest[b].copy() for b in s.names}
        kids = lambda b: [c for c in s.names if s.parent[c] == b]

        def turn(b, D, c):
            M[b][:3, :3] = D @ M[b][:3, :3]
            M[b][:3, 3] = c + D @ (M[b][:3, 3] - c)
            [turn(k, D, c) for k in kids(b)]

        # The game tucks the body under a jacket along the original's arm line, so the shoulder drops towards the original's height (the clips undo a share of it) and the elbow and wrist go on that line.
        ax = {**s.cfg['a_pose'], **s.outfit.get('a_pose', {})}
        part = lambda D, k: R.from_rotvec(R.from_matrix(D).as_rotvec() * k).as_matrix()
        drop = {}
        for side, sg in (('_l', 1.0), ('_r', -1.0)):
            c = M['clavicle' + side][:3, 3].copy()
            sh = M['upperarm' + side][:3, 3]
            t = pv('upperarm' + side) - c
            t[2] = (1 - ax['shoulder_forward']) * (sh - c)[2]
            D = part(between(sh - c, t), ax['shoulder_drop'])
            drop['clavicle' + side] = part(D, ax['drop_undone'])
            turn('clavicle' + side, D, c)
            for b, n in (('upperarm', 'lowerarm'), ('lowerarm', 'hand')):
                a = M[b + side][:3, 3].copy()
                e = M[n + side][:3, 3]
                L = np.linalg.norm(e - a)
                ys = np.linspace(a[1] - L, a[1] - 0.3 * L, 2000)
                line = np.c_[sg * (ax['x'] + (ax['y'] - ys) * ax['slope']), ys, np.full(len(ys), ax['z'])]
                turn(b + side, between(e - a, line[np.abs(np.linalg.norm(line - a, axis=1) - L).argmin()] - a), a)
        A = {b: M[b] @ np.linalg.inv(rest[b]) for b in s.names}
        s.j = {b: M[b][:3, 3] for b in s.names}
        s.G = {b: M[b][:3, :3] for b in s.names}
        for b in ('spine_01', 'spine_02', 'spine_03', 'neck_01', 'Head', 'clavicle_l', 'clavicle_r'):
            s.G[b] = drop.get(b, np.eye(3)) @ rotpart(MV[s.van.idx[b]])
        s.rest_local()
        return A

    def rest_local(s):
        s.T, s.Q = {}, {}
        for b in s.names:
            p = s.parent[b]
            Gp, jp = (np.eye(3), np.zeros(3)) if p not in s.G else (s.G[p], s.j[p])
            s.T[b] = Gp.T @ (s.j[b] - jp)
            s.Q[b] = R.from_matrix(Gp.T @ s.G[b]).as_quat()

    def world(s, Q=None, T=None):
        Q = {**s.Q, **(Q or {})}
        T = {**s.T, **(T or {})}
        M = {}
        for b in s.names:
            m = np.eye(4)
            m[:3, :3] = R.from_quat(Q[b]).as_matrix()
            m[:3, 3] = T[b]
            p = s.parent[b]
            M[b] = M[p] @ m if p in M else m
        return M

    def grips(s):
        """Finger curls of the game's hand clips, rebuilt on this hand. {clip: {bone: local rotation}}"""
        if hasattr(s, '_grips'):
            return s._grips
        v = s.van
        Mr = v.fk()
        out = {}
        for a in v.g.animations:
            Qv, Tv = v.pose(a.name, 0)
            M = v.fk(Qv, Tv)
            q = {}
            for side, sg in (('_l', 1.0), ('_r', -1.0)):
                Hv = rotpart(Mr[v.idx['hand' + side]])
                pv = np.array([sg, 0, 0.0])
                o = lambda b, M=M: M[v.idx[b + side]][:3, 3]
                ro = lambda b: Mr[v.idx[b + side]][:3, 3]
                fv = unit(Hv.T @ (ro('middle_02') - ro('middle_01')))
                fv = unit(fv - pv * (fv @ pv))
                lv = np.cross(fv, pv) * 1.0
                lat = Hv.T @ (ro('index_01') - ro('pinky_01'))
                lv *= np.sign(lv @ lat)
                Hm = s.G0['hand' + side]
                jm = lambda b: s.j0[b + side]
                fm = unit(Hm.T @ (jm('middle_02') - jm('middle_01')))
                lm = Hm.T @ (jm('index_01') - jm('pinky_01'))
                lm = unit(lm - fm * (lm @ fm))
                pm = np.cross(lm, fm)
                pm *= np.sign(pm @ (Hm.T @ np.array([0, -1.0, 0])))
                Hg = rotpart(M[v.idx['hand' + side]])
                for f in FIN:
                    seq = ['01', '02', '03', '04_leaf']
                    prev = Hm
                    for k in range(3):
                        d = unit(Hg.T @ (o(f'{f}_{seq[k + 1]}') - o(f'{f}_{seq[k]}')))
                        b = f'{f}_{seq[k]}{side}'
                        own = unit(Hm.T @ (jm(f'{f}_{seq[k + 1]}') - jm(f'{f}_{seq[k]}')))
                        if f != 'thumb':
                            r0 = unit(Hv.T @ (ro(f'{f}_{seq[k + 1]}') - ro(f'{f}_{seq[k]}')))
                            ang = np.arctan2(d @ pv, d @ fv) - np.arctan2(r0 @ pv, r0 @ fv)
                            ang = ang if ang > -0.6 else ang + 2 * np.pi
                            D = R.from_rotvec(np.cross(own, pm) / np.linalg.norm(np.cross(own, pm)) * ang).as_matrix()
                        else:
                            r0 = unit(Hv.T @ (ro(f'{f}_{seq[k + 1]}') - ro(f'{f}_{seq[k]}')))
                            t = pm * (d @ pv) + fm * (d @ fv) + lm * (d @ lv)
                            D = np.eye(3) if d @ r0 > 0.999 else between(own, t)
                        G = Hm @ D @ Hm.T @ s.G0[b]
                        q[b] = R.from_matrix(prev.T @ G).as_quat()
                        prev = G
                    q[f'{f}_04_leaf{side}'] = s.Q[f'{f}_04_leaf{side}']
            out[a.name] = q
        for n, g in s.cfg['grasps'].items():
            for side in ('_l', '_r'):
                out['Grip_' + n].update(rotations(s, side, grasp(s, side, g)[0]))
        s._grips = out
        return out


def _weights_key(name, rig):
    h = hashlib.sha256()
    d = os.path.dirname(os.path.abspath(__file__))
    for fn in ('rig.py', 'shoulder.py', 'armpit.py', 'iron.py', 'raster.py'):
        h.update(open(os.path.join(d, fn), 'rb').read())
    h.update(open(f'work/body/{name}.npz', 'rb').read())
    h.update(json.dumps(rig.cfg, sort_keys=True).encode())
    h.update(json.dumps(rig.outfit, sort_keys=True).encode())
    for b in rig.names:
        h.update(np.asarray(rig.j0[b], np.float64).tobytes())
        h.update(np.asarray(rig.G0[b], np.float64).tobytes())
    MV = rig.van.fk()
    for b in rig.names:
        h.update(np.asarray(MV[rig.van.idx[b]], np.float64).tobytes())
    return h.hexdigest()[:20]


def weights(name, rig):
    key = _weights_key(name, rig)
    cf = f'work/cache/weights_{key}.npz'
    if os.path.exists(cf):
        rig.relax_hands()
        rig.a_pose()
        cached = np.load(cf)
        return cached['V'], cached['W']
    d = np.load(f'work/body/{name}.npz')
    V = d['V']
    names = rig.names
    ix = {b: i for i, b in enumerate(names)}
    W = np.zeros((len(V), len(names)))
    j = rig.j
    for k, b in enumerate(d['wb']):
        W[:, ix[str(b)]] += d['W'][:, k]
    S = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))
    hd = d['ishead']
    cfg = rig.cfg
    dz = rig.outfit['head_dz']
    y = V[hd, 1]
    z = V[hd, 2] - dz
    t = S((y - cfg['neck']['head_from']) / 0.050)
    t = np.maximum(t, S((z - 0.012) / 0.02))
    W[hd] = 0
    W[hd, ix['Head']] = t
    W[np.nonzero(hd)[0], ix['neck_01']] = 1 - t
    for side, sg in (('_l', 1), ('_r', -1)):
        X = V * [sg, 1, 1]
        J = lambda b: j[b + '_l']
        wx = J('hand')[0]
        a_, b_ = cfg['wrist']
        H = np.nonzero((X[:, 0] > wx - a_) & (X[:, 1] > 1.3) & ~hd)[0]
        for i in H:
            p = X[i]
            w = np.zeros(len(names))
            hnd = S((p[0] - (wx - a_)) / (a_ + b_))
            best = None
            for f in FIN:
                a, b = J(f + '_01'), J(f + '_04_leaf')
                ab = b - a
                u = np.clip((p - a) @ ab / (ab @ ab), -0.3, 1.1)
                dist = np.linalg.norm(p - (a + np.clip(u, 0, 1) * ab))
                if f == 'thumb':
                    dist *= 0.9
                if best is None or dist < best[0]:
                    best = (dist, f, u, np.linalg.norm(ab))
            dist, f, u, Lf = best
            q = [(J(f'{f}_0{k}') - J(f + '_01')) @ unit(J(f + '_04_leaf') - J(f + '_01')) / Lf for k in (2, 3)]
            h = 0.10
            c1 = S((u + h * 1.1) / (2.2 * h))
            if f == 'thumb':
                c1 = S((u + 0.10) / 0.5) * (p[2] > J('index_01')[2] + 0.004 or p[1] < J('index_01')[1] - 0.022)
            else:
                c1 *= float(p[0] > J(f + '_01')[0] - 0.02)
            c2, c3 = S((u - q[0] + h) / (2 * h)), S((u - q[1] + h) / (2 * h))
            parts = {'hand': 1 - c1, f + '_01': c1 * (1 - c2), f + '_02': c1 * c2 * (1 - c3), f + '_03': c1 * c2 * c3}
            for b, vv in parts.items():
                w[ix[b + side]] += vv * hnd
            w[ix['lowerarm' + side]] += 1 - hnd
            W[i] = w
            # the shoulder joint: where the arm takes over from the collarbone, on top and in the armpit (metres sideways in the T-pose)
        c = cfg.get('arm_starts')
        if c:
            q = (X[:, 0] > 0.10) & (X[:, 1] > 1.30) & ~hd
            at = np.interp(X[q, 1], [J('upperarm')[1] - 0.05, J('upperarm')[1] + 0.04], [c['armpit'], c['top']])
            wd = np.interp(X[q, 1], [J('upperarm')[1] - 0.05, J('upperarm')[1] + 0.04], c['width'])
            k = S((X[q, 0] - at) / wd + 0.5)
            ia = [ix[b + side] for b in ('upperarm', 'lowerarm', 'hand')]
            old = W[np.ix_(q, ia)].sum(1)
            near = X[q, 0] < J('lowerarm')[0] - 0.06
            new = np.where(near, k, old)
            w = W[q]
            rest_ = np.ones(len(names), bool)
            rest_[ia] = False
            w[:, rest_] *= ((1 - new) / np.maximum(1 - old, 1e-6))[:, None] * (old < 1 - 1e-6)[:, None]
            w[:, ia[0]] += new - old
            W[q] = np.maximum(w, 0)
    # foot: ankle and ball bend
    W = np.where(W < 0.01, 0, W)
    keep = np.argsort(-W, 1)[:, :4]
    M = np.zeros_like(W)
    np.put_along_axis(M, keep, np.take_along_axis(W, keep, 1), 1)
    W = M / M.sum(1, keepdims=True)
    move = lambda A, V, W: np.einsum('ij,jkl,il->ik', W, np.stack([A[b] for b in names])[:, :3], np.c_[V, np.ones(len(V))])
    V = move(rig.relax_hands(), V, W)
    ja = j['upperarm_l'].copy()
    A = rig.a_pose()
    V0, V = V, move(A, V, W)
    c = cfg.get('shoulder')
    if c:  # the trunk and the arm of the drawing, turned as two solids: skinning alone swells the shoulder
        Wt = W.copy()
        for side in ('_l', '_r'):
            i = [
                k
                for k, b in enumerate(names)
                if b.endswith(side) and (b[:-2] in ('upperarm', 'lowerarm', 'hand') or b.split('_')[0] in FIN)
            ]
            Wt[:, ix['clavicle' + side]] += Wt[:, i].sum(1)
            Wt[:, i] = 0
        from tools.shoulder import lay
        from tools.raster import Body

        V = lay(V0, move(A, V0, Wt), V, Body(name).T, (A['upperarm_l'], A['upperarm_r']), ja, {**c, **rig.outfit.get('shoulder', {})}, hd)
    if 'armpit' in rig.outfit:
        from tools.armpit import smooth
        from tools.raster import Body

        b = Body(name)
        V, W = smooth(rig, V, W, b.T, b.d['lab'][b.TF], rig.outfit['armpit'])
    if 'iron' in rig.outfit:
        from tools.iron import flat
        from tools.raster import Body

        b = Body(name)
        V = flat(V, b.T, b.UV, rig.outfit['iron'])
    V = inside_collar(V, hd, cfg)
    os.makedirs('work/cache', exist_ok=True)
    tmp = f'{cf}.{os.getpid()}.npz'
    np.savez(tmp, V=V, W=W)
    os.replace(tmp, cf)
    return V, W


def inside_collar(V, hd, cfg):
    """The skin of the neck keeps a distance to the collar around it, so that a lean of the head does not push it through."""
    V = V.copy()
    y0 = cfg['neck_cut'] - 0.06
    own = hd & (V[:, 1] < y0 + 0.10)
    z = V[own, 2].mean()
    col = ~hd & (V[:, 1] > y0 - 0.03) & (np.abs(V[:, 0]) < 0.115)
    at = lambda P: np.arctan2(P[:, 0], P[:, 2] - z)
    n = 32
    a = np.linspace(-np.pi, np.pi, n + 1)
    ac = at(V[col])
    yc = V[col, 1]
    top = np.array([yc[np.abs((ac - k + np.pi) % (2 * np.pi) - np.pi) < 0.16].max(initial=0) for k in a])
    t = np.interp(at(V[own]), a, top) - V[own, 1]
    q = cfg.get('inside_collar', {'by': 0.010, 'over': 0.018})
    k = np.clip(t / q['over'], 0, 1)
    P = V[own] - [0, 0, z]
    r = np.hypot(P[:, 0], P[:, 2])
    g = 1 - q['by'] * k * k * (3 - 2 * k) / np.maximum(r, 0.03)
    V[own] = np.c_[P[:, 0] * g, P[:, 1], P[:, 2] * g + z]
    return V


def skin(V, W, rig, M):
    rest = rig.world()
    A = np.stack([M[b] @ np.linalg.inv(rest[b]) for b in rig.names])
    Vh = np.c_[V, np.ones(len(V))]
    return np.einsum('ij,jkl,il->ik', W, A[:, :3], Vh)


def ual_pose(rig, clip, t, pelvis=True):
    u = rig.ual
    Q, T = u.pose(clip, t)
    q = {b: Q[u.idx[b]] for b in rig.names}
    return rig.world(q, {'pelvis': T[u.idx['pelvis']]} if pelvis else {})


def stored_low(cfg, V, W=None, names=None):
    """The game draws in every point it finds stored between these heights when she puts a jacket on, which steps her hips in and flattens her. Points stored lower escape that; their own bind matrices put them back in place.
    Returns how far the points go down and, for a body, which points must stay: the hands, because the game measures them, and the arms with the armpit, because the game makes them thin inside a sleeve and nothing shows through it."""
    q = cfg['keep_figure']
    stay = np.zeros(len(V), bool)
    if W is not None:
        h = [i for i, n in enumerate(names) if n.startswith(('upperarm', 'lowerarm', 'hand')) or n.split('_')[0] in FIN]
        stay = W[:, h].sum(1) > 0.8
    return q['lower'], (V[:, 1] >= q['from']) & (V[:, 1] < q['to']) & ~stay, stay


def hideaway(cfg, V, W, names, sg, arm=False):
    """The armpit, the top of the shoulder and the first inches of the arm's inner side, which no jacket leaves visible. They are stored small and turned, at the one place where the game's tucking moves every point by the same amount, so that this move takes them deep into the chest.
    arm: only the skin that turns with the arm. As a piece of its own it lies closer together, so the game's move takes all of it along, and a raised arm does not swing its edge out of the chest.
    Returns the points it is for, their stored places, the turn, and the matrix that leads back."""
    q = cfg['keep_figure']['hide']
    h = [i for i, n in enumerate(names) if n.startswith(('upperarm', 'lowerarm', 'hand')) or n.split('_')[0] in FIN]
    x = V[:, 0] * sg
    line = lambda y: 0.20 + (1.403 - y) * 0.423 if cfg['original'].startswith('male') else 0.167 + (1.403 - y) * 0.47
    m = (
        (x > q['x'])
        & (V[:, 1] > q['y'][0])
        & (V[:, 1] < q['y'][1])
        & ((W[:, h].sum(1) <= 0.99) | (x < line(V[:, 1]) - q['inner']) & (V[:, 1] > q['inner_from']))
    )
    if 'behind' in q:
        k = q['behind']
        m |= (
            (x > k['x']) & (V[:, 1] > k['y'][0]) & (V[:, 1] < k['y'][1]) & (V[:, 2] < k['z']) & (W[:, h].sum(1) <= 0.99)
        )  # the edge of the shoulder blade
    if arm:
        m &= W[:, h].sum(1) > q['turning']
    y = 1.42
    at = np.array([sg * line(y), y, -0.012])
    c = (V[m].min(0) + V[m].max(0)) / 2
    k = q['size']
    D = between(np.array([-sg, q['up'], 0.0]), np.array([-sg * 0.023, -0.055, 0.0]))
    M = np.eye(4)
    M[:3, :3] = D.T / k
    M[:3, 3] = c - D.T @ at / k
    return m, at + k * (V - c) @ D.T, D, M


def binds(rest, names, D, on={}, S={}):
    """on: helper bone -> the real bone it sits on, S: its shear (tools/joints.py)."""
    return np.stack([(np.linalg.inv(rest[on.get(k, k)]) @ S.get(k, np.eye(4)) @ D).T for k in names]).astype(np.float32)


def low_binds(rest, names, down, on={}, S={}):
    D = np.eye(4)
    D[1, 3] = down
    return binds(rest, names, D, on, S)
