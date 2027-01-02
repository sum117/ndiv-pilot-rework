"""A long open coat over a character's own suit. coat.py female_kurenai [look.png]
Above the waist it is cut on her body like a jacket (tools/jacket.py). Below the waist hang two panels, one on each side, made from a table of measures; they meet in the middle of the back and part at the slit.
The tails hang on chains of bones of their own, named coat_l0_1 to coat_l0_3 and so on, with more bones between the first and the last: the game gives every such chain a spring and keeps its joints off the legs.
"coat" in pilots/<body>/<name>.json holds all numbers, in metres. The two halves are mirrored and share one picture. Folds, lines and edges are all drawn from numbers.
Writes work/coat/<pilot>.npz and work/look/coat_<pilot>.png, coat_mr_<pilot>.png, and its loose parts (buttons, shoulder boards) as work/trim/<pilot>_coat.npz."""

import sys, os, types, numpy as np, cv2, igl

sys.path.insert(0, __file__.rsplit('/', 2)[0])
from scipy import ndimage as nd
from scipy.interpolate import PchipInterpolator
from scipy.spatial import cKDTree
from tools import project, jacket as J
from tools.jacket import S
from tools.raster import raster

N = 2048
TRUNK, SLEEVE, SKIRT, INNER, COLLAR, COLLAR_IN = (
    (910, 0, 560, 760),
    (1480, 0, 460, 980),
    (0, 0, 900, 1380),
    (910, 990, 900, 1050),
    (0, 1390, 900, 240),
    (0, 1640, 900, 240),
)
FLAT = {'gold': (1950, 0), 'cloth': (1950, 60), 'lining': (1950, 120)}  # plain squares of 50 pixels for thin edges
unit = lambda a: a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-12)


def box_uv(b, u, v):
    """u to the right, v downwards."""
    return np.stack([(b[0] + 2 + np.clip(u, 0, 1) * (b[2] - 4)) / N, 1 - (b[1] + 2 + np.clip(v, 0, 1) * (b[3] - 4)) / N], -1)


def flat_uv(k, n):
    return np.tile(np.array([(FLAT[k][0] + 25) / N, 1 - (FLAT[k][1] + 25) / N]), (n, 1))


class Coat(J.Jacket):
    def __init__(s, id):
        s.id = id
        s.q = q = project.own(id)['coat']
        J.SIZE = N
        J.Y0 = 1.10
        J.TRUNK, J.SL, J.SR = (0, 0, 2 * N, TRUNK[3]), SLEEVE, SLEEVE  # (the trunk's two halves are folded onto each other below)
        w = J.Wearer(id)
        o = np.array(sorted(q['outline']), float)
        s.at_y = lambda k, y: PchipInterpolator(o[:, 0], o[:, k])(np.clip(y, o[0, 0], o[-1, 0]))
        c = {k: v for k, v in q.items() if k != 'collar'}
        c['hem'] = q['waist']
        c['open'] = [[y, float(s.at_y(2, y))] for y in np.arange(0.9, 1.6, 0.01)]
        ys = np.arange(1.06, 1.44, 0.01)
        t = w.V[~w.isarm & ~w.hd]
        prof = np.array([(lambda p: (np.abs(p[:, 0]).max(), p[:, 2].min()))(t[np.abs(t[:, 1] - y) < 0.02]) for y in ys])
        c['stand_off'] = np.c_[
            ys,
            np.full(len(ys), q.get('front', 0.010)),
            np.maximum(s.at_y(1, ys) - prof[:, 0], 0.008),
            np.maximum(prof[:, 1] - s.at_y(4, ys), 0.008),
        ]
        c['sleeve_off'] = np.array(q['sleeve'], float)
        c['cuff'] = (q['cuff_x'] - project.body(id)['joints']['shoulder_x']) / w.L
        c['ease'] = [[1.0, 0, 0, 0], [1.5, 0, 0, 0]]  # (the measures above take its place)
        super().__init__(w, c)
        s.fold()
        n0 = len(s.V)
        s.skirt()
        s.W, s.names = s.all_weights(n0)

    def fold(s):
        """Both halves of the trunk onto one picture, and no edges where the panels hang on."""
        out = []
        for p in s.parts:
            if p['name'] == 'trunk':
                u = (p['UV'][:, 0] * N - 1.5) / (2 * N - 3)
                p['UV'] = np.c_[(TRUNK[0] + 2 + np.clip(np.minimum(u, 1 - u) * 2, 0, 1) * (TRUNK[2] - 4)) / N, p['UV'][:, 1]]
            if p['name'] in ('rim', 'lining'):
                low = p['at'][:, 1] < s.c['hem'] + 0.006
                p['T'] = p['T'][~(low[p['T']].all(1))] if p['name'] == 'rim' else p['T']
                if p['name'] == 'lining':
                    p['UV'] = flat_uv('lining', len(p['V']))
                else:
                    a = p['at']
                    front = (np.abs(a[:, 0]) < 0.2) & (a[:, 1] < 1.5) & (a[:, 2] > -0.03)
                    p['UV'] = np.where(front[:, None], flat_uv('gold', len(a)), flat_uv('cloth', len(a)))
            out.append(p)
        s.parts = out
        s.join()

    def join(s):
        s.V, s.UV, s.N, s.at = [np.concatenate([p[k] for p in s.parts]) for k in ('V', 'UV', 'N', 'at')]
        n = np.cumsum([0] + [len(p['V']) for p in s.parts])
        s.T = np.concatenate([p['T'] + k for p, k in zip(s.parts, n)])
        s.part = np.concatenate([[p['name']] * len(p['T']) for p in s.parts])

    # --- the collar ---
    def collar(s):
        """A collar that stands behind the neck and falls outwards to a point on each side. "keys": how far round it is (0 the front end, 1 the middle of the back), the way from its seam to the fold, and to its free edge."""
        q = s.q['collar']
        s.c['collar'] = {'round': 0.01}
        Q, _ = s.neckline(96)
        del s.c['collar']
        Q = Q[: len(Q) // 2 + 1].copy()
        Q[-1, 0] = 0
        if 'start' in q:  # its front end runs down the edge of the coat: [x, y] points from below
            G = np.array(q['start'], float)
            Q = np.r_[s.on_front(G), Q]
            l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
            Q = np.stack([np.interp(np.linspace(0, l[-1], 120), l, Q[:, k]) for k in range(3)], 1)
            Q = nd.gaussian_filter1d(Q, 2.5, axis=0, mode='nearest')
            Q[-1, 0] = 0
        L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
        n, m = q.get('columns', 30), q.get('rows', 9)
        u = np.linspace(0, 1, n)
        B = np.stack([np.interp(u * L[-1], L, Q[:, k]) for k in range(3)], 1)
        k = np.array(q['keys'], float)
        f = PchipInterpolator(k[:, 0], k[:, 1:])(u)
        t = np.linspace(0, 1, m)[:, None, None]
        P = B + 2 * t * (1 - t) * f[None, :, :3] + t**2 * f[None, :, 3:]
        P[:, -1, 0] = 0
        lies = q.get('lies', 0.006)
        for _ in range(8):  # it lies on the coat, not in it
            R = P.reshape(-1, 3)
            h = np.maximum(lies * np.repeat(np.minimum(t.ravel() * 3, 1), n) - J.sample(s.F, R), 0)
            P = (R + s.normal(R) * h[:, None] * 0.7).reshape(P.shape)
        P[1:] = nd.gaussian_filter1d(P[1:], 0.8, axis=1, mode='nearest')
        P[:, -1, 0] = 0
        s.sheet(
            'collar',
            P,
            np.broadcast_to(B, P.shape),
            COLLAR,
            COLLAR_IN,
            np.broadcast_to(u, (m, n)),
            np.broadcast_to(t[:, :, 0], (m, n)),
            q.get('thick', 0.004),
            {'u0': 'gold', 'v1': 'gold'},
            outside=lambda P: unit(P - [0, 1.45, -0.03]),
        )

    def on_front(s, X):
        """The coat's front at [x, y]."""
        import trimesh

        M = trimesh.Trimesh(s.V, s.T, process=False)
        h, r, _ = M.ray.intersects_location(np.c_[X, np.full(len(X), 0.6)], np.tile([0, 0, -1.0], (len(X), 1)), multiple_hits=True)
        return np.array([h[r == i][np.argmax(h[r == i, 2])] for i in range(len(X))])

    def sheet(s, name, P, at, box, box_in, u, v, thick, rims, outside, nudge=None, N0=None):
        """A cloth with an outer and an inner side from a grid of points [rows, columns] on her left, and the same on her right. rims: which of its edges are closed (u0, u1, v1), and with what."""
        r, n = P.shape[:2]
        du, dv = np.gradient(P, axis=1), np.gradient(P, axis=0)
        No = unit(np.cross(du, dv))
        flip = (No * outside(P)).sum() < 0
        No = -No if flip else No
        if name in ('collar', 'skirt'):  # the two halves meet in the middle of the back without a crease
            No[:, -1, 0] *= 0 if name == 'collar' else 1
            No = unit(No)
        if N0 is not None:
            No = N0(P, No)
        i = np.arange(r * n).reshape(r, n)
        a, b, c, d = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel()
        T = np.concatenate([np.c_[a, b, c], np.c_[a, c, d]])
        g = np.cross(P.reshape(-1, 3)[T[:, 1]] - P.reshape(-1, 3)[T[:, 0]], P.reshape(-1, 3)[T[:, 2]] - P.reshape(-1, 3)[T[:, 0]])
        T = T[:, ::-1] if (g * No.reshape(-1, 3)[T[:, 0]]).sum() < 0 else T
        I = P - No * thick
        flat = lambda a: np.asarray(a).reshape(-1, a.shape[-1]).astype(float)
        edge = {'u0': i[:, 0], 'u1': i[:, -1], 'v1': i[-1]}
        for sg in (1, -1):
            m = np.array([sg, 1, 1.0])
            f = (lambda T: T) if sg > 0 else (lambda T: T[:, ::-1])
            s.add(name, flat(P) * m, f(T), box_uv(box, u.ravel(), v.ravel()), flat(No) * m, flat(at) * m)
            s.add(name + '_in', flat(I) * m, f(T[:, ::-1]), box_uv(box_in, u.ravel(), v.ravel()), -flat(No) * m, flat(at) * m)
            for k, col in rims.items():
                e = edge[k]
                if k == 'u1':
                    e = e[s.slit_rows]
                A, B = flat(P)[e], flat(I)[e]
                h = len(e)
                q = np.arange(h - 1)
                t = np.concatenate([np.c_[q, q + 1, q + h + 1], np.c_[q, q + h + 1, q + h]])
                mid = flat(P)[i[:, 1] if k == 'u0' else i[:, -2][s.slit_rows] if k == 'u1' else i[-2]]
                o = unit(A - mid)
                X = np.r_[A, B]
                g = np.cross(X[t[:, 1]] - X[t[:, 0]], X[t[:, 2]] - X[t[:, 0]])
                t = t[:, ::-1] if (g * o[t[:, 0] % h]).sum() < 0 else t
                s.add('edge', X * m, f(t), flat_uv(col, 2 * h), np.r_[o, o] * m, np.r_[flat(at)[e], flat(at)[e]] * m)

    # --- the tails ---
    def ring(s, y, p, smooth=True):
        """The coat's outline at height y: p runs from the front edge (0) to the middle of the back (1), even in length."""
        W, xe, ze, zb, zc = [float(s.at_y(k, y)) for k in range(1, 6)]
        a = np.arcsin(min(xe / W, 0.985))
        rf = (ze - zc) / np.cos(a)
        th = a + np.linspace(0, 1, 240) * (np.pi - a)
        X = np.stack([W * np.sin(th), zc + np.where(th < np.pi / 2, rf, zc - zb) * np.cos(th)], 1)
        k = float(S(s.c['hem'] - 0.09, s.c['hem'] + 0.01, y))
        if k > 0:  # near the waist it takes over the outline of the upper part
            d = X - [0, zc]
            r = np.linalg.norm(d, axis=1)
            d = d / r[:, None]
            g = np.arange(0.03, 0.36, 0.002)
            Q = np.stack([d[:, :1] * g, np.full((240, len(g)), y), zc + d[:, 1:] * g], -1)
            v = J.sample(s.F, Q.reshape(-1, 3)).reshape(240, -1)
            up = (v[:, :-1] < 0) & (v[:, 1:] >= 0)
            i = np.where(up.any(1), up.argmax(1), -1)
            v0, v1 = v[np.arange(240), i], v[np.arange(240), i + 1]
            f = np.where(i >= 0, g[i] + 0.002 * (-v0) / (v1 - v0 + 1e-9), r)
            f = nd.gaussian_filter1d(np.where((f > 0) & (np.abs(f - r) < 0.12), f, r), 3, mode='nearest')
            X = [0, zc] + d * (r * (1 - k) + f * k)[:, None]
        L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]
        x, z = [np.interp(np.asarray(p) * L[-1], L, X[:, j]) for j in (0, 1)]
        return np.stack([x, np.full(np.shape(p), y), z], -1)

    def skirt(s):
        q = s.q['tails']
        n, r = q.get('columns', 30), q.get('rows', 20)
        p = np.linspace(0, 1, n)
        h = np.array(q['hem'], float)
        hem = PchipInterpolator(h[:, 0], h[:, 1])(p)
        t = np.linspace(0, 1, r)
        top = s.c['hem'] + 0.014
        Y = top + (hem - top) * t[:, None]
        yy = np.linspace(hem.min() - 0.001, top + 0.001, 90)
        R_ = np.stack([s.ring(y, p) for y in yy])  # [height, p]
        P = np.stack([np.stack([np.interp(Y[:, j], yy, R_[:, j, k]) for j in range(n)], 1) for k in range(3)], -1)
        P[..., 1] = Y
        flat = np.gradient(P, axis=1)
        out = unit(np.stack([flat[..., 2], 0 * flat[..., 0], -flat[..., 0]], -1))
        out *= np.sign((out * (P - [0, 0, -0.05])).sum(-1, keepdims=True))
        w = q['waves']
        s.wave = lambda p: np.cos(2 * np.pi * (w['count'] * p + w.get('shift', 0)))
        deep = w['deep'] * S(0.15, 1.0, t)[:, None] ** 1.2
        P = P + out * (deep * s.wave(p))[..., None]
        # never closer to her than "clear"
        f = s.w.T[~s.w.hd[s.w.T].all(1) & (s.w.isarm[s.w.T].sum(1) == 0)]
        sd = igl.signed_distance(P.reshape(-1, 3), s.w.V, f.astype(np.int64), sign_type=igl.SIGNED_DISTANCE_TYPE_FAST_WINDING_NUMBER)[
            0
        ].reshape(P.shape[:2])
        need = np.maximum(q.get('clear', 0.012) - sd, 0) * (Y < s.c['hem'] - 0.02)
        print('tails: nearest to the body %.3f m, moved out by at most %.3f m' % (sd[Y < s.c['hem']].min(), need.max()))
        need = np.maximum(nd.gaussian_filter(nd.maximum_filter(need, 5), 1.5), need)
        P = P + out * need[..., None]
        g = q['slit']
        open_ = S(g['from'], h[-1, 1], Y) if False else np.clip((g['from'] - Y) / (g['from'] - h[-1, 1]), 0, 1)
        P[..., 0] = np.maximum(P[..., 0], 0)
        P[:, -1, 0] = 0
        P[..., 0] += g['gap'] * open_ * S(0.80, 1.0, p)
        s.slit_rows = np.nonzero(Y[:, -1] < g['from'] + 0.03)[0]
        P -= (out * 0.0025) * (1 - S(top - 0.030, top - 0.012, Y))[..., None] * 0 + out * 0.0025 * S(top - 0.018, top - 0.004, Y)[..., None]
        s.P_, s.t_, s.p_ = P, t, p

        def like_above(P, No):
            k = S(top - 0.07, top - 0.02, P[..., 1])[..., None]
            F = s.normal(P.reshape(-1, 3)).reshape(P.shape)
            No = unit(No * (1 - k) + F * k)
            No[:, -1, 0] = 0
            return unit(No)

        u, v = np.broadcast_to(p, Y.shape), np.broadcast_to(t[:, None], Y.shape)
        s.sheet(
            'skirt',
            P,
            P,
            SKIRT,
            INNER,
            u,
            v,
            s.c.get('thick', 0.005),
            {'u0': 'gold', 'v1': 'gold', 'u1': 'cloth'},
            outside=lambda P: P - [0, 1, -0.05] - (P - [0, 1, -0.05]) * [0, 1, 0],
            N0=like_above,
        )
        s.join()

    def links(s):
        """The names of a chain's bones. The game looks for the first by "_1" and for the last by "_3" and takes all that hang between them."""
        n = len(s.q['tails']['joints']) - 1
        return ['1'] + [f'2{chr(97 + k)}' for k in range(n - 2)] + ['3']

    def chains(s):
        """The joints of the tails: {name: (place, parent)}, every chain with its bones and the end of the last one."""
        q = s.q['tails']
        out = {}
        for sg, side in ((1, 'l'), (-1, 'r')):
            for i, p in enumerate(q['chains']):
                P = [s.ring(y, p) for y in q['joints']]
                for k, d in enumerate(
                    q.get('inside', [])
                ):  # the game keeps the bones off the legs, not the cloth: bones nearer to the leg leave room for the boot
                    leg = np.array([np.interp(P[k][1], [0.11, 0.51, 0.96], [0.151, 0.128, 0.098]), P[k][1], -0.04])
                    P[k] = P[k] + unit(leg - P[k]) * d
                P = [v * [sg, 1, 1] for v in P]
                N = s.links()
                for k, n in enumerate(N):
                    out[f'coat_{side}{i}_{n}'] = (P[k], P[k + 1], 'pelvis' if k == 0 else f'coat_{side}{i}_{N[k - 1]}')
        return out

    def all_weights(s, n0):
        names = list(s.w.names)
        W = s.weights()
        ix = {k: i for i, k in enumerate(names)}
        # the cloth over the hips goes with the hips, never with one thigh
        for k in ('thigh_l', 'thigh_r', 'calf_l', 'calf_r'):
            W[:, ix['pelvis']] += W[:, ix[k]]
            W[:, ix[k]] = 0
        arm = [ix[k] for k in names if k.startswith(('upperarm', 'lowerarm', 'hand', 'clavicle'))]
        m = np.zeros(len(W), bool)
        m[n0:] = True
        W[np.ix_(m, arm)] = 0
        W /= W.sum(1, keepdims=True)
        s.bones = s.chains()
        q = s.q['tails']
        C = np.zeros((len(W), len(s.bones)))
        bi = {k: i for i, k in enumerate(s.bones)}
        Yj = np.array(q['joints'], float)
        mid = (Yj[:-1] + Yj[1:]) / 2
        N = s.links()
        pc = np.array(q['chains'], float)
        for a in np.nonzero(m)[0]:
            x, y, z = s.at[a]
            side = 'l' if x > 0 or (abs(x) < 1e-9 and s.half_l[a]) else 'r'
            p = s.p_of[a]
            i = np.clip(np.searchsorted(pc, p) - 1, 0, len(pc) - 2)
            f = np.clip((p - pc[i]) / (pc[i + 1] - pc[i]), 0, 1)
            k = np.clip(np.searchsorted(-mid, -y) - 1, 0, len(mid) - 2)
            g = np.clip((mid[k] - y) / (mid[k] - mid[k + 1]), 0, 1)
            other = 'r' if side == 'l' else 'l'
            # above the slit the two halves are one cloth
            share = 0.5 * np.clip((p - pc[-1] + 0.10) / (1 - pc[-1] + 0.10), 0, 1) * S(q['slit']['from'] - 0.16, q['slit']['from'], y)
            for sd, w_ in ((side, 1 - share), (other, share)):
                for ci, wc in ((i, 1 - f), (i + 1, f)):
                    for bk, wb in ((k, 1 - g), (k + 1, g)):
                        if w_ * wc * wb > 0:
                            C[a, bi[f'coat_{sd}{ci}_{N[bk]}']] += w_ * wc * wb
        k = (S(Yj[0] + 0.10, Yj[0] - 0.04, s.at[:, 1]) * m)[:, None]
        return np.c_[W * (1 - k), C * k], names + list(s.bones)

    def add(s, name, V, T, UV, No, at=None):
        super().add(name, V, T, UV, No, at)
        s.parts[-1]['p'] = np.full(len(V), np.nan)

    def weights(s):
        # where each point of the tails is round her, and on which side
        K = {}
        for sg in (1, -1):
            K[sg] = cKDTree(s.P_.reshape(-1, 3) * [sg, 1, 1])
        s.half_l = np.concatenate([np.full(len(q['V']), q['N'][:, 0].mean() > 0) for q in s.parts])
        pp = np.broadcast_to(s.p_, s.P_.shape[:2]).ravel()
        s.p_of = np.where(s.at[:, 0] >= 0, pp[K[1].query(s.at)[1]], pp[K[-1].query(s.at)[1]])
        return super().weights()

    # --- what of her it hides ---
    def hidden(s):
        """The faces of the body that no one sees under the coat."""
        V, T = s.w.V, s.w.T
        v = J.sample(s.F, V)
        y = V[:, 1]
        a = s.w.along(V) / s.w.L
        arm = s.w.isarm
        q = s.q.get('hide', {})
        h = (v < -0.004) & ~s.w.hd
        trunk = (
            (y > s.c['hem'] + 0.03)
            & (y < s.line(V) - 0.035)
            & ((np.abs(V[:, 0]) > s.at_y(2, y) + q.get('front', 0.03)) | (V[:, 2] < q.get('back', -0.05)))
        )
        h &= np.where(arm, a < s.c['cuff'] - q.get('cuff', 0.10), trunk)
        return h[T].all(1)


# --- the picture ---
class Painter:
    def __init__(s, c):
        s.c = c
        s.q = c.q
        s.casts = {}

    def cast(s, v, x, y):
        """The shade drawn by numbers: "folds" has for front, back and side closed "shapes" and pointed "wedges" [from x, y, to x, y, width], seen from that side on her left half."""
        k, x0, y0 = 2000, 0.3, 1.6
        if v not in s.casts:
            q = s.q['folds'].get(v, {})
            m = np.zeros((int(1.5 * k), int(0.7 * k)), np.uint8)
            P = [np.array(p, float) for p in q.get('shapes', [])]
            for ax, ay, bx, by, w in q.get('wedges', []):
                t = np.linspace(0, 1, 24)[:, None]
                A, E = np.array([ax, ay]), np.array([bx - ax, by - ay])
                n = np.array([-E[1], E[0]]) / np.linalg.norm(E)
                C = A + E * t + n * 0.10 * np.linalg.norm(E) * np.sin(np.pi * t)
                h = n * w / 2 * np.clip(np.minimum(t / 0.12, 1) ** 0.6 * (1 - t) ** 0.8, 0, 1)
                P.append(np.r_[C + h, (C - h)[::-1]])
            for p in P:
                one = np.zeros_like(m)
                cv2.fillPoly(one, [np.round(np.c_[(p[:, 0] + x0) * k, (y0 - p[:, 1]) * k] * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
                m = np.maximum(m, one)
            s.casts[v] = cv2.GaussianBlur(m.astype(np.float32) / 255, (0, 0), 1.2)
        return nd.map_coordinates(s.casts[v], [(y0 - y) * k, (x + x0) * k], order=1, mode='constant')

    def strokes(s):
        """Every line of the style as points on the outer side of her left half."""
        import trimesh

        c = s.c
        m = np.isin(c.part, ['trunk', 'skirt', 'sleeve_l'])
        M = trimesh.Trimesh(c.V, c.T[m], process=False)
        out = []
        for l in s.q['lines']:
            P = []
            for view, x, y in l['points']:
                z = -1 if view == 'back' else 1
                D = [0, 0, -z] if view != 'side' else [-1, 0, 0]
                O = [x, y, 0.8 * z] if view != 'side' else [0.8, y, x]
                h = M.ray.intersects_location([O], [D], multiple_hits=True)[0]
                if not len(h):
                    raise SystemExit(f'coat: no cloth at {view} {x} {y}')
                P.append(h[np.argmin(np.linalg.norm(h - O, axis=1))])
            P = np.array(P)
            n = 60
            Q = np.concatenate([a + (b - a) * np.linspace(0, 1, n, endpoint=False)[:, None] for a, b in zip(P, P[1:])] + [P[-1:]])
            t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
            k = np.linspace(0, t[-1], int(t[-1] / 0.0015) + 2)
            Q = np.stack([np.interp(k, t, Q[:, i]) for i in range(3)], 1)
            if l.get('round', 1):
                Q = nd.gaussian_filter1d(Q, 2.0 * l.get('round', 1), axis=0, mode='nearest')
            for _ in range(2):
                Q = M.nearest.on_surface(Q)[0]
            out.append((l, Q))
        return out

    def paint(s):
        c, q = s.c, s.q
        C = {k: np.array(v, float) for k, v in q['colours'].items()}
        side = np.zeros(len(c.T), bool)
        side[:] = c.N[c.T].mean(1)[:, 0] * 0 + c.V[c.T][:, :, 0].mean(1) > 0
        use = np.isin(c.part, ['trunk', 'sleeve_l', 'skirt', 'skirt_in', 'collar', 'collar_in']) & side
        T = c.T[use]
        part = c.part[use]
        uv = c.UV[T]
        K = 1
        I, B, _ = raster(np.stack([uv[:, :, 0] * N * K, (1 - uv[:, :, 1]) * N * K], -1), (N * K, N * K))
        on = I >= 0
        ti = I[on]
        b = B[on][:, :, None]
        P = (c.V[T[ti]] * b).sum(1)
        No = unit((c.N[T[ti]] * b).sum(1))
        pt = part[ti]
        x, y, z = P.T
        f, r, l = s.cast('front', x, y), s.cast('back', x, y), s.cast('side', z, y)
        nz = No[:, 2]
        kf, kb = S(0.25, 0.60, nz), S(0.25, 0.60, -nz)
        g = f * kf + r * kb + l * (1 - kf - kb)
        # the sleeve lies along the drawn arm
        m = pt == 'sleeve_l'
        a = c.w.along(P[m])
        phi = c.around(P[m])
        xa = project.body(c.id)['joints']['shoulder_x'] + a
        t = np.abs(phi - 0.5) * 2
        ring = 2 * np.pi * 0.052
        gs = S(0.0, 1.0, (t - 0.86 - 0.05 * np.sin(xa * 41) * np.sin(xa * 17 + 1)) * ring / 0.004)
        for x0, p0, x1, p1, wd in q[
            'sleeve_folds'
        ]:  # pointed folds over the sleeve, from the underside: [along the arm, round it] to the same, and how wide
            A_, E_ = np.array([x0, p0 * ring]), np.array([x1, p1 * ring]) - [x0, p0 * ring]
            X_ = np.stack([xa, phi * ring], 1) - A_
            le = np.linalg.norm(E_)
            u_ = X_ @ E_ / le**2
            side_ = np.abs(X_ @ np.array([-E_[1], E_[0]]) / le - 0.10 * le * np.sin(np.pi * np.clip(u_, 0, 1)))
            gs = np.maximum(gs, np.clip((wd / 2 * np.clip(1 - u_, 0, 1) ** 0.8 - side_) / 0.0016 + 0.5, 0, 1) * (u_ > 0) * (u_ < 1))
        g[m] = gs
        # thin wedges of shade in the valleys of the tails, widest at the hem
        sk = np.isin(pt, ['skirt', 'skirt_in'])
        q2 = (uv[ti] * b).sum(1)
        pu = np.where(pt == 'skirt', (q2[:, 0] * N - SKIRT[0] - 2) / (SKIRT[2] - 4), (q2[:, 0] * N - INNER[0] - 2) / (INNER[2] - 4))
        pv = np.where(
            pt == 'skirt', ((1 - q2[:, 1]) * N - SKIRT[1] - 2) / (SKIRT[3] - 4), ((1 - q2[:, 1]) * N - INNER[1] - 2) / (INNER[3] - 4)
        )
        w = q['tails']['waves']
        fr = (w['count'] * pu + w.get('shift', 0)) % 1  # .5 is the bottom of a valley
        no = np.floor(w['count'] * pu + w.get('shift', 0)).astype(int) % 8
        top = np.array(w['tops'])[no % len(w['tops'])]
        half = w['wide'] * np.clip((pv - top) / (1 - top), 0, 1) ** 0.8
        lean = (fr - 0.5 - w.get('lean', 0.05) * (1 - pv)) / np.maximum(half, 1e-4)
        g = np.where(
            sk & (half > 0),
            np.maximum(g * np.where(pt == 'skirt_in', 0, 1), np.clip(0.5 + (1 - np.abs(lean)) * half * 18, 0, 1)),
            np.where(pt == 'skirt_in', 0, g),
        )
        k = S(0.40, 0.60, g)[:, None]
        cloth = C['cloth'] * (1 - k) + C['cloth_shade'] * k
        red = C['lining'] * (1 - k) + C['lining_shade'] * k
        kk = S(q.get('inside_dark', [0.86, 0.80])[1], q.get('inside_dark', [0.86, 0.80])[0], y)[:, None]
        red = red * (1 - kk) + C['lining_shade'] * kk
        out = np.where((pt == 'skirt_in')[:, None], red, cloth)
        out = np.where((pt == 'collar_in')[:, None], C['cloth_shade'] * 0.45 + C['cloth'] * 0.55, out)
        ro = np.full(len(out), 0.92)
        px = 1 / 1400

        def band(d, width, colour, beside=0.0017):
            """A strip of gold with a dark line on both sides. d: metres from its middle."""
            nonlocal out, ro
            e = np.clip((width / 2 + beside - d) / px + 0.5, 0, 1)[:, None]
            out = out * (1 - e) + C['line'] * e
            e = np.clip((width / 2 - d) / px + 0.5, 0, 1)[:, None]
            col = C[colour]
            if colour == 'gold':
                col = C['gold'] * (1 - k * 0.8) + C['gold_shade'] * k * 0.8
            out = out * (1 - e) + col * e
            ro = ro * (1 - e[:, 0]) + (0.55 if colour == 'gold' else 0.92) * e[:, 0]

        outer = np.isin(pt, ['trunk', 'skirt'])
        far = np.full(len(P), 9.0)
        for l, Q in s.strokes():
            d = far.copy()
            on_ = outer | (pt == 'sleeve_l') if l.get('sleeve') else outer
            d[on_] = cKDTree(Q).query(P[on_], distance_upper_bound=0.06, workers=8)[0]
            if l.get('colour', 'gold') == 'line':
                e = np.clip((l['width'] / 2 - d) / px + 0.5, 0, 1)[:, None]
                out = out * (1 - e) + C['line'] * e
            else:
                band(d, l['width'], l.get('colour', 'gold'))
        # the front edge below the lapel, and the hem
        E = np.stack([s.c.P_[:, 0]])[0]
        gy = np.arange(s.c.c['hem'] - 0.01, q['edge_from'], 0.004)
        U_ = np.array([s.c.ring(h_, np.array([0.0]))[0] for h_ in gy]) if len(gy) else np.zeros((0, 3))
        dens = lambda Q: np.concatenate(
            [a_ + (b_ - a_) * np.linspace(0, 1, 24, endpoint=False)[:, None] for a_, b_ in zip(Q, Q[1:])] + [Q[-1:]]
        )
        F_ = np.concatenate([dens(E), dens(U_[::1]) if len(U_) else U_])
        d = far.copy()
        d[outer] = cKDTree(F_).query(P[outer], distance_upper_bound=0.06, workers=8)[0]
        hq = far.copy()
        hq[pt == 'skirt'] = cKDTree(dens(s.c.P_[-1])).query(P[pt == 'skirt'], distance_upper_bound=0.06, workers=8)[0]
        band(np.minimum(np.abs(d - q['edge'] / 2), far), q['edge'], 'gold')
        band(np.abs(hq - q['hem_band'] / 2), q['hem_band'], 'gold')
        e = (np.minimum(d, 9) < q['edge'] - 0.001) & (hq < q['hem_band'] + 0.002)
        out[e] = C['gold']
        # stripes round the cuff
        if 'cuff_stripes' in q:
            u_ = np.full(len(P), 9.0)
            u_[m] = c.c['cuff'] * c.w.L - a
            for at_, wd in q['cuff_stripes']:
                band(np.abs(u_ - at_), wd, 'gold')
            e = np.clip((0.0009 - np.abs(u_ - q['cuff_turn'])) / px + 0.5, 0, 1)[:, None]
            out = out * (1 - e) + C['line'] * e
        # the armhole
        sm = np.full(len(P), 9.0)
        i = np.isin(pt, ['trunk', 'sleeve_l']) & (P[:, 1] > 1.2)
        sm[i] = np.abs(c.seam(P[i]))
        e = np.clip((0.0010 - sm) / px + 0.5, 0, 1)[:, None] * 0.85
        out = out * (1 - e) + C['line'] * e
        # the collar: gold along its free edge and its front end, a star near the point
        for nm, box in (('collar', COLLAR), ('collar_in', COLLAR_IN)):
            i = np.nonzero(pt == nm)[0]
            g_ = s.c.parts[[p_['name'] for p_ in s.c.parts].index(nm)]
            z_ = q['collar']
            n_, r_ = z_.get('columns', 30), z_.get('rows', 9)
            G = g_['V'].reshape(r_, n_, 3)
            d = np.minimum(cKDTree(dens(G[-1])).query(P[i])[0], cKDTree(dens(G[:, 0])).query(P[i])[0])
            o = np.full(len(P), 9.0)
            o[i] = np.abs(d - z_['edge'] / 2)
            band(o, z_['edge'], 'gold')
            cn = d < z_['edge'] - 0.0012
            out[i[cn]] = C['gold'] * 1.0
            if 'star' in z_:
                su, sv, sr, st = z_['star']
                iu, iv = su * (n_ - 1), sv * (r_ - 1)
                f0 = lambda a_, b_: np.array([nd.map_coordinates(G[..., k_], [[b_], [a_]], order=1)[0] for k_ in range(3)])
                c0 = f0(iu, iv)
                e1 = unit(f0(iu - 1, iv) - f0(iu + 1, iv))  # towards the front end
                e2 = f0(iu, iv + 0.5) - f0(iu, iv - 0.5)
                e2 = unit(e2 - e1 * (e1 @ e2))
                X_ = np.stack([(P[i] - c0) @ e1, (P[i] - c0) @ e2], 1)
                star(out, i, X_, sr, st, C, px)
        alb = np.zeros((N * K, N * K, 3), np.float32)
        alb[on] = out
        rr = np.full((N * K, N * K), 0.92, np.float32)
        rr[on] = ro
        for k_, (x0, y0) in FLAT.items():
            alb[y0 * K : (y0 + 50) * K, x0 * K : (x0 + 50) * K] = C[k_]
            on[y0 * K : (y0 + 50) * K, x0 * K : (x0 + 50) * K] = True
        j = nd.distance_transform_edt(~on, return_distances=False, return_indices=True)
        alb = cv2.resize(alb[j[0], j[1]], (N, N), interpolation=cv2.INTER_AREA)
        rr = cv2.resize(rr[j[0], j[1]], (N // 2, N // 2), interpolation=cv2.INTER_AREA)
        return np.clip(alb, 0, 255).astype(np.uint8), np.stack([0 * rr, rr * 255, 0 * rr + 128], -1).astype(np.uint8)


def star(out, i, X, r, turn, C, px):
    """A five-pointed star with a dark line round it, one half of every point lighter."""
    a = np.radians(turn) + np.arange(10) * np.pi / 5
    rad = np.where(np.arange(10) % 2 == 0, 1.0, 0.42)
    G = np.stack([np.sin(a), np.cos(a)], 1) * rad[:, None] * r
    k = 40 / r
    sz = 120
    f = lambda P: np.round((P * k + sz / 2) * 16).astype(np.int32)
    m = np.zeros((sz, sz), np.uint8)
    cv2.fillPoly(m, [f(G)], 255, cv2.LINE_AA, 4)
    L = np.zeros((sz, sz), np.uint8)
    for j in range(0, 10, 2):
        cv2.fillPoly(L, [f(np.stack([G[j], G[j + 1], [0, 0]]))], 255, cv2.LINE_AA, 4)
    O = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(0.0016 * k) + 1,) * 2))
    for im, col in ((O, C['line']), (m, C['gold']), (np.minimum(L, m), C['gold_light'])):
        e = nd.map_coordinates(im.astype(np.float32) / 255, [X[:, 1] * k + sz / 2, X[:, 0] * k + sz / 2], order=1, cval=0)[:, None]
        out[i] = out[i] * (1 - e) + col * e


def loose_parts(c):
    """Buttons, shoulder boards and the like, laid on the coat in her rest pose."""
    import trimesh
    from tools import trim

    m = np.isin(c.part, ['trunk', 'skirt', 'sleeve_l', 'sleeve_r'])
    k = trim.Skin.__new__(trim.Skin)
    vn = c.N
    k.b = types.SimpleNamespace(V=c.V, T=c.T[m], vn=vn)
    k.mesh = k.cloth = k.torso = trimesh.Trimesh(c.V, c.T[m], process=False)
    trim.Parts(c.id + '_coat', {'colours': c.q['colours'], 'parts': c.q['parts']}, k).done()


def trim_weights(q, V, W):
    """The weights of the loose parts: those of the cloth under each spot, one set for a stiff piece."""
    d, i = cKDTree(V).query(q['A'], k=8)
    w = np.exp(-((d / (d[:, :1] + 0.006)) ** 2))
    Wt = (W[i] * (w / w.sum(1, keepdims=True))[..., None]).sum(1)
    for g in np.unique(q['stiff'][q['stiff'] > 0]):
        m = q['stiff'] == g
        Wt[m] = Wt[m].mean(0)
    return Wt


def main(id, look=None):
    c = Coat(id)
    os.makedirs('work/coat', exist_ok=True)
    o = [(k, *v) for k, v in c.bones.items()]
    np.savez(
        f'work/coat/{id}.npz',
        V=c.V,
        N=J.unit2(c.N),
        UV=c.UV,
        T=c.T,
        W=c.W,
        names=np.array(c.names),
        part=c.part,
        hidden=c.hidden(),
        parts=bool(c.q.get('parts')),
        bone=np.array([a[0] for a in o]),
        head=np.array([a[1] for a in o]),
        tail=np.array([a[2] for a in o]),
        parent=np.array([a[3] for a in o]),
    )
    alb, mr = Painter(c).paint()
    cv2.imwrite(f'work/look/coat_{id}.png', alb[..., ::-1])
    cv2.imwrite(f'work/look/coat_mr_{id}.png', mr)
    if c.q.get('parts'):
        loose_parts(c)
    print(
        id,
        'coat: triangles',
        len(c.T),
        {k: int((c.part == k).sum()) for k in np.unique(c.part)},
        'hides',
        int(c.hidden().sum()),
        'faces of the body',
    )


if __name__ == '__main__':
    main(*sys.argv[1:3])
