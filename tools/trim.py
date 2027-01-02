"""The loose parts of a character's clothes, modelled from numbers: standing collar, belt, buckle, buttons, cords, a ribbon bar. trim.py male_kuze [look.png]
They are a mesh of their own with a picture of their own, and every part moves with the cloth it lies on. "trim" in pilots/<body>/<name>.json, or in an outfit of body.json, lists them in metres of the T-pose; "both" repeats a part on the other side.
Writes work/trim/<pilot>.npz (points, normals, texture places, triangles, and the spot on the body each point holds on to) and work/look/trim_<pilot>.png, trim_mr_<pilot>.png."""

import sys, os, numpy as np, cv2

sys.path.insert(0, __file__.rsplit('/', 2)[0])
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from tools import project
from tools.raster import Body

N = 2048  # the picture
PX = 2600  # its pixels per metre of cloth
unit = lambda a: a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-12)


class Sheet:
    """The picture, filled from the top in rows. Everything is drawn four times as large."""

    S = 4

    def __init__(s, colours):
        s.im = np.zeros((N, N, 3), np.uint8)
        s.ro = np.full((N, N), 0.9, np.float32)
        s.x = s.y = 4
        s.h = 0
        s.c = {k: np.array(v, float) for k, v in colours.items()}

    def place(s, w, h, paint, rough=0.9):
        """w, h in pixels. paint(canvas, scale) draws on a canvas in RGB. Returns the box in texture places."""
        w, h = int(np.ceil(w)), int(np.ceil(h))
        if s.x + w + 4 > N:
            s.x, s.y, s.h = 4, s.y + s.h + 8, 0
        assert s.y + h + 4 <= N and w + 8 <= N, 'trim: the picture is full'
        c = np.zeros((h * s.S, w * s.S, 3), np.uint8)
        c = paint(c, s.S)
        p = cv2.resize(c, (w, h), interpolation=cv2.INTER_AREA)
        b = 4
        s.im[s.y - b : s.y + h + b, s.x - b : s.x + w + b] = cv2.copyMakeBorder(p, b, b, b, b, cv2.BORDER_REPLICATE)
        s.ro[s.y - b : s.y + h + b, s.x - b : s.x + w + b] = rough
        box = np.array([s.x, s.y, w, h], float)
        s.x += w + 8
        s.h = max(s.h, h)
        return lambda u, v: np.stack([(box[0] + np.asarray(u) * box[2]) / N, 1 - (box[1] + np.asarray(v) * box[3]) / N], -1)


class Skin:
    """The cloth of the body the parts lie on."""

    def __init__(s, id):
        import trimesh

        b = s.b = Body(id)
        lab = b.d['lab'][b.TF]
        s.mesh = trimesh.Trimesh(b.V, b.T, process=False)
        s.cloth = trimesh.Trimesh(b.V, b.T[~b.d['isheadF'][b.TF]], process=False)
        t = np.array([l[:5] == 'torso' or l[:3] == 'leg' for l in lab])
        s.torso = trimesh.Trimesh(b.V, b.T[t], process=False)

    def hit(s, O, D, mesh=None):
        """The outermost point of the cloth along each ray, and its normal."""
        m = mesh or s.cloth
        O, D = np.broadcast_arrays(np.atleast_2d(O).astype(float), np.atleast_2d(D).astype(float))
        P, r, f = m.ray.intersects_location(O, D, multiple_hits=True)
        d = np.linalg.norm(P - O[r], axis=1)
        at = np.full((len(O), 3), np.nan)
        no = np.zeros((len(O), 3))
        for i in np.argsort(-d):  # the nearest to the eye is written last
            at[r[i]], no[r[i]] = P[i], s.smooth(m, f[i], P[i])
        return at, no

    def smooth(s, m, f, p):
        t = m.faces[f]
        V = m.vertices[t]
        w = 1 / (np.linalg.norm(V - p, axis=1) + 1e-4)
        return unit((s.b.vn[t] * w[:, None]).sum(0))

    def front(s, X, side='front'):
        """The cloth at [x, y] seen from the front or the back, or at [x, z] seen from above."""
        X = np.atleast_2d(np.array(X, float))
        if side == 'top':
            return s.hit(np.c_[X[:, 0], np.full(len(X), 1.9), X[:, 1]], [0, -1, 0])
        z = 1 if side == 'front' else -1
        O = np.c_[X[:, 0], X[:, 1], np.full(len(X), 0.6 * z)]
        return s.hit(O, [0, 0, -z])


class Parts:
    def __init__(s, id, q=None, skin=None):
        s.id = id
        s.skin = skin or Skin(id)
        q = q or project.trim(id)
        s.q = q
        s.sheet = Sheet(q['colours'])
        s.P, s.A, s.UV, s.T, s.C = [], [], [], [], []
        s.n = 0
        s.R, s.H = [], []
        for k, p in enumerate(q['parts']):
            f = getattr(s, p['kind'])
            for sg in (1, -1) if p.get('both') else (1,):
                a = s.n
                f(p, sg)
                s.R.append(np.full(s.n - a, 2 * k + (sg < 0) + 1 if p.get('stiff') else 0))
                s.H.append(np.full(s.n - a, p['kind'] in ('headband', 'plate', 'guard')))

    def add(s, P, A, UV, T, crease=40):
        """A: the spot on the body that carries the point."""
        s.P.append(np.asarray(P, float))
        s.A.append(np.broadcast_to(A, np.shape(P)).astype(float))
        s.UV.append(np.asarray(UV, float))
        s.T.append(np.asarray(T, int) + s.n)
        s.C.append(np.full(len(T), float(crease)))
        s.n += len(P)

    def grid(s, P, A, uv, crease=40, flip=False, inside=None):
        """A sheet of points [rows, columns, 3]. inside: points it turns its back to."""
        if inside is not None:
            n = np.cross(P[:-1, 1:] - P[:-1, :-1], P[1:, 1:] - P[:-1, 1:])
            flip = (n * (P - inside)[:-1, :-1]).sum() < 0
        h, w = P.shape[:2]
        i = np.arange(h * w).reshape(h, w)
        a, b, c, d = [k.ravel() for k in (i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1])]
        T = np.r_[np.c_[a, b, c], np.c_[a, c, d]]
        s.add(P.reshape(-1, 3), np.broadcast_to(A, P.shape).reshape(-1, 3), uv.reshape(-1, 2), T[:, ::-1] if flip else T, crease)

    # ---- parts
    def collar(s, q, sg):
        """A standing collar: a wall with a round upper edge, from one front end round the neck to the other."""
        C = s.sheet.c
        n, a0 = q.get('columns', 64), q.get('gap', [0.001, 0.004])
        t = np.linspace(0, 1, n)

        def line(e, gap):
            a = np.linspace(0, 2 * np.pi, 721)
            k = (1 + np.cos(a)) / 2
            pw = q.get('rise', 1.0)
            (y0, z0), (y1, z1) = e['front'], e['back']
            R = np.stack([e['x'] * np.sin(a), y1 + (y0 - y1) * k**pw, z1 + (z0 - z1) * k], 1)
            L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(R, axis=0), axis=1))]
            u = gap + t * (L[-1] - 2 * gap)
            return np.stack([np.interp(u, L, R[:, j]) for j in range(3)], 1), L[-1]

        lo, _ = line(q['base'], a0[0])
        hi, _ = line(q['top'], a0[1])
        up = unit(hi - lo)
        al = unit(np.gradient((lo + hi) / 2, axis=0))
        out = unit(np.cross(up, al))
        out *= np.sign((out * ((lo + hi) / 2 - [0, 1.5, -0.035])).sum(1, keepdims=True))
        th = q.get('thick', 0.004)
        h = np.linalg.norm(hi - lo, axis=1, keepdims=True)
        bow = q.get('bow', 0.003)
        # profile from the foot outside, over the edge, down inside
        wall = np.linspace(0, 1, 6)
        pr = [(v * h - 0 * h, th / 2 + bow * 4 * v * (1 - v)) for v in wall]
        pr += [(h + np.sin(k) * th / 2, np.cos(k) * th / 2) for k in (np.pi / 4, np.pi / 2, 3 * np.pi / 4)]
        pr += [(v * h, -th / 2 + bow * 4 * v * (1 - v)) for v in wall[::-1]]
        P = np.stack([lo + up * a + out * b for a, b in pr], 0)
        # the length of the profile gives the height in the picture
        le = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=2).mean(1))]
        wide = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[3], axis=0), axis=1))]
        W, Hh = wide[-1], le[-1]
        outer = le[5]

        def paint(c, S):
            k = S * PX
            c[:] = C['cloth']
            X, Y = lambda m: int(round(m * k)), lambda m: int(round(m * k))
            c[Y(le[8]) :] = C.get('lining', C['cloth'])
            sh = C['cloth_shade']
            cv2.rectangle(c, (0, 0), (c.shape[1], Y(0.0065)), sh.tolist(), -1)
            g, l, ln = C['gold'].tolist(), C['gold_light'].tolist(), C['line'].tolist()
            p = q.get('piping', {})
            if p:
                w, i = p['width'], p['in']
                y = outer - i
                f = p.get('ends', i)
                pts = np.array([[X(f), Y(0.0)], [X(f), Y(y)], [X(W - f), Y(y)], [X(W - f), Y(0.0)]])
                cv2.polylines(c, [pts], False, ln, X(w + 0.0016), cv2.LINE_AA)
                cv2.polylines(c, [pts], False, g, X(w), cv2.LINE_AA)
                cv2.polylines(c, [pts + [0, -X(w * 0.2)]], False, l, max(1, X(w * 0.22)), cv2.LINE_AA)
            for x0 in (q['badge']['at'][0], W - q['badge']['at'][0]) if 'badge' in q else ():
                flower(c, X(x0), Y(q['badge']['at'][1]), X(q['badge']['radius']), C)
            return c

        place = s.sheet.place(W * PX, Hh * PX, paint)
        uv = place(np.broadcast_to(wide / W, P.shape[:2]), np.broadcast_to((le / Hh)[:, None], P.shape[:2]))
        base = np.broadcast_to(lo, P.shape)
        s.grid(P, base, uv, 50, inside=np.broadcast_to((lo + hi) / 2 - out * 0, P.shape))
        for j in (0, n - 1):  # the two front ends
            m = len(pr) // 2
            e = P[:, j]
            Q = np.stack([e[: m + 1], e[::-1][: m + 1]], 1)
            s.grid(
                Q,
                np.broadcast_to(lo[j], Q.shape),
                np.stack([place(np.full(m + 1, 0.004 if j == 0 else 0.996), np.linspace(0.05, 0.3, m + 1))] * 2, 1),
                30,
                inside=np.broadcast_to(lo[j] + al[j] * (0.02 if j == 0 else -0.02), Q.shape),
            )

    def belt(s, q, sg):
        C = s.sheet.c
        n = q.get('columns', 72)
        a = np.linspace(0, 2 * np.pi, n + 1)
        y0, h = q['y'], q['height']
        D = np.stack([np.sin(a), 0 * a, np.cos(a)], 1)
        mid = np.array([0, 0, q.get('z', 0.0)])
        # "rise": [[degrees from the front, metres higher]], for a belt that hangs lower in the front
        ris = np.array(q.get('rise', [[0, 0], [180, 0]]), float)
        up = np.interp(np.degrees(np.minimum(a, 2 * np.pi - a)), *ris.T)[:, None] * [0, 1, 0]
        prof = []
        hull = []
        for y in (y0 - h / 2, y0 + h / 2):
            o_ = mid + [0, y, 0] + up
            at, _ = s.skin.hit(o_ + D * 0.6, -D, s.skin.torso)
            r = np.linalg.norm(at - o_, axis=1)
            r = np.nan_to_num(r, nan=np.nanmedian(r))
            from scipy.spatial import ConvexHull

            p = np.c_[D[:, 0] * r, D[:, 2] * r]
            k = p[ConvexHull(p).vertices]
            # the belt is pulled tight: it goes straight over every hollow
            out = np.array([max_ray(k, d[[0, 2]]) for d in D])
            out[:-1] = gaussian_filter1d(out[:-1], 1.2, mode='wrap')
            out[-1] = out[0]
            hull.append(out)
        o, th = q.get('out', 0.0015), q['thick']
        for v, e in ((0.0, 0.0), (0.0, th * 0.75), (0.08, th), (0.5, th), (0.92, th), (1.0, th * 0.75), (1.0, 0.0)):
            r = hull[0] * (1 - v) + hull[1] * v + o + e
            prof.append(mid + [0, y0 - h / 2 + v * h, 0] + up + D * r[:, None])
        P = np.stack(prof)
        wide = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[3], axis=0), axis=1))]
        W = wide[-1]

        def paint(c, S):
            H, L = c.shape[:2]
            k, along = S * PX, L / W
            if 'plates' in q:  # metal, in plates: metres round the belt from the middle of the front to each joint
                mm = lambda t: max(int(t * k), 1)
                c[:] = C['metal']
                xs = sorted([x * along for x in q['plates']] + [L - x * along for x in q['plates']] + [0, L])
                for n_, (x0, x1) in enumerate(zip(xs, xs[1:])):
                    if n_ % 2:
                        c[:, int(x0) : int(x1)] = C['metal'] * 0.55 + C['metal_shade'] * 0.45
                    t = (x1 - x0) * 0.30
                    f = np.array([[x0 + t, 0], [x0 + t * 1.9, 0], [x0 + t * 1.9 - H * 0.5, H], [x0 + t - H * 0.5, H]])
                    cv2.fillPoly(c, [f.astype(np.int32)], C['metal_light'].tolist(), cv2.LINE_AA)
                c[: mm(0.0030)] = C['metal_light']
                c[-mm(0.0075) : -mm(0.0035)] = C['metal_shade']
                c[-mm(0.0035) :] = C['red']
                cv2.line(c, (0, H - mm(0.0035)), (L, H - mm(0.0035)), C['line'].tolist(), mm(0.0010), cv2.LINE_AA)
                for x in xs[1:-1]:
                    cv2.line(c, (int(x), 0), (int(x), H), C['line'].tolist(), mm(0.0013), cv2.LINE_AA)
                for y in (0, H):
                    cv2.line(c, (0, y), (L, y), C['line'].tolist(), mm(0.0020), cv2.LINE_AA)
                return c[::-1].copy()
            c[:] = C['leather']
            e = int(0.0045 * k)
            c[:e] = c[-e:] = C['leather_shade']
            for y in (e, H - e):
                cv2.line(c, (0, y), (L, y), (C['leather_shade'] * 0.55).tolist(), int(0.0011 * k), cv2.LINE_AA)
            # the long soft shine of leather, broken at the sides
            for x0, x1 in q.get('shine', []):
                x0, x1 = int(x0 * L), int(x1 * L)
                t = int(0.008 * k)
                pts = np.array([[x0, int(H * 0.62)], [x1, int(H * 0.62)], [x1 - t, int(H * 0.80)], [x0 - t, int(H * 0.80)]])
                cv2.fillPoly(c, [pts], C['leather_light'].tolist(), cv2.LINE_AA)
            for x in q.get('holes', []):
                for w in (x, W - x) if q.get('holes_both') else (x,):
                    cv2.circle(c, (int((w % W) * along), H // 2), int(0.0022 * k), (C['leather_shade'] * 0.4).tolist(), -1, cv2.LINE_AA)
            for x in q.get('loops', []):  # loops of cloth that hold the belt
                for w in (x, W - x):
                    b = int(0.007 * k)
                    cx = int(w * along)
                    cv2.rectangle(c, (cx - b, 0), (cx + b, H), C['cloth'].tolist(), -1)
                    for d in (-b, b):
                        cv2.line(c, (cx + d, 0), (cx + d, H), C['line'].tolist(), int(0.0013 * k), cv2.LINE_AA)
            return c

        vis = np.linspace(0, 1, len(prof))
        vis = np.array([0.0, 0.03, 0.09, 0.5, 0.91, 0.97, 1.0])
        place = s.sheet.place(min(W * PX, N - 16), h * PX, paint, q.get('rough', 0.6))
        s.grid(
            P,
            P[:1] * 0 + P[3:4],
            place(np.broadcast_to(wide / W, P.shape[:2]), np.broadcast_to(vis[:, None], P.shape[:2])),
            50,
            inside=np.broadcast_to(mid + [0, y0, 0] + up, P.shape),
        )

    def headband(s, q, sg):
        """A metal band over the forehead from ear to ear: "y" its middle and "out" how far it stands off the skin, both by degrees from the front. The picture: an inlay in a dark groove with a plate in the middle, two slanted marks and a clip on each side."""
        from tools import hair_shape

        C = s.sheet.c
        n, body = q.get('columns', 72), project.split(s.id)[0]
        a = np.linspace(-q['reach'], q['reach'], n + 1)
        y = np.interp(np.abs(a), *np.array(q['y'], float).T)
        out = PchipInterpolator(*np.array(q['out'], float).T)(np.abs(a))
        r = np.radians(a)
        X = np.stack([0.1 * np.sin(r), y, -0.014 + 0.1 * np.cos(r)], 1)
        K, _ = hair_shape.onto(body, X, 0 * y)
        K[:, 1] = y
        D = unit(np.stack([np.sin(r), 0 * r, np.cos(r)], 1))
        K = gaussian_filter1d(K, 1.5, axis=0, mode='nearest')
        h, th = q['height'], q['thick']
        tall = h * (1 + q.get('plate', [0, 0])[1] * np.clip((q.get('plate', [0, 0])[0] - np.abs(a)) / 3 + 0.5, 0, 1))
        prof = [(-0.5, 0.0), (-0.5, th * 0.7), (-0.40, th), (0, th), (0.40, th), (0.5, th * 0.7), (0.5, 0.0)]
        P = np.stack([K + [0, 1, 0] * (v * tall)[:, None] + D * (out + e)[:, None] for v, e in prof])
        wide = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[3], axis=0), axis=1))]
        W = wide[-1]
        H_ = h * (1 + q.get('plate', [0, 0])[1])

        def paint(c, S):
            H, L = c.shape[:2]
            k, m = L / W, L / 2
            g = lambda n_: C[n_].tolist()
            pos = lambda deg: float(np.interp(deg, a, wide)) * k - m  # from the middle, for her left side
            poly = lambda P_, col: [
                cv2.fillPoly(c, [np.array([[m + e * x, yy * H] for x, yy in P_], np.int32)], col, cv2.LINE_AA) for e in (1, -1)
            ]
            c[:] = C['metal']
            c[: int(H * 0.20)] = C['metal_light']
            c[int(H * 0.84) :] = C['metal_shade']
            end = L / 2
            b = pos(q['plate'][0])
            poly([(b * 1.10, 0.30), (end, 0.30), (end, 0.74), (b * 1.10 - H * 0.30, 0.74)], g('line'))
            poly([(pos(q['clip']) + H * 0.1, 0.37), (end, 0.37), (end, 0.67), (pos(q['clip']) + H * 0.1, 0.67)], g('red'))
            poly([(0, 0.25), (b * 0.86, 0.25), (b * 0.70, 0.80), (0, 0.80)], g('line'))
            poly([(0, 0.33), (b * 0.76, 0.33), (b * 0.64, 0.72), (0, 0.72)], g('red'))
            poly([(0, 0.33), (b * 0.76, 0.33), (b * 0.73, 0.44), (0, 0.44)], (C['red'] * 0.6 + 255 * 0.28).tolist())
            for u, col in ((1.18, 'gold'), (1.34, 'gold_shade')):  # slanted marks
                poly([(b * u, 0.36), (b * (u + 0.11), 0.36), (b * (u + 0.11) - H * 0.25, 0.68), (b * u - H * 0.25, 0.68)], g(col))
            e = H * 0.20
            x = pos(q['clip'])
            poly([(x - e * 1.25, 0), (x + e * 1.25, 0), (x + e * 1.25, 1), (x - e * 1.25, 1)], g('line'))
            poly([(x - e, 0), (x + e, 0), (x + e, 1), (x - e, 1)], g('gold'))
            poly([(x - e, 0), (x - e * 0.2, 0), (x - e * 0.2, 1), (x - e, 1)], g('gold_light'))
            for yy in (0.0, 1.0):
                cv2.line(c, (0, int(yy * H)), (L, int(yy * H)), g('line'), max(int(0.0016 * k), 1), cv2.LINE_AA)
            return c

        vis = np.array([0.995, 0.97, 0.90, 0.5, 0.10, 0.03, 0.005])
        place = s.sheet.place(W * PX, H_ * PX, paint, 0.5)
        at = np.broadcast_to(K, P.shape)
        s.grid(
            P,
            at,
            place(np.broadcast_to(wide / W, P.shape[:2]), np.broadcast_to(vis[:, None], P.shape[:2])),
            35,
            inside=np.broadcast_to([0, 1.75, -0.014], P.shape),
        )

    def plate(s, q, sg):
        """A turned piece on the side of the head, such as an earpiece. "at": its middle, "looks": the way it looks, "tilt" in degrees, "sides" of its outline. "profile": [[radius, height, colour up to the next], ...] from the outside inwards; "glint" puts a light edge on the faces that look up."""
        from tools import hair_shape

        C = s.sheet.c
        m = np.array([sg, 1, 1.0])
        at, z = np.array(q['at'], float) * m, unit(np.array(q['looks'], float)) * m
        x = unit(np.cross([0, 1.0, 0], z))
        up = np.cross(z, x)
        n = q['sides']
        a = np.radians(q.get('tilt', 0)) * sg + np.pi * (1 / n) + np.arange(n + 1) * 2 * np.pi / n
        st = q.get('stretch', 1.0)
        rim = x * np.sin(a)[:, None] + up * np.cos(a)[:, None] * st
        pr = [(float(r), float(h)) for r, h, *_ in q['profile']]
        le = np.r_[0, np.cumsum([np.hypot(r1 - r0, h1 - h0) for (r0, h0), (r1, h1) in zip(pr, pr[1:])])]
        R = le[-1]
        rad = (R - le) / R  # how far from the middle of the picture each ring is drawn

        def paint(c, S):
            H = len(c)
            o = H / 2
            f = lambda k: [
                np.round(np.stack([o + np.sin(a[:-1]) * k * o * 0.98, o - np.cos(a[:-1]) * k * o * 0.98], 1) * 16).astype(np.int32)
            ]
            c[:] = C[q['profile'][0][2]]
            for i, (_, _, *col) in enumerate(q['profile'][:-1]):
                base, edge = C[col[0]], C[col[1]] if len(col) > 1 else None
                cv2.fillPoly(c, f(rad[i]), base.tolist(), cv2.LINE_AA, 4)
                if edge is not None:  # the faces that look up and to the front are lit
                    for j in range(n):
                        am = (a[j] + a[j + 1]) / 2
                        if np.cos(am - np.radians(q.get('lit', -30)) * sg) > 0.45:
                            G = (
                                np.array(
                                    [
                                        [np.sin(a[j + d]) * k, -np.cos(a[j + d]) * k]
                                        for d, k in ((0, rad[i]), (1, rad[i]), (1, rad[i + 1]), (0, rad[i + 1]))
                                    ]
                                )
                                * o
                                * 0.98
                                + o
                            )
                            cv2.fillPoly(c, [np.round(G * 16).astype(np.int32)], edge.tolist(), cv2.LINE_AA, 4)
                if i and q.get('lines', True):
                    cv2.polylines(c, f(rad[i]), True, C['line'].tolist(), max(int(0.0007 * o / R), 1), cv2.LINE_AA, 4)
            if 'glass' in q:  # a slanted reflection
                k = rad[-2] * o * 0.9
                lay = c.copy()
                cv2.fillPoly(
                    lay,
                    [
                        np.array(
                            [
                                [o - k * 0.75, o + k * 0.05],
                                [o + k * 0.05, o - k * 0.75],
                                [o + k * 0.35, o - k * 0.62],
                                [o - k * 0.62, o + k * 0.35],
                            ],
                            np.int32,
                        )
                    ],
                    C[q['glass']].tolist(),
                    cv2.LINE_AA,
                )
                c[:] = lay
            return c

        px = min(2 * R * PX * 1.5, 300)
        place = s.sheet.place(px, px, paint, q.get('rough', 0.45))
        P = np.stack([at + rim * r + z * h for r, h in pr])
        uv = np.stack([place(0.5 + np.sin(a) * k * 0.49, 0.5 - np.cos(a) * k * 0.49) for k in rad])
        sk, _ = hair_shape.onto(project.split(s.id)[0], at[None], np.zeros(1))
        s.grid(P, np.broadcast_to(sk[0], P.shape), uv, q.get('crease', 30), inside=np.broadcast_to(at - z * 0.03, P.shape))

    def guard(s, q, sg):
        """The guard of a pilot suit along the jaw: a band from the chin to a plate in front of the ear. "edge": [[degrees from the front, lower edge, upper edge, how thick], ...] in metres of height. "glass" and "ridge" are drawn on it, as points [degrees, share of the height]. "clip": the block in front of the chin, with "width", "y" and "thick"."""
        C = s.sheet.c
        E = np.array(q['edge'], float)
        fine = 6
        t = np.linspace(0, len(E) - 1, (len(E) - 1) * fine + 1)
        deg, lo, hi, th = [np.interp(t, np.arange(len(E)), k) for k in E.T]
        r = np.radians(deg)
        D = np.stack([np.sin(r) * sg, 0 * r, np.cos(r)], 1)
        mid = np.array([0, 0, -0.014])
        Y = np.arange(1.54, 1.72, 0.002)
        O = (mid + D[:, None] * 0.4 + np.array([0, 1, 0]) * Y[:, None]).reshape(-1, 3)
        at, _ = s.skin.hit(O, np.repeat(-D, len(Y), 0), s.skin.mesh)
        R = np.linalg.norm((at - mid)[:, [0, 2]], axis=1).reshape(len(t), len(Y))
        K = np.zeros((len(t), len(Y)))
        for i, row in enumerate(R):  # below the jaw line the guard goes on under the jaw, it does not follow the neck
            j = np.nonzero((np.diff(row) > 0.006) & (Y[1:] < 1.64))[0]
            j = j.max() + 3 if len(j) else 0
            K[i] = np.where(np.arange(len(Y)) < j, row[j] - (Y[j] - Y) * q.get('under', 0.5), row)
        K = gaussian_filter1d(gaussian_filter1d(K, 2, axis=0, mode='nearest'), 2, axis=1, mode='nearest')
        skin = lambda i, y: np.interp(y, Y, K[i])
        prof = [(0.0, -1.2), (0.0, 0.35), (0.10, 1.0), (0.36, 1.0), (0.64, 1.0), (0.88, 1.0), (1.0, 0.45), (1.0, -0.8)]
        P, A = [], []
        for v, e in prof:
            y = lo + (hi - lo) * v
            k = np.array([skin(i, y_) for i, y_ in enumerate(y)])
            P.append(mid + np.array([0, 1, 0]) * y[:, None] + D * (k + e * th + q.get('out', 0.0005))[:, None])
            A.append(mid + np.array([0, 1, 0]) * y[:, None] + D * k[:, None])
        P, A = np.stack(P), np.stack(A)
        wide = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[3], axis=0), axis=1))]
        W, H_ = wide[-1], (hi - lo).max()
        vis = np.array([0.0, 0.03, 0.12, 0.36, 0.64, 0.86, 0.97, 1.0])

        def paint(c, S):
            H, L = c.shape[:2]
            g = lambda n_: C[n_].tolist()
            w = lambda mm: max(int(mm * 0.001 * PX * S), 1)
            pt = lambda X: np.array([[np.interp(a, deg, wide) / W * L, (1 - v) * H] for a, v in X], np.int32)
            c[:] = C['shell']
            c[: int(H * 0.13)] = C['shell_light']
            c[int(H * 0.86) :] = C['shell_shade']
            for X in q.get('shade', []):
                cv2.fillPoly(c, [pt(X)], g('shell_shade'), cv2.LINE_AA)
            for X in q.get('light', []):
                cv2.fillPoly(c, [pt(X)], g('shell_light'), cv2.LINE_AA)
            for X in q.get('ridge', []):
                cv2.polylines(c, [pt(X)], False, g('line'), w(1.0), cv2.LINE_AA)
            for X in q.get('glass', []):
                X = pt(X)
                m = X.mean(0)
                cv2.fillPoly(c, [X], g('glass'), cv2.LINE_AA)
                top = m + (X - m) * [0.86, 0.80]
                cv2.fillPoly(c, [np.int32([top[0], top[1], m * 0.7 + top[1] * 0.3, m * 0.7 + top[0] * 0.3])], g('glass_light'), cv2.LINE_AA)
                cv2.polylines(c, [X], True, g('glass_edge'), w(1.5), cv2.LINE_AA)
                cv2.polylines(c, [np.int32(m + (X - m) * 1.10)], True, g('line'), w(1.0), cv2.LINE_AA)
            for y in (0, H):
                cv2.line(c, (0, y), (L, y), g('line'), w(1.6), cv2.LINE_AA)
            cv2.line(c, (L, 0), (L, H), g('line'), w(1.6), cv2.LINE_AA)
            return c

        place = s.sheet.place(W * PX * 2, H_ * PX * 2, paint, q.get('rough', 0.45))
        uv = place(np.broadcast_to(wide / W, P.shape[:2]), np.broadcast_to(1 - vis[:, None], P.shape[:2]))
        inside = np.broadcast_to(mid + [0, 1, 0] * P, P.shape)
        s.grid(P, A, uv, q.get('crease', 32), inside=inside)
        end = np.stack([P[:4, -1], P[:3:-1, -1]], 1)  # the end in front of the ear
        s.grid(
            end,
            np.broadcast_to(A[3, -1], end.shape),
            np.stack([uv[:4, -1], uv[:3:-1, -1]], 1),
            20,
            inside=np.broadcast_to(P[3, -4], end.shape),
        )
        if 'clip' in q and sg > 0:
            k = q['clip']
            h, (y0, y1), d = k['width'] / 2, k['y'], k['thick']
            z = skin(0, y1) + mid[2]
            X = np.array([[-1.0, 0], [-0.72, 1], [0.72, 1], [1.0, 0]])
            Q = np.stack(
                [
                    np.stack([X[:, 0] * h * f, 0 * X[:, 0] + y, z + X[:, 1] * d * e - (1 - X[:, 1]) * 0.006 - b], 1)
                    for y, f, e, b in (
                        (y1, 0.7, 0.35, 0.004),
                        (y1 - 0.003, 0.95, 1, 0),
                        (y0 + 0.004, 0.85, 1, 0.005),
                        (y0, 0.7, 0.5, 0.010),
                    )
                ]
            )

            def block(c, S):
                H, L = c.shape[:2]
                c[:] = C['shell']
                c[:, : int(L * 0.2)] = c[:, int(L * 0.8) :] = C['shell_shade']
                c[: int(H * 0.18)] = C['shell_light']
                cv2.rectangle(c, (0, 0), (L - 1, H - 1), C['line'].tolist(), int(0.0012 * PX * S), cv2.LINE_AA)
                return c

            to = s.sheet.place(k['width'] * PX * 2, (y1 - y0) * PX * 2, block, q.get('rough', 0.45))
            U = np.broadcast_to([0.0, 0.2, 0.8, 1.0], Q.shape[:2])
            V = np.broadcast_to(np.array([0.0, 0.14, 0.86, 1.0])[:, None], Q.shape[:2])
            s.grid(Q, np.broadcast_to([0, y1, z], Q.shape), to(U, V), 20, inside=np.broadcast_to([0, (y0 + y1) / 2, z - 0.03], Q.shape))

    def gold(s, w=0.02, h=0.02):
        """A plain piece of metal, lighter above."""
        C = s.sheet.c

        def paint(c, S):
            c[:] = C['gold']
            c[: int(len(c) * 0.28)] = C['gold_light']
            c[int(len(c) * 0.78) :] = C['gold_shade']
            return c

        if not hasattr(s, '_gold'):
            s._gold = s.sheet.place(64, 64, paint, 0.38)
        return s._gold

    def buckle(s, q, sg):
        """A frame of four bars with a pin, upright on the cloth."""
        (x, y), (w, h), b, d = q['at'], q['size'], q['bar'], q['deep']
        at, n = s.skin.front([x, y])
        z = at[0, 2] + q['out']
        place = s.gold()
        C = np.array([x, y, z])

        def box(c, e, v0=0.0, v1=1.0):
            """A bar with bevelled front edges. c: its middle, e: its half sizes."""
            k = min(e[0], e[1]) * 0.45
            F = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float)
            back = np.c_[F * e[:2], np.full(4, -e[2])]
            edge = np.c_[F * e[:2], np.full(4, e[2] - k)]
            top = np.c_[F * (np.array(e[:2]) - k), np.full(4, e[2])]
            P = np.r_[back, edge, top] + c
            T = []
            for a in (0, 4):
                for i in range(4):
                    j = (i + 1) % 4
                    T += [(a + i, a + j, a + 4 + j), (a + i, a + 4 + j, a + 4 + i)]
            T += [(8, 9, 10), (8, 10, 11)]
            v = 0.5 - (P[:, 1] - c[1]) / (2 * e[1]) * 0.9
            s.add(P, at[0], place(0.5 + (P[:, 0] - c[0]) / (2 * e[0]) * 0.8, v), T, 20)

        for c, e in (
            ([0, (h - b) / 2, 0], [w / 2, b / 2, d / 2]),
            ([0, -(h - b) / 2, 0], [w / 2, b / 2, d / 2]),
            ([(w - b) / 2, 0, 0], [b / 2, h / 2 - b * 0.9, d / 2]),
            ([-(w - b) / 2, 0, 0], [b / 2, h / 2 - b * 0.9, d / 2]),
            ([-w * 0.13, 0, d * 0.3], [w * 0.34, b * 0.32, d * 0.35]),
        ):
            box(C + c, e)

    def bars(s, q, sg):
        """Small metal bars side by side on the cloth, such as the rank on a lapel. "size" of one, "gap" between their middles, "tilt" in degrees."""
        (x, y), (w, h), d = q['at'], q['size'], q.get('thick', 0.0025)
        place = s.gold()
        at, n = s.skin.front([x * sg, y])
        at, n = at[0], unit(n[0] + np.array([0, 0, q.get('facing', 0.5)]))
        at = at + n * q.get('out', 0)
        t = np.radians(q.get('tilt', 0)) * sg
        e1 = unit(np.cross([0, 1, 0], n))
        e2 = np.cross(n, e1)
        e1, e2 = e1 * np.cos(t) + e2 * np.sin(t), e2 * np.cos(t) - e1 * np.sin(t)
        F = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float)
        b = min(w, h) * 0.18
        T = [(a + i, a + (i + 1) % 4, a + 4 + (i + 1) % 4) for a in (0, 4) for i in range(4)]
        T += [(a + i, a + 4 + (i + 1) % 4, a + 4 + i) for a in (0, 4) for i in range(4)] + [(8, 9, 10), (8, 10, 11)]
        for k in range(q.get('count', 2)):
            c = at + e1 * (k - (q.get('count', 2) - 1) / 2) * q['gap']
            R = [(F * [w / 2, h / 2], -d), (F * [w / 2, h / 2], d - b), (F * [w / 2 - b, h / 2 - b], d)]
            P = np.concatenate([c + e1 * f[:, :1] + e2 * f[:, 1:] + n * o for f, o in R])
            uv = np.concatenate([place(0.5 + f[:, 0] / w * 0.8, 0.5 - f[:, 1] / h * 0.9) for f, _ in R])
            s.add(P, at, uv, T, 20)

    def button(s, q, sg):
        C = s.sheet.c
        r = q['radius']
        kind = q.get('face', 'plain')

        def paint(c, S):
            H = len(c)
            m = H // 2
            c[:] = C['gold_shade']
            cv2.circle(c, (m, m), int(m * 0.98), C['line'].tolist(), -1, cv2.LINE_AA)
            cv2.circle(c, (m, m), int(m * 0.86), C['gold_shade'].tolist(), -1, cv2.LINE_AA)
            cv2.circle(c, (m - int(m * 0.05), m - int(m * 0.06)), int(m * 0.76), C['gold'].tolist(), -1, cv2.LINE_AA)
            if kind == 'flower':
                flower(c, m, m, int(m * 0.62), C, False)
            cv2.ellipse(
                c,
                (m - int(m * 0.24), m - int(m * 0.3)),
                (int(m * 0.24), int(m * 0.14)),
                -40,
                0,
                360,
                C['gold_light'].tolist(),
                -1,
                cv2.LINE_AA,
            )
            return c

        key = f'_button_{kind}'
        if not hasattr(s, key):
            setattr(s, key, s.sheet.place(84, 84, paint, 0.38))
        place = getattr(s, key)
        m = q.get('sides', 14)
        a = np.arange(m) / m * 2 * np.pi
        prof = np.array([[1.0, -0.15], [1.0, 0.12], [0.86, 0.26], [0.5, 0.44]]) * r
        for x, y in q['at']:
            at, n = s.skin.front([x * sg, y], q.get('side', 'front'))
            at, n = at[0] + n[0] * q.get('out', 0), n[0]
            if 'facing' in q:
                n = unit(n * (1 - q['facing']) + np.array([0, 0, 1.0]) * q['facing'])
            e1 = unit(np.cross([0, 1, 0] if abs(n[1]) < 0.9 else [0, 0, -1.0], n))
            e2 = np.cross(n, e1)
            P = [at + n * b + e1 * (k * np.cos(a))[:, None] + e2 * (k * np.sin(a))[:, None] for k, b in prof] + [at[None] + n * 0.5 * r]
            uv = [place(0.5 + np.cos(a) * k / r * 0.47, 0.5 - np.sin(a) * k / r * 0.47) for k, b in prof] + [place([0.5], [0.5])]
            T = []
            for j in range(3):
                for i in range(m):
                    b, c = j * m + i, j * m + (i + 1) % m
                    T += [(b, c, c + m), (b, c + m, b + m)]
            T += [(3 * m + i, 3 * m + (i + 1) % m, 4 * m) for i in range(m)]
            s.add(np.concatenate(P), at, np.concatenate(uv), T, 60)

    def path(s, q, sg, step=0.003):
        """A line over the cloth through [x, y] points, as it hangs: spline, laid on the surface, at least its own radius above it."""
        K = np.array(q['points'], float) * [sg, 1]
        t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(K, axis=0), axis=1))]
        u = np.linspace(0, t[-1], max(8, int(t[-1] / step)))
        XY = CubicSpline(t, K)(u)
        at, n = s.skin.front(XY)
        bad = np.isnan(at[:, 2])
        at[bad] = np.stack([np.interp(u[bad], u[~bad], at[~bad, j]) for j in range(3)], 1)
        up = q.get('high')
        off = q['radius'] * q.get('sunk', 0.8) + (PchipInterpolator(np.linspace(0, 1, len(up)), up)(u / u[-1]) if up else 0)
        z = at[:, 2] + off / np.maximum(n[:, 2], 0.45)
        z = np.maximum(gaussian_filter1d(z, 4, mode='nearest'), z - q['radius'] * 0.3)
        return np.c_[XY, gaussian_filter1d(z, 2, mode='nearest')], at

    def cord(s, q, sg):
        """A plaited cord, or a plain one. The plait is a picture of one turn, repeated, and a wave in the thickness."""
        C = s.sheet.c
        r, turn = q['radius'], q.get('turn', 3.0) * q['radius']
        plait = q.get('plait', True)

        def paint(c, S):
            H, W = c.shape[:2]
            c[:] = C['gold']
            if not plait:
                c[: int(H * 0.24)] = C['gold_light']
                c[int(H * 0.60) : int(H * 0.9)] = C['gold_shade']
                for k in range(3):
                    cv2.line(
                        c,
                        (int(W * (k + 0.1) / 3), H),
                        (int(W * (k + 0.9) / 3), 0),
                        (C['gold_shade'] * 0.8).tolist(),
                        max(1, W // 26),
                        cv2.LINE_AA,
                    )
                return c
            # two strands cross once per turn on each side of the cord
            for v0 in (-0.5, 0.0, 0.5, 1.0):
                for u0, d in ((0.0, 1), (0.5, -1)):
                    for o in (-1, 0, 1):
                        m = (int((u0 + o + 0.25) * W), int((v0 + 0.25 + (0.125 if d < 0 else -0.125)) * H))
                        ax = (int(W * 0.40), int(H * 0.135))
                        cv2.ellipse(c, m, ax, 32 * d, 0, 360, C['line'].tolist(), -1, cv2.LINE_AA)
                        cv2.ellipse(c, m, (int(ax[0] * 0.93), int(ax[1] * 0.86)), 32 * d, 0, 360, C['gold'].tolist(), -1, cv2.LINE_AA)
                        cv2.ellipse(
                            c,
                            (m[0], m[1] - int(H * 0.035)),
                            (int(ax[0] * 0.55), int(ax[1] * 0.28)),
                            32 * d,
                            0,
                            360,
                            C['gold_light'].tolist(),
                            -1,
                            cv2.LINE_AA,
                        )
            return c

        L, at = s.path(q, sg)
        t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(L, axis=0), axis=1))]
        k = max(1, int(round(t[-1] / turn)))
        per = 4 if plait else 2
        u = np.linspace(0, t[-1], k * per + 1)
        L = np.stack([np.interp(u, t, L[:, j]) for j in range(3)], 1)
        at = np.stack([np.interp(u, t, at[:, j]) for j in range(3)], 1)
        m = q.get('sides', 8)
        place = s.sheet.place(max(24, turn * PX * 1.6), 2 * np.pi * r * PX * 1.3, paint, 0.75)
        d = unit(np.gradient(L, axis=0))
        f = unit(np.array([0, 0, 1.0]) - d * d[:, 2:3])
        e = np.cross(d, f)
        a = np.linspace(0, 2 * np.pi, m + 1)
        rr = r * (1 + (0.10 * np.cos(np.arange(len(u)) / per * 4 * np.pi) if plait else 0 * u))
        P = (
            L[:, None]
            + (e[:, None] * np.cos(a)[None, :, None] + f[:, None] * np.sin(a)[None, :, None])
            * np.broadcast_to(rr, (len(u),))[:, None, None]
        )
        for i in range(k):
            j = slice(i * per, i * per + per + 1)
            U, V = np.meshgrid(np.linspace(0, 1, per + 1), a / (2 * np.pi), indexing='ij')
            s.grid(P[j], np.broadcast_to(at[j][:, None], P[j].shape), place(U, V), 75, inside=np.broadcast_to(L[j][:, None], P[j].shape))

    def pencil(s, q, sg):
        """A metal point at the end of a cord: a turned shape along a short line downwards. "shape": [[how far along, thickness], ...]"""
        x, y0, y1 = q['x'] * sg, *q['y']
        Y = np.array([y0 + (y1 - y0) * k for k, _ in q['shape']])
        R = np.array([r for _, r in q['shape']])
        at, n = s.skin.front(np.c_[np.full(len(Y), x), Y])
        z = np.maximum(gaussian_filter1d(at[:, 2], 2, mode='nearest'), at[:, 2]) + q.get('out', 0.0) + R.max() * 0.9
        z = z[:, None]
        place = s.gold()
        a = np.linspace(0, 2 * np.pi, 9)
        P = np.stack([x + R[:, None] * np.cos(a), np.broadcast_to(Y[:, None], (len(Y), 9)), z + R[:, None] * np.sin(a)], -1)
        v = np.broadcast_to(0.5 + 0.42 * np.cos(a), P.shape[:2])
        s.grid(
            P,
            np.broadcast_to(at[:, None], P.shape),
            place(np.broadcast_to(np.linspace(0.1, 0.9, len(Y))[:, None], P.shape[:2]), v),
            50,
            inside=np.stack([np.full(P.shape[:2], x), P[..., 1], np.broadcast_to(z, P.shape[:2])], -1),
        )

    def ribbons(s, q, sg):
        """Rows of medal ribbons on one thin plate that follows the chest."""
        C = s.sheet.c
        (x0, y0), w, h = q['at'], q['ribbon'][0], q['ribbon'][1]
        rows = q['rows']
        top = y0
        W = max(len(r) for r in rows) * w
        for k, row in enumerate(rows):
            l = len(row) * w
            a, b = x0 + (W - l) / 2, x0 + (W + l) / 2
            y1, y2 = top - k * h, top - (k + 1) * h

            def paint(c, S):
                H, L = c.shape[:2]
                c[:] = C['line']
                e = int(0.0007 * PX * S)
                for i, name in enumerate(row):
                    u0, u1 = L * i / len(row), L * (i + 1) / len(row)
                    st = q['ribbons'][name]
                    tot = sum(t for _, t in st)
                    u = u0 + e
                    for col, t in st:
                        v = u + (u1 - u0 - 2 * e) * t / tot
                        cv2.rectangle(c, (int(u), e), (int(v), H - e), [int(t_) for t_ in col], -1)
                        u = v
                    c[H - 2 * e - int(H * 0.16) : H - e, int(u0) + e : int(u1) - e] = (
                        c[H - 2 * e - int(H * 0.16) : H - e, int(u0) + e : int(u1) - e] * 0.72
                    ).astype(np.uint8)
                return c

            place = s.sheet.place(l * PX * 1.25, h * PX * 1.25, paint, 0.85)
            n = 4 * len(row) + 1
            X = np.linspace(a, b, n)
            at, _ = s.skin.front(np.c_[np.r_[X, X], np.r_[np.full(n, y1), np.full(n, y2)]])
            at = at.reshape(2, n, 3)
            at[..., 2] = gaussian_filter1d(at[..., 2], 3, axis=1, mode='nearest')
            d = q.get('thick', 0.003)
            o = np.array([0, 0, 1.0])
            F = np.stack([at[0], at[0] + o * d, at[1] + o * d, at[1]])
            v = np.array([0.02, 0.02, 0.98, 0.98])
            s.grid(
                F,
                np.broadcast_to(at.mean(0), F.shape),
                place(np.broadcast_to(np.linspace(0, 1, n), F.shape[:2]), np.broadcast_to(v[:, None], F.shape[:2])),
                30,
                inside=np.broadcast_to(at.mean(0) - o * 0.05, F.shape),
            )
            for j, fl in ((0, False), (n - 1, True)):
                E = np.stack([np.stack([F[1, j], F[2, j]]), np.stack([F[0, j], F[3, j]])])
                s.grid(
                    E,
                    np.broadcast_to(at[:, j].mean(0), E.shape),
                    np.broadcast_to(place(0.002 if j == 0 else 0.998, 0.5), (2, 2, 2)),
                    30,
                    flip=fl,
                )

    def board(s, q, sg):
        """A shoulder board: a stiff strap from the collar to the sleeve, as thick as card, with a round inner end."""
        C = s.sheet.c
        (x0, x1), zc, w, d = q['x'], q['z'], q['width'], q.get('thick', 0.004)
        n, m = 17, 7
        X = np.linspace(x0, x1, n)
        R = w / 2
        half = np.where(X - x0 < R, np.sqrt(np.maximum(R**2 - (R - (X - x0)) ** 2, 0)), R)
        half[0] = R * 0.22
        V = np.linspace(-1, 1, m)
        zm = zc + q.get('lean', 0.0) * (X - x0)
        Z = zm[:, None] + half[:, None] * V
        O = np.stack([np.broadcast_to(X[:, None] * sg, Z.shape), np.full(Z.shape, 1.9), Z], -1).reshape(-1, 3)
        at, _ = s.skin.hit(O, [0, -1, 0])
        at = at.reshape(n, m, 3)
        y = np.nanmax(at[..., 1], 1)
        y = np.maximum(gaussian_filter1d(y, 2, mode='nearest'), y - 0.002) + q.get('out', 0.001)
        drop = q.get('bend', 0.003) * V**2
        L = np.r_[0, np.cumsum(np.hypot(np.diff(X), np.diff(y)))]

        def paint(c, S):
            k = S * PX
            H, W = c.shape[:2]
            c[:] = C['cloth']
            r = H // 2
            g, l, sh, ln = [C[i].tolist() for i in ('gold', 'gold_light', 'gold_shade', 'line')]
            e = int(q.get('edge', 0.0030) * k)

            def shape(i, col):
                cv2.circle(c, (r, r), r - i, col, -1, cv2.LINE_AA)
                cv2.rectangle(c, (r, i), (W - i, H - 1 - i), col, -1)

            c[:] = ln
            shape(int(0.0008 * k), g)
            shape(int(0.0008 * k) + e, ln)
            shape(int(0.0016 * k) + e, C['cloth'].tolist())
            for a, b in q['bars']:
                a, b = W - int(a * k), W - int((a + b) * k)
                t = int(0.0012 * k)
                cv2.rectangle(c, (b - t, e), (a + t, H - 1 - e), ln, -1)
                cv2.rectangle(c, (b, e), (a, H - 1 - e), g, -1)
                cv2.rectangle(c, (b, int(H * 0.16)), (a, int(H * 0.34)), l, -1)
            if 'star' in q:  # [how far from the inner end, radius]
                t, rs = [v * k for v in q['star']]
                a = np.arange(10) * np.pi / 5
                rad = np.where(np.arange(10) % 2 == 0, 1.0, 0.42) * rs
                G = np.stack([t + np.cos(a) * rad, H / 2 + np.sin(a) * rad], 1)
                f = lambda P: [np.round(np.array(P) * 16).astype(np.int32)]
                cv2.polylines(c, f(G), True, ln, int(0.003 * k), cv2.LINE_AA, 4)
                cv2.fillPoly(c, f(G), g, cv2.LINE_AA, 4)
                for j in range(0, 10, 2):
                    cv2.fillPoly(c, f([G[j], G[j + 1], [t, H / 2]]), l, cv2.LINE_AA, 4)
            return c

        place = s.sheet.place(L[-1] * PX * 1.3, w * PX * 1.3, paint, 0.6)
        top = np.stack([np.broadcast_to(X[:, None] * sg, Z.shape), y[:, None] + d - drop, Z], -1)
        low = top - [0, d + 0.002, 0]
        U = np.broadcast_to((L / L[-1])[:, None], Z.shape)
        Vv = 0.5 + 0.5 * V * sg * (half / R)[:, None]
        inner = np.broadcast_to(at.reshape(-1, 3)[~np.isnan(at.reshape(-1, 3)[:, 1])].mean(0) - [0, 0.1, 0], top.shape)
        s.grid(top, at.mean(1, keepdims=True), place(U, Vv), 40, inside=inner)
        ring = np.r_[
            [(i, 0) for i in range(n)],
            [(n - 1, j) for j in range(1, m)],
            [(i, m - 1) for i in range(n - 2, -1, -1)],
            [(0, j) for j in range(m - 2, -1, -1)],
        ]
        i, j = ring.T
        W2 = np.stack([top[i, j], low[i, j]])
        uv = np.stack([place(U[i, j], Vv[i, j])] * 2)
        s.grid(
            W2,
            np.broadcast_to(at.mean(1)[i], W2.shape),
            uv,
            30,
            inside=np.broadcast_to(np.array([(x0 + x1) / 2 * sg, 0, zc]) * [1, 0, 1] + np.array([0, 1, 0]) * W2, W2.shape),
        )

    def hem(s, q, sg):
        """The end of a trouser leg that falls over the shoe: a tube round the outline of the leg between the heights "y", wider by "out" at its lower end. "stripe": how a stripe runs down its outer side, its z from above to below and its "width"."""
        from scipy.spatial import ConvexHull

        C = s.sheet.c
        V = s.skin.b.V
        V = V[(V[:, 0] * sg > 0.01) & (V[:, 1] < 0.6)]
        y1, y0 = q['y']
        n, m = 40, q.get('rows', 8)
        Y = np.linspace(y1, y0, m)
        a = np.linspace(0, 2 * np.pi, n + 1) + np.pi  # the seam of the picture lies on the inner side
        D = np.stack([np.cos(a) * sg, np.sin(a)], 1)
        ring = []
        for y in Y:
            X = V[np.abs(V[:, 1] - y) < 0.014][:, [0, 2]]
            c = (X.min(0) + X.max(0)) / 2
            k = X[ConvexHull(X).vertices] - c
            ring.append((c, np.array([max_ray(k, d) for d in D])))
        c0 = np.array([c for c, _ in ring])
        R = np.array([r for _, r in ring])
        c0 = c0[:1] * (1 - 0.5) + gaussian_filter1d(c0, 2, axis=0, mode='nearest') * 0.5
        # from the centre of each ring; a lower ring is never narrower than the cloth above it falls
        P0 = np.stack([c + (D * r[:, None]) for (c, _), r in zip(ring, R)])
        R = np.stack([np.maximum(((P0[i] - c0[i]) * D).sum(1), 0) for i in range(m)])
        for i in range(1, m):
            R[i] = np.maximum(R[i], R[i - 1] - 0.0012)
        R = gaussian_filter1d(gaussian_filter1d(R, 1.5, axis=1, mode='wrap'), 0.7, axis=0, mode='nearest')
        t = np.linspace(0, 1, m)
        R = R + (0.0012 + (q['out'] - 0.0012) * np.clip(t / 0.5, 0, 1) ** 1.5)[:, None]
        P = np.stack([np.stack([c0[i, 0] + D[:, 0] * R[i], np.full(n + 1, Y[i]), c0[i, 1] + D[:, 1] * R[i]], 1) for i in range(m)])
        P[-1, :, 1] += q.get('rise', 0.012) * np.clip(D[:, 1], 0, 1)  # the front edge lies a little higher, on the instep
        H = y1 - y0
        per = np.linalg.norm(np.diff(P[m // 2], axis=0), axis=1)
        arc = np.r_[0, np.cumsum(per)] / per.sum()
        W = per.sum()

        fine = 0.7

        def paint(c, S):
            h, w = c.shape[:2]
            k = S * PX * fine
            c[:] = C['cloth']
            sh, ln = C['cloth_shade'].tolist(), C['line'].tolist()
            at = lambda ang: float(np.interp(ang % (2 * np.pi), a - np.pi, arc)) * w
            for ang, y_, l, t_ in q.get('folds', []):  # soft pointed shades across the leg
                x, y, l, t_ = at(np.radians(ang) + np.pi), y_ * h, l * k, t_ * k
                cv2.fillPoly(
                    c,
                    [np.array([[x - l, y - t_ * 0.6], [x - l * 0.2, y + t_ * 0.1], [x + l, y + t_ * 0.9], [x - l * 0.1, y + t_]], int)],
                    sh,
                    cv2.LINE_AA,
                )
            x = int(at(np.pi / 2 + np.pi))
            cv2.line(c, (x, 0), (x, h), sh, int(0.0012 * k), cv2.LINE_AA)
            if 'stripe' in q:
                z = np.interp(np.linspace(0, 1, m), np.linspace(0, 1, len(q['stripe']['z'])), q['stripe']['z'])
                xs = []
                for i in range(m):
                    o = np.nonzero(D[:, 0] * sg > 0.2)[0]
                    o = o[np.argsort(P[i, o, 2])]
                    xs.append(np.interp(z[i], P[i, o, 2], arc[o]) * w)
                L = np.stack([xs, np.linspace(0, h, m)], 1)
                b = q['stripe']['width'] / 2 * k
                for e, col in ((b + 0.0011 * k, ln), (b, C['gold'].tolist())):
                    cv2.fillPoly(c, [np.r_[L + [e, 0], (L - [e, 0])[::-1]].astype(int)], col, cv2.LINE_AA)
            cv2.line(c, (0, h - int(0.006 * k)), (w, h - int(0.006 * k)), sh, int(0.0009 * k), cv2.LINE_AA)
            return c

        place = s.sheet.place(W * PX * fine, H * PX * fine, paint, 0.9)
        U, Vv = np.broadcast_to(arc, P.shape[:2]), np.broadcast_to(t[:, None], P.shape[:2])
        A = P.copy()
        A[..., 1] = np.maximum(A[..., 1], q.get('hold', 0.19))  # the cloth goes with the shin, not with the foot
        mid = np.broadcast_to(np.stack([c0[:, 0], Y, c0[:, 1]], 1)[:, None], P.shape)
        s.grid(P, A, place(U, Vv), 70, inside=mid)
        inner = np.stack([P[-1], P[-1] + (mid[-1] - P[-1]) * [0.06, 0, 0.06] + [0, 0.012, 0]])
        s.grid(
            inner,
            np.broadcast_to(A[-1], inner.shape),
            np.stack([place(arc, 0.995 + 0 * arc)] * 2),
            30,
            inside=P[-2:] * 0 + mid[-1] + [0, 0.2, 0],
        )

    def done(s):
        from tools.export_glb import corner_normals

        P, A, UV, T, C = [np.concatenate(k) for k in (s.P, s.A, s.UV, s.T, s.C)]
        # equal places are one point for the light, also where the picture has a seam
        _, i, inv = np.unique(np.round(P, 6), axis=0, return_index=True, return_inverse=True)
        t = inv.ravel()[T]
        ok = (t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])
        T, t, C = T[ok], t[ok], C[ok]
        No = corner_normals(P[i], t, C)
        os.makedirs('work/trim', exist_ok=True)
        np.savez(f'work/trim/{s.id}.npz', P=P, A=A, UV=UV, T=T, N=No, crease=C, stiff=np.concatenate(s.R), head=np.concatenate(s.H))
        im = s.sheet.im
        cv2.imwrite(f'work/look/trim_{s.id}.png', im[..., ::-1])
        r = cv2.resize(s.sheet.ro, (N // 2, N // 2), interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(f'work/look/trim_mr_{s.id}.png', np.stack([0 * r, r * 255, 0 * r + 128], -1).astype(np.uint8))
        print(s.id, 'trim: triangles', len(T), 'picture used to row', s.sheet.y + s.sheet.h)


def max_ray(k, d):
    """Where a ray from the middle leaves a convex outline."""
    a, b = k, np.roll(k, -1, 0)
    e = b - a
    den = d[0] * e[:, 1] - d[1] * e[:, 0]
    with np.errstate(divide='ignore', invalid='ignore'):
        t = (a[:, 0] * e[:, 1] - a[:, 1] * e[:, 0]) / den
        u = (a[:, 0] * d[1] - a[:, 1] * d[0]) / den
    ok = (t > 0) & (u >= -1e-9) & (u <= 1 + 1e-9)
    return t[ok].max()


def flower(c, x, y, r, C, line=True):
    """The round blossom badge of the officers."""
    g, l, d, ln = [C[k].tolist() for k in ('gold', 'gold_light', 'gold_shade', 'line')]
    for k, (rad, col) in enumerate(((1.14, ln), (1.0, g)) if line else ((1.0, d),)):
        for i in range(8):
            a = i / 8 * 2 * np.pi + np.pi / 8
            cv2.circle(
                c,
                (int(x + np.cos(a) * r * 0.62), int(y + np.sin(a) * r * 0.62)),
                int(r * 0.36 * rad + (r * 0.10 if col == ln else 0)),
                col,
                -1,
                cv2.LINE_AA,
            )
        cv2.circle(c, (x, y), int(r * 0.66), col, -1, cv2.LINE_AA)
    for i in range(8):
        a = i / 8 * 2 * np.pi
        cv2.line(
            c,
            (int(x + np.cos(a) * r * 0.34), int(y + np.sin(a) * r * 0.34)),
            (int(x + np.cos(a) * r * 0.86), int(y + np.sin(a) * r * 0.86)),
            d if line else ln,
            max(1, int(r * 0.10)),
            cv2.LINE_AA,
        )
    cv2.circle(c, (x, y), int(r * 0.30), ln, -1, cv2.LINE_AA)
    cv2.circle(c, (x, y), int(r * 0.22), l, -1, cv2.LINE_AA)


def carried(id, V0, V, W, q):
    """The parts on the body in its rest pose: each point moves as the cloth under its spot moved, and takes the weights of that spot. V0: the body in the T-pose, V: in the rest pose."""
    from scipy.spatial import cKDTree

    hd = np.load(f'work/body/{id}.npz')['ishead']
    on = q['head'] if 'head' in q else np.zeros(len(q['A']), bool)
    u, inv = np.unique(np.round(np.c_[q['A'], on], 5), axis=0, return_inverse=True)
    d, j = np.zeros((len(u), 12)), np.zeros((len(u), 12), int)
    for k in (0, 1):  # what sits on the head holds on to the head
        m = u[:, 3] == k
        b = np.nonzero(hd == k)[0]
        if m.any():
            d[m], i = cKDTree(V0[b]).query(u[m, :3], k=12)
            j[m] = b[i]
    w = np.exp(-((d / np.maximum(d[:, :1] + 0.008, 0.012)) ** 2))
    w /= w.sum(1, keepdims=True)
    mv = ((V[j] - V0[j]) * w[..., None]).sum(1)
    wt = (W[j] * w[..., None]).sum(1)
    k = inv.ravel()
    P, wt = q['P'] + mv[k], wt[k]
    for g in np.unique(q['stiff'][q['stiff'] > 0]):  # card and metal turn as one piece
        m = q['stiff'] == g
        a, b_ = q['P'][m], P[m]
        ca, cb = a.mean(0), b_.mean(0)
        U, _, Vt = np.linalg.svd((a - ca).T @ (b_ - cb))
        R = Vt.T @ np.diag([1, 1, np.linalg.det(Vt.T @ U.T)]) @ U.T
        P[m] = (a - ca) @ R.T + cb
        wt[m] = wt[m].mean(0)
    return P, wt


if __name__ == '__main__':
    Parts(sys.argv[1]).done()
