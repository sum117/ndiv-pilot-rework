"""Reads a jacket off its drawings. Each one was drawn over the pilot's own casual drawing, so what differs from that drawing is the jacket.
Gives outlines in metres (the shape) and clean colours for every point of the cloth (the painting)."""

import sys, json, os, numpy as np, cv2

sys.path.insert(0, __file__.rsplit('/', 2)[0])
from scipy import ndimage as nd
from tools import project

VIEWS = ('front', 'back', 'left_side')
CX, Y0, PX = 511.5, 973.5, 923 / 1.838


def load(id, style):
    b, o = project.split(id)
    f = lambda p: cv2.imread(p)
    return {
        v: (f(f'{project.ROOT}/pilots/{b}/refs/{o}/{v}.png'), f(f'{project.ROOT}/pilots/{b}/refs/jacket_{style}/{v}.png')) for v in VIEWS
    }


def figure(im):
    """The drawn figure: everything that is not the plain background, holes included."""
    bg = np.median(np.r_[im[:20].reshape(-1, 3), im[:, :20].reshape(-1, 3)], 0)
    m = (np.abs(im.astype(float) - bg).max(2) > 22).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3)))
    n, l, s, _ = cv2.connectedComponentsWithStats(m)
    m = (l == 1 + s[1:, 4].argmax()).astype(np.uint8)
    inv = (1 - m).astype(np.uint8)
    n, l, s, _ = cv2.connectedComponentsWithStats(inv)
    for k in range(1, n):
        if s[k, 4] < 400:
            m[l == k] = 1
    return m > 0


class Drawing:
    def __init__(s, id, style, c={}):
        s.im = load(id, style)
        s.c = c
        s.fig = {v: (figure(a), figure(b)) for v, (a, b) in s.im.items()}
        s.mask = {}
        for v, (a, b) in s.im.items():
            A, B = [cv2.cvtColor(cv2.GaussianBlur(k, (0, 0), 1.2).astype(np.float32) / 255, cv2.COLOR_BGR2Lab) for k in (a, b)]
            d = np.linalg.norm((A - B) * [0.6, 1, 1], axis=2)
            m = ((d > 9) & s.fig[v][1]).astype(np.uint8)
            m[:120] = 0
            m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7))), cv2.MORPH_OPEN, np.ones((5, 5)))
            n, l, q, _ = cv2.connectedComponentsWithStats(m)
            keep = np.zeros(n, bool)
            keep[1:] = q[1:, 4] > 1500
            m = keep[l]
            for q in s.c.get('cover', {}).get(v, []):
                m = m | s.area([q], v)  # cloth as dark as what lies under it is not seen by itself
            s.mask[v] = nd.binary_fill_holes(m)
        s.measure()

    def measure(s):
        """Outlines in metres, both sides averaged: how far the cloth stands off her body, its hem, its front edge, its cuffs."""
        rows = np.arange(int(W(1.62)), int(W(0.93)))
        s.ys = Y(rows)[::-1]
        j, c = s.mask['front'], s.fig['front'][0]
        xs = X(np.arange(1024))
        sm = lambda a, k=3.0: nd.gaussian_filter1d(a, k)
        # sleeves: columns from the armpit to the cuff, in both views
        s.xs = np.arange(0.16, 0.72, 1 / PX)
        s.sleeve = {}
        for v, k in (('front', 1), ('back', -1)):
            for sg in (1, -1):
                q = []
                for M in (s.mask[v], s.fig[v][0]):
                    col = np.round(U(s.xs * sg * k)).astype(int)
                    T = np.full(len(col), np.nan)
                    B = T.copy()
                    for i, cc in enumerate(col):
                        r = np.nonzero(M[: int(W(1.30)), cc])[0]
                        r = r[r > W(1.60)]
                        if len(r) > 4:
                            T[i], B[i] = Y(r[0]), Y(r[-1])
                    q.append((T, B))
                (T, B), (t, b) = q
                ok = np.isfinite(T)
                end = s.xs[ok].max()
                pit = s.xs[np.nonzero(B > Y(int(W(1.30)) - 2))[0].min()] if (B > Y(int(W(1.30)) - 2)).any() else 0.2
                use = ok & (s.xs > pit + 0.03) & (s.xs < end - 0.004)
                f = lambda a: np.interp(s.xs, s.xs[use], sm(a[use], 2.0))
                T2 = np.interp(s.xs, s.xs[ok & (s.xs < end - 0.004)], nd.gaussian_filter1d(T[ok & (s.xs < end - 0.004)], 4))
                s.sleeve[v, sg] = dict(top=T2, bot=f(B), over=f(T - t), under=f(b - B), end=end, pit=pit)
        s.cuff = np.mean([q['end'] for q in s.sleeve.values()])
        s.pit = max(q['pit'] for q in s.sleeve.values())

        # trunk, below the sleeves
        def wide(M, v):
            o = np.full((2, len(rows)), np.nan)
            for i, r in enumerate(rows):
                for h, sg in enumerate((1, -1)):
                    x = xs * sg
                    k = np.nonzero(M[r] & (x > 0) & (x < 0.24))[0]
                    if len(k) and x[k].max() < 0.235:
                        o[h, i] = x[k].max()
            return o[:, ::-1]

        s.wide = {v: wide(s.mask[v], v) for v in ('front', 'back')}
        s.body_wide = np.nanmean(np.r_[wide(s.fig['front'][0], 0), wide(s.fig['back'][0], 0)], 0)
        e = np.full((2, len(rows)), np.nan)
        for i, r in enumerate(rows):
            for h, sg in enumerate((1, -1)):
                x = xs * sg
                k = np.nonzero(j[r] & (x > -0.02) & (x < 0.24))[0]
                if len(k):
                    e[h, i] = x[k].min()
        e = e[:, ::-1]
        s.edge = e
        s.open = float(np.nanmedian(e[:, (s.ys > 1.12) & (s.ys < 1.35)])) > 0.012

        # side view: she looks to the left, so forward is minus
        def deep(M):
            o = np.full((2, len(rows)), np.nan)
            for i, r in enumerate(rows):
                k = np.nonzero(M[r])[0]
                if len(k):
                    o[:, i] = -X(k.min()), -X(k.max())
            return o[:, ::-1]

        s.deep = deep(s.mask['left_side'])
        s.body_deep = deep(s.fig['left_side'][0])
        s.hem = {}
        for v in ('front', 'back'):
            x = np.arange(0, 0.2, 1 / PX)
            h = []
            for sg in (1, -1):
                col = np.round(U(x * sg)).astype(int)
                q = [np.nonzero(s.mask[v][int(W(1.25)) : int(W(0.9)), c])[0] for c in col]
                h.append([Y(int(W(1.25)) + k.max()) if len(k) else np.nan for k in q])
            h = np.nanmean(np.array(h), 0)
            ok = np.isfinite(h)
            h[ok] = nd.gaussian_filter1d(nd.median_filter(h[ok], 41, mode='nearest'), 5)
            if v in s.c.get('hem_drawn', {}):
                h = np.interp(x, *np.array(s.c['hem_drawn'][v], float).T)
            s.hem[v] = (x, h)

    def stand_off(s):
        """Rows of [height, front, side, back]: metres the cloth stands off her body. Above the armpit it keeps the last value."""
        side = np.nanmean(np.r_[s.wide['front'], s.wide['back']], 0) - s.body_wide
        back = s.body_deep[1] - s.deep[1]
        front = s.deep[0] - s.body_deep[0]
        ok = np.isfinite(side) & np.isfinite(back) & (s.ys < 1.33)
        y = s.ys[ok]
        g = lambda a: nd.gaussian_filter1d(np.maximum(a[ok], 0.004), 3.0)
        return y, g(np.nan_to_num(front, nan=0.004)), g(side), g(back)

    def fit(s, c, w):
        """The numbers of the drawing in the words of a jacket style. c['fit'] draws the cloth in towards her: the share of the drawn distance that stays at front, side, back, over and under the arm."""
        k = c.get('fit', [1.0, 0.5, 0.7, 1.0, 0.55])
        L = w.L
        x0 = project.body(w.id)['joints']['shoulder_x']
        y, f, sd, b = s.stand_off()
        c['stand_off'] = np.c_[y, f * k[0], sd * k[1], b * k[2]]
        n = len(s.xs)
        o, u = [np.mean([q[i] for q in s.sleeve.values()], 0) for i in ('over', 'under')]
        c['sleeve_off'] = np.c_[(s.xs - x0) / L, np.maximum(o * k[3], 0.005), np.maximum(u * k[4], 0.005)]
        c['cuff'] = (s.cuff - x0) / L
        half = np.nanmean(np.r_[s.wide['front'], s.wide['back']], 0)
        low = np.nanmedian(half[(s.ys > 1.12) & (s.ys < 1.2)])
        rows = []
        for v, back in (('front', 0), ('back', 1)):
            x, h = s.hem[v]
            ok = np.isfinite(h) & (x < low * 0.86)
            t = np.arcsin(np.clip(x[ok] / low, 0, 1)) / np.pi
            h = nd.gaussian_filter1d(nd.median_filter(h[ok], 31, mode='nearest'), 6)
            rows += list(zip(1 - t if back else t, h))
        rows = np.array(sorted(rows))
        g = np.linspace(0, 1, 201)
        rows = np.c_[g, nd.gaussian_filter1d(np.interp(g, rows[:, 0], rows[:, 1]), c.get('hem_calm', 14), mode='nearest')]
        c['hem_round'] = rows
        c['hem'] = float(rows[:, 1].min())
        if s.open:
            e = np.nanmean(s.edge, 0)
            ok = np.isfinite(e) & (s.ys > rows[0, 1] + 0.01) & (s.ys < 1.44)
            c['open'] = np.c_[s.ys[ok], nd.gaussian_filter1d(nd.median_filter(e[ok], 15, mode='nearest'), 5)][::8].tolist()
        else:
            c['open'] = None
        return c

    def area(s, polys, v):
        """Pixels inside polygons given in metres, on both sides of the middle in the front and back views."""
        m = np.zeros((1024, 1024), np.uint8)
        for q in polys:
            q = np.array(q, float)
            for g in (1, -1) if v != 'left_side' else (-1,):
                cv2.fillPoly(m, [np.round(np.stack([U(q[:, 0] * g), W(q[:, 1])], 1)).astype(np.int32)], 255)
        return m > 0

    def clean(s, v):
        """The drawing without what is drawn twice: "erase" fills from the edges, "copy" [polygon, out, up] takes the cloth lying that far away."""
        im = s.im[v][1].copy()
        m = s.area(s.c.get('erase', {}).get(v, []), v).astype(np.uint8) * 255
        yy, xx = np.mgrid[:1024, :1024].astype(np.float32)
        for q, dx, dy in s.c.get('copy', {}).get(v, []):
            side = np.where(xx > CX, 1, -1) if v != 'left_side' else -1
            far = cv2.remap(im, (xx + PX * dx * side).astype(np.float32), yy - PX * dy, cv2.INTER_LINEAR)
            k = cv2.GaussianBlur(s.area([q], v).astype(np.float32), (0, 0), 1.2)[:, :, None]
            im = (far * k + im * (1 - k)).astype(np.uint8)
        if m.any():
            m[(cv2.dilate(m, np.ones((21, 21))) > 0) & ~nd.binary_erosion(s.fig[v][1], iterations=2)] = (
                255  # an erased edge is filled from the cloth, never from the background
            )
        return cv2.bilateralFilter(cv2.inpaint(im, m, 4, cv2.INPAINT_TELEA) if m.any() else im, 7, 22, 3).astype(np.float32)

    def paint(s, J, P, part, th, a, phi, c, ds):
        """The colour of each point of trunk and sleeves, read from the drawing that sees it best. P is where the point is in the drawing's pose."""
        S = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
        im = {v: s.clean(v) for v in VIEWS}
        smp = lambda v, c_, r: np.stack([nd.map_coordinates(im[v][:, :, k], [r, c_], order=1, mode='nearest') for k in (2, 1, 0)], 1)
        out = np.zeros((len(P), 3))
        T = part == 'trunk'
        x, y, z = P[T].T
        t = th[T]
        sg = np.where(x >= 0, 1, -1)
        ax = np.abs(x)
        ys = s.ys
        fill = lambda q, alt: np.where(np.isfinite(q), q, alt)
        Vt, w = J.V[J.trunk] + J.move[J.trunk], J.w
        k = np.clip(((Vt[:, 1] - ys[0]) / (ys[1] - ys[0])).astype(int), 0, len(ys) - 1)
        ext = lambda v, f, i0: (
            lambda o: (
                (np.maximum if f > 0 else np.minimum).at(o, k, v)
                or nd.gaussian_filter1d(nd.maximum_filter1d(o, 9) if f > 0 else nd.minimum_filter1d(o, 9), 7)
            )
        )(np.full(len(ys), i0))
        wg = ext(np.abs(Vt[:, 0]), 1, 0.05)
        zf, zb = ext(Vt[:, 2], 1, -0.05), ext(Vt[:, 2], -1, 0.0)
        I = lambda q: np.interp(y, ys, q)
        hold = S(1.33, 1.38, ys)
        hr = c['hem_round']
        hg = np.interp(t, hr[:, 0], hr[:, 1])
        low = lambda r, h: r - 0  # rows
        eg = np.interp(y, *np.array(c['open'], float).T) if c.get('open') else 0 * y
        seam = c.get('seam_drawn', 0.176)
        fade = c.get('hem_fade', [0, 0.09])  # how high above the hem the colours still follow the drawn hem
        col = {}
        for v, kk in (('front', 1), ('back', -1)):
            e = np.nanmean(s.edge, 0) if (v == 'front' and s.open) else 0 * ys
            e = np.interp(ys, ys[np.isfinite(e)], e[np.isfinite(e)])
            q = np.zeros((len(x), 3))
            for h, g in enumerate((1, -1)):
                m = sg == g
                wd = s.wide[v][h if kk > 0 else 1 - h]
                wd = np.where(np.isfinite(wd) & (ys < 1.36), wd, np.nan)
                ok = np.isfinite(wd)
                rat = np.interp(ys, ys[ok], (wd / wg)[ok])
                rat = rat * (1 - hold) + hold * (seam - 0.007) / np.maximum(wg, 0.1)
                wd = np.where(ok, fill(wd, 0), seam)
                Wd, Wg, Ed = I(wg * rat)[m], I(wg)[m], I(e)[m]
                Eg = eg[m] if v == 'front' else 0 * Ed
                r = np.maximum(Wg - Eg, 0.02)
                xx = Ed + (ax[m] - Eg) + (Wd - Ed - r) * np.clip((ax[m] - Eg) / r, 0, 1) ** 3
                lim = np.where(y[m] > 1.35, seam - 0.007, I(np.where(ok, wd, 0.3))[m] - 0.010)
                xx = np.minimum(xx, lim)
                hx, hh = s.hem[v]
                o = np.isfinite(hh)
                hd = np.interp(np.minimum(xx, 0.15), hx[o], hh[o])
                yy = (
                    y[m]
                    + (hd - hg[m]) * (1 - S(*fade, y[m] - hg[m]))
                    + c.get('level', [0, 0])[int(kk < 0)] * S(0.25, 0.5, np.where(kk > 0, t[m], 1 - t[m])) * S(1.15, 1.30, y[m])
                )
                yy = np.maximum(yy, hd + 0.009)
                cc = U(xx * g * kk)
                top = np.array([Y(np.nonzero(s.mask[v][:, int(i)])[0].min()) if s.mask[v][:, int(i)].any() else 1.5 for i in range(1024)])
                yy = np.minimum(yy, top[np.clip(np.round(cc).astype(int), 0, 1023)] - 0.012)
                q[m] = smp(v, cc, W(yy))
            col[v] = q
        zfd, zbd = [np.interp(ys, ys[np.isfinite(q)], q[np.isfinite(q)]) for q in s.deep]
        lo_ = max(q[1] for q in c['side_hem']) + 0.012 if c.get('side_hem') else 0
        zfd, zbd = [np.interp(np.maximum(ys, lo_), ys, q) for q in (zfd, zbd)]
        zfd = np.interp(ys, *np.array(c['side_edge'], float).T) if c.get('side_edge') else zfd
        u = np.clip((z - I(zb)) / np.maximum(I(zf) - I(zb), 0.05), 0, 1)
        zz = I(zbd) + 0.008 + u * (I(zfd) - I(zbd) - 0.016)
        cc = CX - PX * zz
        m = s.mask['left_side']
        bot = np.array([Y(np.nonzero(m[:, i])[0].max()) if m[:, i].any() else np.nan for i in range(1024)])
        o = np.isfinite(bot)
        bot = nd.median_filter(np.interp(np.arange(1024), np.nonzero(o)[0], bot[o]), 21)
        hd = (
            np.interp(zz, *np.array(sorted(c['side_hem']), float).T)
            if c.get('side_hem')
            else bot[np.clip(np.round(cc).astype(int), 0, 1023)]
        )
        yy = np.maximum(y + (hd - hg) * (1 - S(*fade, y - hg)), hd + 0.009)
        col['side'] = smp('left_side', cc, W(yy))
        t1, t2 = c.get('side_view', [0.20, 0.72])
        up = S(1.30, 1.345, y)
        t1 = t1 * (1 - up) + 0.5 * up
        t2 = t2 * (1 - up) + 0.5 * up
        b = 0.012
        f = 1 - S(t1 - b, t1 + b, t)
        k = S(t2 - b, t2 + b, t)
        o = np.clip(1 - f - k, 0, 1)
        out[T] = (col['front'] * f[:, None] + col['back'] * k[:, None] + col['side'] * o[:, None]) / (f + k + o)[:, None]
        x0 = project.body(w.id)['joints']['shoulder_x']
        top_in = c.get('sleeve_top', 0.015)
        for name, g in (('sleeve_l', 1), ('sleeve_r', -1)):
            m = part == name
            lo = seam + 0.009
            xx = x0 + a[m]
            d = lo - xx
            xx = np.minimum(
                np.where(d > 0, lo + (0 if c.get('hidden') == 'hold' else np.abs((d + 0.03) % 0.06 - 0.03)), xx),
                s.cuff - c.get('cuff_line', 0.011),
            )
            t = np.abs(phi[m] - 0.5) * 2
            mix = []
            for v, kk in (('front', 1), ('back', -1)):
                q = s.sleeve[v, g]
                tp, bt = np.interp(xx, s.xs, q['top']), np.interp(xx, s.xs, q['bot'])
                f = 0.5 * (0.5 - 0.5 * np.cos(np.pi * t)) + 0.5 * t
                mix.append(smp(v, U(xx * g * kk), W(tp - top_in - (tp - bt - top_in - 0.009) * f)))
            r = np.minimum(t, 1 - t)
            d = np.where(phi[m] < 0.5, -1, 1) * r
            k = S(-0.05, 0.05, d)[:, None]
            out[m] = mix[0] * (1 - k) + mix[1] * k
        return out

    def paint_collar(s, cu, cv, c):
        """The collar lies between two drawn lines, "in" (towards her neck) and "out", each from the front end to the shoulder or from the middle of the back to the shoulder."""
        q = c['collar_drawn']
        im = {v: s.clean(v) for v in VIEWS}
        t = np.minimum(cu, 1 - cu)
        m = q.get('shoulder', 0.27)
        a, b = q['face']
        v = np.clip(np.where(cv < b, (cv - a) / (b - a), 1 - (cv - b) / (1 - b)), 0, 1)
        v = 0.10 + 0.80 * v
        out = np.zeros((len(cu), 3))

        def along(P, u):
            P = np.array(P, float)
            L = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
            return np.stack([np.interp(u * L[-1], L, P[:, k]) for k in (0, 1)], 1)

        for view, kk, w, u in (
            ('front', 1, t < m, np.clip(t / m, 0.03, 0.98)),
            ('back', -1, t >= m, np.clip((0.5 - t) / (0.5 - m), 0, 0.98)),
        ):
            i, o = along(q[view]['in'], u[w]), along(q[view]['out'], u[w])
            p = o + (i - o) * v[w][:, None]
            out[w] = np.stack([nd.map_coordinates(im[view][:, :, k], [W(p[:, 1]), U(p[:, 0] * kk)], order=1) for k in (2, 1, 0)], 1)
        return out


X = lambda px: (px - CX) / PX
Y = lambda py: (Y0 - py) / PX
U = lambda x: CX + PX * np.asarray(x)
W = lambda y: Y0 - PX * np.asarray(y)
if __name__ == '__main__':
    import sys

    out = []
    for st in sys.argv[2:]:
        D = Drawing(os.environ.get('ID', 'female_casual'), st)
        r = []
        for v in VIEWS:
            im = D.im[v][1].copy()
            e = cv2.morphologyEx(D.mask[v].astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3))) > 0
            im[~D.mask[v]] = (im[~D.mask[v]] * 0.35 + 160).clip(0, 255)
            im[e] = (0, 0, 255)
            r.append(im[230:560])
        out.append(np.concatenate(r, 1))
        y, f, sd, b = D.stand_off()
        print(st, 'open' if D.open else 'closed', 'cuff at %.3f' % D.cuff, 'armpit %.3f' % D.pit)
        print(' height', np.round(y[::14], 3))
        print(' front ', np.round(f[::14] * 1000, 1))
        print(' side  ', np.round(sd[::14] * 1000, 1))
        print(' back  ', np.round(b[::14] * 1000, 1))
        q = D.sleeve['front', 1]
        k = slice(0, None, 28)
        print(' sleeve x', np.round(D.xs[k], 3))
        print(' over ', np.round(q['over'][k] * 1000, 1))
        print(' under', np.round(q['under'][k] * 1000, 1))
        print(' edge', np.round(np.nanmean(D.edge, 0)[::20], 3))
        print(' hem front', np.round(D.hem['front'][1][::10], 3), 'back', np.round(D.hem['back'][1][::10], 3))
    cv2.imwrite(sys.argv[1], np.concatenate(out))
