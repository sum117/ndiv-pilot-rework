"""How round the outline of a wig is. ./py tools/hair_outline.py [out.png] female_hair_bob …        no wig: all of them. HAIR=<folder> reads the wigs from another place, for a before and after.
Grey is the skull, green the ponytail on the same head, black the wig, a red ring its sharpest corner. Spikes and gaps thinner than 14 mm do not count, and neither do the buns and tails that "round" of the wig names in "leave".
corner: the most the outline turns within 30 mm, in degrees (a round head has 16). flat: the longest stretch that turns less than 5 degrees per 30 mm, in mm. off: distance from the skull in mm, for each eighth of the outline."""

import sys, os, functools, numpy as np, cv2
from concurrent.futures import ProcessPoolExecutor
from scipy.ndimage import gaussian_filter1d as g

sys.path.insert(0, __file__.rsplit('/', 2)[0])
from tools import project, hair_shape

VIEW = dict(profile=(90, 0), half=(45, 0), quarter=(65, 0), back=(180, 0), above=(150, 50), top=(180, 89.9))
K = 2500
N = 1100
G = np.float32  # K pixels per metre
ball = lambda mm: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * round(mm * K / 1000) + 1,) * 2)


def shape(P, T, mid, yaw, pitch):
    y, p = np.radians([yaw, pitch])
    r = np.array([np.cos(y), 0, -np.sin(y)])
    f = np.array([np.sin(y) * np.cos(p), np.sin(p), np.cos(y) * np.cos(p)])
    X = P - mid
    q = np.stack([N / 2 + K * X @ r, N / 2 - K * X @ np.cross(f, r)], 1)
    m = np.zeros((N, N), np.uint8)
    [cv2.fillConvexPoly(m, t, 1, 8, 4) for t in np.round(q[T] * 16).astype(np.int32)]
    return m


def outline(m):
    """Points of the largest outline, 1 mm apart, and how much it turns within 30 mm there."""
    c = max(cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)[:, 0].astype(float)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.r_[c, c[:1]], axis=0), axis=1))]
    n = int(s[-1] / K * 1000)
    a = np.linspace(0, s[-1], n, endpoint=False)
    c = np.stack([np.interp(a, s, np.r_[c[:, i], c[:1, i]]) for i in (0, 1)], 1)
    c = g(c, 3, axis=0, mode='wrap')
    t = np.roll(c, -3, 0) - np.roll(c, 3, 0)
    t = np.unwrap(np.arctan2(t[:, 1], t[:, 0]))
    t = np.r_[t, t + np.sign(t[-1] - t[0]) * 2 * np.pi]
    i = np.arange(n)
    return c, np.roll(np.degrees(np.abs(t[i + 30] - t[i])), 15)


@functools.lru_cache(None)
def _skull_views(b):
    top, V, H = hair_shape.head(b)
    H = H[(V[H][..., 1] > top - 0.24).all(1)]
    mid = np.array([0, top - 0.105, -0.014])
    r = lambda a, q: np.array([np.linalg.norm(q[np.abs((a - t + 180) % 360 - 180) < 4], axis=1).max() for t in range(0, 181, 45)])
    views = {}
    for v, a in VIEW.items():
        sk = shape(V, H, mid, *a)
        e, _ = outline(sk)
        e = (e - N / 2) / K * 1000
        ea = np.degrees(np.arctan2(-e[:, 1], e[:, 0])) % 360
        views[v] = (sk, r(ea, e))
    return mid, views


def _max_run(mask, cap):
    a = np.r_[mask, mask]
    if a.all():
        return cap
    if not a.any():
        return 0
    z = np.flatnonzero(~a)
    runs = np.diff(np.r_[-1, z, len(a)]) - 1
    return min(int(runs.max()), cap)


def measure(w, d):
    b = project.split(w)[0]
    h = np.load(f'{d}/{w}.npz')
    P, I = h['P'], h['I']
    mid, sk_views = _skull_views(b)
    k = (h if 'leave' in h else np.load(f'work/hair/{w}.npz')).get('leave', [])
    I = I[~k] if len(k) == len(I) else I
    r = lambda a, q: np.array([np.linalg.norm(q[np.abs((a - t + 180) % 360 - 180) < 4], axis=1).max() for t in range(0, 181, 45)])
    out = {}
    for v, a in VIEW.items():
        sk, sk_r = sk_views[v]
        m = sk | shape(P, I, mid, *a)
        o = cv2.morphologyEx(cv2.morphologyEx(cv2.copyMakeBorder(m, 60, 60, 60, 60, 0), cv2.MORPH_OPEN, ball(7)), cv2.MORPH_CLOSE, ball(7))[
            60:-60, 60:-60
        ]
        p, u = outline(o)
        q = (p - N / 2) / K * 1000
        dome = np.ones(len(p), bool) if v in ('top', 'above') else q[:, 1] < (10 if v != 'back' else 0)
        if v == 'above':
            dome = q[:, 1] < 40
        flat = _max_run((u < 5) & dome, len(u))
        ang = np.degrees(np.arctan2(-q[:, 1], q[:, 0])) % 360
        k = int(np.argmax(np.where(dome, u, -1)))
        out[v] = dict(corner=u[k], at=p[k], flat=flat, off=r(ang, q) - sk_r, wig=m, skull=sk, dome=dome)
    return out


if __name__ == '__main__':
    a = sys.argv[1:]
    png = a.pop(0) if a and a[0].endswith('.png') else None
    d = os.environ.get('HAIR', 'work/hair')
    wigs = a or [w for b in project.bodies() for w in project.wigs(b)]
    rows = []
    pony = measure('female_hair_ponytail', d)
    for b in {project.split(w)[0] for w in wigs}:
        _skull_views(b)
    print(
        '%-22s' % 'corner in degrees / flat in mm',
        *['%-11s' % v for v in VIEW],
        ' distance in profile: front, front top, top, back top, back',
    )
    if len(wigs) <= 1:
        measured = [measure(w, d) for w in wigs]
    else:
        with ProcessPoolExecutor(min(6, len(wigs))) as ex:
            measured = list(ex.map(measure, wigs, [d] * len(wigs)))
    for w, r in zip(wigs, measured):
        print(
            '%-30s' % w,
            *['%3.0f / %-5.0f' % (q['corner'], q['flat']) for q in r.values()],
            ' ',
            *['%.0f' % x for x in r['profile']['off'][[4, 3, 2, 1, 0]]],
        )
        row = []
        for v, q in r.items():
            im = np.full((N, N, 3), 255, np.uint8)
            im[q['skull'] > 0] = (215, 215, 215)
            for m, col, t in ((pony[v]['wig'], (90, 170, 60), 2), (q['wig'], (20, 20, 20), 4)):
                cv2.drawContours(im, cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], -1, col, t, 16)
            cv2.circle(im, tuple(int(x) for x in q['at']), 36, (40, 40, 230), 4, 16)
            cv2.putText(im, f'{w} {v}  {q["corner"]:.0f} deg  flat {q["flat"]:.0f}', (16, 46), 0, 1.15, (20, 20, 20), 3, 16)
            row.append(cv2.resize(im, (N * 2 // 5,) * 2, interpolation=cv2.INTER_AREA))
        rows.append(np.hstack(row))
    if png:
        cv2.imwrite(png, np.vstack(rows))
