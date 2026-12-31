"""Quick pictures of clips on the finished pilots, without the game: each case a row, moments beside each other, front and side.
clip_sheet.py OUT.png [clips=DIR] [libs=DIR] [cases=a,b] [who=female_casual,male_hardsuit] [n=5] [views=0,75]     clips: fitted clips (.npz) instead of the library's"""

import sys, os, json, glob, numpy as np, cv2

sys.path.insert(0, __file__.rsplit('/', 2)[0])
from tools.clip_pose import *
from tools.clip_body import Figure
from tools.clipcheck import GLB
from concurrent.futures import ProcessPoolExecutor


def draw(f, P, yaw, size=(230, 330), span=2.0, mid=0.93):
    w, h = size[0] * 2, size[1] * 2
    y = np.radians(yaw)
    X = P @ np.array([np.cos(y), 0, -np.sin(y)])
    Z = P @ np.array([np.sin(y), 0, np.cos(y)])
    S = h / span
    p = np.stack([w / 2 + S * X, h / 2 - S * (P[:, 1] - mid)], 1)
    T = f.F
    n = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    L = np.array([0.35 * np.cos(y) + 0.55 * np.sin(y), 0.6, 0.55 * np.cos(y) - 0.35 * np.sin(y)])
    s = 0.55 + 0.5 * np.clip(n @ L * 0.6 + 0.4, 0, 1.2)
    im = np.full((h, w, 3), (196, 190, 186), np.uint8)
    cv2.line(im, (0, int(h / 2 + S * mid)), (w, int(h / 2 + S * mid)), (90, 90, 90), 2)
    front = n @ np.array([np.sin(y), 0, np.cos(y)]) > -0.05
    o = np.flatnonzero(front)
    o = o[np.argsort(Z[T[o]].max(1) * 0.5 + Z[T[o]].mean(1) * 0.5)]
    q = np.round(p * 8).astype(np.int32)[T]
    c = np.clip(f.C * s[:, None], 0, 255)
    for i in o:
        cv2.fillConvexPoly(im, q[i], c[i], cv2.LINE_8, 3)
    return cv2.resize(im, size, interpolation=cv2.INTER_AREA)


def row(a):
    c, who, o = a
    tr = {}
    for p in glob.glob(o['clips'] + '/*.npz') if o.get('clips') else []:
        k, n = os.path.basename(p)[:-4].split('_', 1)
        tr[k, n] = load(p)
    out = []
    for w in who:
        if c.get('only') and w.split('_')[0] not in c['only']:
            continue
        if c['kind'] == 'drill':
            w = w.split('_')[0] + '_uniform'
        f = Figure(f'{ROOT}/out/{GLB[w]}.glb')
        T = show(c, prep(f.r), w, o.get('libs'), tracks=tr)
        t = np.linspace(0, T.t[-1], int(o.get('n', 5)), endpoint=not c.get('loop', True) or bool(c.get('go')))
        G = world(T.cut(t), f.r, f)
        for v in o.get('views', '0,75').split(','):
            out.append(np.hstack([draw(f, f.skin(g), float(v)) for g in G]))
    im = np.vstack([np.hstack(out[k : k + 2]) for k in range(0, len(out), 2)])
    cv2.putText(im, c['id'], (6, 22), 0, 0.7, (20, 20, 160), 2)
    return im


if __name__ == '__main__':
    o = dict(a.split('=', 1) for a in sys.argv[2:])
    C = [
        c
        for g in json.load(open(ROOT + '/config/clip_cases.json')).values()
        for c in g
        if (not o.get('cases') or c['id'] in o['cases'].split(',')) and case(c)
    ]
    who = o.get('who', 'female_casual,male_hardsuit').split(',')
    with ProcessPoolExecutor(6) as ex:
        r = list(ex.map(row, [(c, who, o) for c in C]))
    w = max(i.shape[1] for i in r)
    cv2.imwrite(sys.argv[1], np.vstack([np.pad(i, ((0, 6), (0, w - i.shape[1]), (0, 0))) for i in r]))
