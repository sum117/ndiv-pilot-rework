"""Measures every clip on the finished pilots: what goes into the body, where the soles are, which joints lose volume, how the wrists twist, how far a planted foot slides.
clipcheck.py DUMP [out=FILE.md] [cases=a,b] [models=a,b]      DUMP: bone poses of the game's own code (tools/clip_run.py dump)
All lengths are cm on a pilot 1.84 m tall, as the files are. In the base she stands 1.44 m, in the field 1.56 m."""

import sys, os, json, numpy as np

sys.path.insert(0, __file__.rsplit('/', 2)[0])
from tools.clip_body import *
from tools.clip_pose import takes
from tools.project import STAGE
from scipy.spatial.transform import Rotation as R
from concurrent.futures import ProcessPoolExecutor

GLB = {
    'female_casual': 'female_casual_bob',
    'female_hardsuit': 'female_hardsuit_bob',
    'female_uniform': 'female_uniform_bob',
    'male_casual': 'male_casual_crewcut',
    'male_hardsuit': 'male_hardsuit_crewcut',
    'male_uniform': 'male_uniform_crewcut',
}
CAST = {
    'female_casual': 'master_bob',
    'female_hardsuit': 'hardsuit_hd_rigged',
    'female_uniform': 'female_uniform_rigged',
    'male_casual': 'm_crewcut',
    'male_hardsuit': 'mhs_crewcut',
    'male_uniform': 'mu_crewcut',
}
JOINTS = ('lowerarm', 'upperarm', 'calf', 'thigh', 'hand', 'foot')
SAY = {'lowerarm': 'elbow', 'upperarm': 'shoulder', 'calf': 'knee', 'thigh': 'hip', 'hand': 'wrist', 'foot': 'ankle'}
SPEED = {'walk': 1.25 / 0.7385, 'jog': 2.7 / 0.7385, 'sprint': 4.6 / 0.7385}  # (m/s on a pilot 1.84 m tall: kagari_walk.gd, chibi_lobby.gd)


def path(m):
    b = m.replace('_game', '')
    return f'{ROOT}/out/{GLB[b]}.glb' if b == m else f'{STAGE}/assets/pilots/set4/{CAST[b]}.glb'


_F = {}


def fig(m):
    if m not in _F:
        _F[m] = setup(Figure(path(m)))
    return _F[m]


def setup(f):
    """The patch round each joint, and the points that may not go into the body."""
    f.jp = {}
    for j in JOINTS:
        for s in SIDES:
            b = f.col[j + s]
            a = f.parent[b]
            ch = [k for k in range(f.n) if f.parent[k] == b]
            low = f.W[:, b] + sum(f.W[:, k] for k in ch)
            c = f.rest[b, :3, 3]
            L = np.linalg.norm(f.V - c, axis=1)
            near = L < ({'hand': 0.05, 'foot': 0.07}.get(j, 0.10))
            q = near & ((f.side == s) | (j in ('upperarm', 'thigh')))
            f.jp[j + s] = (b, f.F[q[f.F].all(1)])
    arm = np.isin(f.top, ('hand', 'lowerarm'))
    up = f.top == 'upperarm'
    for s in SIDES:
        up &= ~((f.side == s) & (np.linalg.norm(f.V - f.rest[f.col['upperarm' + s], :3, 3], axis=1) < 0.13))
    f.hands = np.flatnonzero(f.top == 'hand')
    f.fores = np.flatnonzero(f.top == 'lowerarm')
    f.ups = np.flatnonzero(up)
    f.probes = np.r_[f.hands, f.fores, f.ups]
    f.trunk_vi, inv = np.unique(f.trunk, return_inverse=True)
    f.trunk_f = inv.reshape(-1, 3)
    f.vol0 = {k: cone(f.V, t, f.rest[b, :3, 3]) for k, (b, t) in f.jp.items()}
    f.base = {}
    for k in ('hands', 'fores', 'ups'):
        q = getattr(f, k)
        f.base[k] = np.maximum(inside(f.V[f.trunk_vi], f.trunk_f, f.V[q])[0], 0)
    return f


ROLL = 60  # degrees an upper arm may turn round its own axis against the collarbone; above it the shoulder pinches like a sweet wrapper


def cone(P, T, c):
    a, b, d = (P[T[:, k]] - c for k in range(3))
    return np.einsum('ij,ij->', a, np.cross(b, d)) / 6


def twist(q, ax):
    """Turn of the rotation q round the axis ax, degrees, and the rest of it."""
    v = q.as_quat()
    p = v[:, :3] @ ax
    t = np.degrees(2 * np.arctan2(p, v[:, 3]))
    t = (t + 180) % 360 - 180
    s = np.degrees(2 * np.arccos(np.clip(np.hypot(p, v[:, 3]), 0, 1)))
    return t, s


def take(a):
    e, G, _ = a
    f = fig(e['model'])
    G = G[:, [e['bones'].index(b) for b in f.names]]
    n = len(G)
    out = {'case': e['case'], 'model': e['model'], 'frames': n, 'seconds': e['seconds']}
    dep = {k: np.zeros(n) for k in ('hands', 'fores', 'ups')}
    spot = {}
    vol = {k: np.zeros(n) for k in f.jp}
    low = np.zeros(n)
    lowb = np.zeros(n)
    soles = {s: [] for s in SIDES}
    Q = f.probes
    for i in range(n):
        P = f.skin(G[i])
        d, c, fi = inside(P[f.trunk_vi], f.trunk_f, P[Q])
        at = 0
        for k in dep:
            q = getattr(f, k)
            x = d[at : at + len(q)] - f.base[k]
            x = np.where(d[at : at + len(q)] > 0, x, d[at : at + len(q)])
            w = x.argmax()
            dep[k][i] = x[w]
            if k not in spot or x[w] > spot[k][0]:
                h = f.trunk[fi[at + w]][0]
                spot[k] = (float(x[w]), i, f.topb[q[w]], f.topb[h], [round(float(z), 3) for z in f.V[h]])
            at += len(q)
        for k, (b, t) in f.jp.items():
            vol[k][i] = cone(P, t, G[i][b][:, 3]) / f.vol0[k]
        so = P[f.sole]
        low[i] = so[:, 1].min()
        lowb[i] = P[~np.isin(f.top, ('hand', 'lowerarm', 'foot', 'ball', 'calf')), 1].min()
        for s in SIDES:
            soles[s].append(so[f.side[f.sole] == s])
    soles = {s: np.array(x) for s, x in soles.items()}
    times = np.array(e['times'][:n])
    g = lambda x: round(float(x) * 100, 1)
    for k in dep:
        out[k] = g(dep[k].max())
        out[k + '_part'] = round(float((dep[k] > 0.004).mean()), 2)
        out[k + '_at'] = [round(float(times[spot[k][1]]), 2), *spot[k][2:]]
    out['sole_low'], out['sole_high'], out['body_low'] = g(low.min()), g(low.max()), g(lowb.min())
    out['vol'] = {k: (round(float(v.min()), 2), round(float(times[v.argmin()]), 2)) for k, v in vol.items()}
    M = lambda b: R.from_matrix(np.stack([x[f.col[b]][:, :3] for x in G]))
    out['wrist'] = {}
    for s in SIDES:
        for ch, pa, ax in (('hand' + s, 'lowerarm' + s, None), ('lowerarm' + s, 'upperarm' + s, None)):
            rel = M(pa).inv() * M(ch)
            r0 = R.from_matrix(np.linalg.inv(f.rest[f.col[pa]][:3, :3]) @ f.rest[f.col[ch]][:3, :3])
            x = rel * r0.inv()
            t, b = twist(x, np.array([0, 1.0, 0]))
            k = np.abs(t).argmax()
            out['wrist'][ch] = (round(float(t[k])), round(float(b.max())), round(float(times[k]), 2))
    out['roll'] = {}
    for s in SIDES:
        x = f.r.T[f.r.idx['lowerarm' + s]]
        t = twist(R.from_quat(f.r.Q[f.r.idx['upperarm' + s]]).inv() * M('clavicle' + s).inv() * M('upperarm' + s), x / np.linalg.norm(x))[0]
        k = np.abs(t).argmax()
        out['roll']['upperarm' + s] = (round(float(t[k])), round(float(times[k]), 2))
    if e['case'] in SPEED and n > 4:  # the ground goes by at the speed of the game: how far the points that carry go over it in one step
        v = SPEED[e['case']]
        dt = e['seconds'] / n
        sl = []
        for s in SIDES:
            p = soles[s]
            y = p[:, :, 1].min(1)
            w = np.exp(-(p[:, :, 1] - y[:, None]) / 0.006)
            w /= w.sum(1, keepdims=True)
            q = np.roll(p, -1, 0)
            ww = (w + np.roll(w, -1, 0)) / 2
            mv = np.einsum('ij,ijk->ik', ww, q - p)
            on = (y < np.sort(y)[max(1, n // 20)] + 0.005) & (mv[:, 2] < -0.35 * v * dt)
            st = [k for k in range(n) if on[k] and not on[k - 1]]
            worst = 0.0
            for a in st:
                at, run = np.zeros(3), [np.zeros(3)]
                k = a
                while on[k % n] and k < a + n:
                    at = at + mv[k % n] * [1, 0, 1] + [0, 0, v * dt]
                    run.append(at)
                    k += 1
                run = run[1:-1]  # (not the frames where it lands and leaves)
                if len(run) > 0.3 * on.sum():
                    worst = max(worst, np.linalg.norm(np.ptp(run, axis=0)))
            sl.append(g(worst))
        out['slide'] = sl
    return out


def measure(dump, cases=None, models=None):
    J = [
        (e, G, 0)
        for e, G in takes(dump)
        if (not cases or e['case'] in cases) and (not models or e['model'] in models) and not e['missing'] and e['frames']
    ]
    J.sort(key=lambda j: j[0]['model'])
    for m in sorted({j[0]['model'] for j in J}):
        fig(m)
    if len(J) <= 1:
        return [take(j) for j in J]
    with ProcessPoolExecutor(min(6, len(J))) as ex:
        return list(ex.map(take, J, chunksize=3))


def table(rs):
    order = [c['id'] for g in json.load(open(ROOT + '/config/clip_cases.json')).values() for c in g]
    T = [
        '| clip | outfit | hand in body | forearm | upper arm | sole low / high | thinnest elbow | knee | shoulder | hip | wrist twist l / r | forearm twist l / r | upper arm twist l / r | foot slide |',
        '|' + '---|' * 14,
    ]
    pc = lambda r, k: '%.1f (%d %%)' % (r[k], 100 * r[k + '_part']) if r[k] > 0.4 else '-'
    vo = lambda r, j: '%.2f' % min(r['vol'][j + s][0] for s in SIDES)
    for r in sorted(rs, key=lambda r: (order.index(r['case']), r['model'])):
        w = r['wrist']
        T.append(
            '| '
            + ' | '.join(
                [
                    r['case'],
                    r['model'].replace('_', ' '),
                    pc(r, 'hands'),
                    pc(r, 'fores'),
                    pc(r, 'ups'),
                    '%.1f / %.1f' % (r['sole_low'], r['sole_high']),
                    vo(r, 'lowerarm'),
                    vo(r, 'calf'),
                    vo(r, 'upperarm'),
                    vo(r, 'thigh'),
                    '%d / %d' % (w['hand_l'][0], w['hand_r'][0]),
                    '%d / %d' % (w['lowerarm_l'][0], w['lowerarm_r'][0]),
                    ' / '.join(
                        '%d' % r['roll']['upperarm' + s][0] + ' **over %d**' % ROLL * (abs(r['roll']['upperarm' + s][0]) > ROLL)
                        for s in SIDES
                    ),
                    ' / '.join(map(str, r['slide'])) if 'slide' in r else '',
                ]
            )
            + ' |'
        )
    return '\n'.join(T)


if __name__ == '__main__':
    k = dict(a.split('=', 1) for a in sys.argv[2:] if '=' in a)
    sp = lambda x: k[x].split(',') if x in k else None
    rs = measure(sys.argv[1], sp('cases'), sp('models'))
    json.dump(rs, open(sys.argv[1] + '_check.json', 'w'))
    t = table(rs)
    for r in rs:
        for b, (a, at) in r['roll'].items():
            if abs(a) > ROLL:
                print(
                    'TOO FAR: %s, %s: %s turned %d degrees round its own axis at %.2f s (limit %d)'
                    % (r['case'], r['model'], b, a, at, ROLL)
                )
    if 'out' in k:
        open(k['out'], 'w').write(t + '\n')
    else:
        print(t)
