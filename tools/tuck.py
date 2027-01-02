"""What the game does to a pilot and a jacket when one is put on, and how a wrist keeps its width through it."""

import numpy as np

S = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))


def tuck(v, male, cloth):
    """wardrobe_fit.gd, _shape: what the game does to every stored point between y 0.92 and 1.57 when a jacket is worn."""
    v = v.copy()
    m = (v[:, 1] >= 0.92) & (v[:, 1] < 1.57)
    x, y, z = v[m].T.astype(float)
    sg = np.sign(x)
    ax = np.abs(x)
    cx = 0.20 + (1.403 - y) * 0.423 if male else 0.167 + (1.403 - y) * 0.47
    arm = S(cx - 0.114, cx - 0.045, ax)
    chest = S(0.95, 1.14, y) * (1 - S(1.38, 1.51, y))
    neck = S(1.37, 1.49, y) * (1 - S(0.09, 0.21, ax))
    lerp = lambda a, b, t: a + (b - a) * t
    if cloth:
        x = x + sg * (arm * ((ax - cx) * 0.065 * S(0.94, 1.07, y)) + (1 - arm) * ax * 0.035)
        z = z + (z + 0.015) * (0.04 + 0.14 * neck)
        y = y + 0.019 * arm * S(1.32, 1.47, y)
    else:
        un = S(0.919, 1.004, y) * (1 - S(1.40, 1.495, y))
        sh = S(1.20, 1.40, y) * S(0.072, 0.15, ax) * (1 - S(1.44, 1.51, y))
        un = np.maximum(un, sh)
        y = y - 0.055 * sh
        x = x - sg * un * lerp(ax * 0.105, (ax - cx) * 0.52 + 0.023 * sh, arm)
        fr = S(0, 0.095, z) * (1 - S(0.045, 0.099, ax))
        z = lerp(z, -0.012, un * lerp(0.22 - fr * 0.14, 0.57, arm))
    v[m] = np.c_[x, y, z]
    return v


def wrists(r, V, W, male):
    """The places to store the points of an outfit that is only ever seen under a jacket (body.json, "wrists").
    The game makes the arms thin inside the sleeves, down to the hand. Just above the glove that would leave a thin neck in view.
    So from the cuff on, each point is stored where the game's move brings it to its real place, and "room" says how far from the middle of the forearm it may be to stay inside of a cuff."""
    q = r.cfg['wrists']
    V, out = V.copy(), V.copy()
    for side in ('_l', '_r'):
        h, e = r.j['hand' + side], r.j['lowerarm' + side]
        d = (h - e) / np.linalg.norm(h - e)
        at = (V - h) @ d
        arm = W[:, [i for i, n in enumerate(r.names) if n.startswith(('lowerarm', 'hand')) and n.endswith(side)]].sum(1) > 0.5
        m = arm & (at > q['from'][0])
        off = V[m] - h - at[m, None] * d
        far = np.linalg.norm(off, axis=1)
        room = np.interp(at[m], *np.array(q['room']).T)
        V[m] -= off * (1 - np.minimum(1, room / np.maximum(far, 1e-6)))[:, None]
        to = V[m].copy()
        for _ in range(60):  # (the move halves distances, so this comes to rest)
            out[m] += to - tuck(out[m], male, False)
        share = S(*q['from'], at[m])[:, None]
        out[m] = to * (1 - share) + out[m] * share
    return out


def sleeved(r, V, W, names):
    """The same for an outfit that is worn with and without a jacket, where nothing may be stored wider. Its wrists are kept twice: once as they are, because the game measures the hand,
    and once stored low with the trunk, out of reach of the game's move. Without a jacket both lie in one place, and with one the thin copy is inside of the other.
    The second copy hangs on bones of its own, so the game does not count it as a hand.
    Returns its points, all weights with the new columns, those of the second copy, the names, and the real bone each new one sits on."""
    hand = [n for n in names if n.startswith('hand') or n.split('_')[0] in ('thumb', 'index', 'middle', 'ring', 'pinky')]
    at = np.full(len(V), -1.0)
    for side in ('_l', '_r'):
        h, e = r.j['hand' + side], r.j['lowerarm' + side]
        arm = W[:, [i for i, n in enumerate(names) if (n in hand or n.startswith('lowerarm')) and n.endswith(side)]].sum(1) > 0.5
        at[arm] = ((V - h) @ ((h - e) / np.linalg.norm(h - e)))[arm]
    m = (at > r.cfg['wrists']['from'][0]) & (V[:, 1] > 0.9)
    used = [n for n in hand if W[m, names.index(n)].max() > 0]
    real = [names.index(n) for n in used]
    both = np.c_[W, W[:, real]]
    both[:, real] = 0
    measured = W[:, [names.index(n) for n in hand]].sum(1) > 0.55
    new = {'wrist_' + n: n for n in used}
    return m, measured, np.c_[W, np.zeros((len(W), len(used)))], both, names + list(new), new
