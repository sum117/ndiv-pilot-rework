"""The right arm from a few key poses, for the clips where the game's own do not fit: holding a drink, the sip, the salute (`keys` in config/clips.json; `prop`: what is in the hand).
A key says where the hand is and how it lies, and where the elbow points. The arm bones follow: shoulder to wrist by two lengths, the elbow bending the way an elbow bends.
Directions are the pilot's: x her left, y up, z ahead. Places are metres on a pilot 1.84 m tall, from the bone named in `from` (the chest or the head).
  can: the middle of what the hand holds, top: where its top points (a cigarette: the lit end), fingers: where the fingers point
  lips: the rim or the filter at the mouth, as the game's code holds it there (set4_reach.gd, set4_hold.gd); the number turns the hand round that line
  tip: the end of the middle finger, fingers and palm: where they point
  pole: where the elbow points. raise: the shoulder lifted, degrees"""

import json, numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation as R, Slerp
from tools.project import ROOT

LIPS = {'female': (0, 0.021, 0.115), 'male': (0, 0.038, 0.128)}
ROLL = 50.0
# what goes to the mouth: the end that meets the lips, which way it points there, what the hand turns by, and how far from the middle of the lips
AT_LIPS = {
    'croaka_can': ((0, 0.05, 0.025), (0.1, -0.3, -1.0), 'top', (0, 0, 0)),
    'cigarette': ((0, -0.028, 0), (1, -0.17, -0.25), 'fingers', (-0.012, -0.004, 0)),
}
unit = lambda v: v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)
_H = {}


def hand(f, name, prop):
    """In the hand bone's frame: the straight fingers' way, across to the thumb, out of the palm; the drink's middle and its axes as tools/holds.py places it; the end of the middle finger as the clips show it."""
    if (name, prop) not in _H:
        from tools.rig import PilotRig
        from tools.holds import place as hold
        from tools.grasp import frame as axes, prop_scale

        p = PilotRig(name)
        _, F, L, P = axes(p, '_r')
        B, o, _ = hold(p, p.cfg['holds'][prop])
        r = f.r
        tip = r.rest_w['hand_r'].T @ (r.rest_o['middle_04_leaf_r'] - r.rest_o['hand_r'])
        _H[name, prop] = F, L, P, o, B, prop_scale(p), tip
    return _H[name, prop]


def frame(a, b):
    a = unit(np.asarray(a, float))
    b = np.asarray(b, float)
    b = unit(b - a * (a @ b))
    return np.stack([a, b, np.cross(a, b)], 1)


def place(f, G, name, key, prop='croaka_can'):
    """The wrist and the hand's turn for one key."""
    F, L, P, mid, B, k, tip = hand(f, name, prop)
    body = name.split('_')[0]
    c = f.col
    ref = key.get('from', 'Head' if 'lips' in key or 'tip' in key else 'spine_03')
    turn = G[c[ref], :, :3] @ f.r.rest_w[ref].T
    at = lambda v: G[c[ref], :, 3] + turn @ np.asarray(v, float)
    if 'lips' in key:
        end, way, by, off = AT_LIPS[prop]
        way = unit(turn @ np.array(way))
        rim = mid + B @ np.array(end) * k
        want = frame(way, R.from_rotvec(way * np.radians(key['lips'])).apply(turn @ np.array([0, 1.0, 0])))
        H = want @ frame(rim - mid, B[:, 1] if by == 'top' else F).T
        return at(np.add(LIPS[body], off)) - H @ rim, H
    if 'can' in key:
        H = frame(turn @ np.asarray(key['top'], float), turn @ np.asarray(key['fingers'], float)) @ frame(B[:, 1], F).T
        return at(key['can']) - H @ mid, H
    H = frame(turn @ np.asarray(key['fingers'], float), turn @ np.asarray(key['palm'], float)) @ frame(F, P).T
    return at(key['tip']) - H @ tip, H


def swing(a, b):
    a, b = unit(a), unit(b)
    x = np.cross(a, b)
    n = np.linalg.norm(x)
    return R.from_rotvec(x / (n + 1e-12) * np.arctan2(n, a @ b))


def pose(f, G, wrist, H, pole, lift):
    """Local turns of collarbone, upper arm, forearm and hand."""
    r = f.r
    c = f.col
    q = {}
    chest = R.from_matrix(G[c['spine_03'], :, :3])
    L = lambda b: R.from_quat(r.Q[r.idx[b]])
    T = lambda b: r.T[r.idx[b]]
    cl = R.from_rotvec((chest.as_matrix() @ r.rest_w['spine_03'].T @ np.array([0, 0, -1.0])) * np.radians(lift)) * chest * L('clavicle_r')
    o = G[c['spine_03'], :, 3] + chest.apply(T('clavicle_r'))
    S = o + cl.apply(T('upperarm_r'))
    a, b = np.linalg.norm(T('lowerarm_r')), np.linalg.norm(T('hand_r'))
    d = wrist - S
    n = np.linalg.norm(d)
    far = n / (a + b)
    n = min(n, (a + b) * 0.995)
    d = unit(d)
    p = chest.as_matrix() @ r.rest_w['spine_03'].T @ np.asarray(pole, float)
    p = unit(p - d * (p @ d))
    ca = (a * a + n * n - b * b) / (2 * a * n)
    E = S + d * a * ca + p * a * np.sqrt(max(0, 1 - ca * ca))
    W = S + d * n
    up = cl * L('upperarm_r')
    up = swing(up.apply(T('lowerarm_r')), E - S) * up
    u = unit(E - S)
    w = unit(W - E)
    pit = up.apply(r.rest_w['upperarm_r'].T @ np.array([0, 0, 1.0]))
    pit = unit(pit - u * (pit @ u))
    to = w - u * (w @ u)
    s = np.linalg.norm(to)
    to = unit(to)
    x = np.degrees(np.arctan2(np.cross(pit, to) @ u, pit @ to)) * min(1, s / 0.4)
    x = ROLL * np.tanh(x / ROLL)
    up = R.from_rotvec(u * np.radians(x)) * up
    lo = up * L('lowerarm_r')
    lo = swing(lo.apply(T('hand_r')), w) * lo
    ha = R.from_matrix(H)
    q['clavicle_r'], q['upperarm_r'], q['lowerarm_r'], q['hand_r'] = chest.inv() * cl, cl.inv() * up, up.inv() * lo, lo.inv() * ha
    straight = lo * L('hand_r')
    off = straight.inv() * ha
    tw = np.degrees(2 * np.arctan2(off.as_quat()[1], off.as_quat()[3]))
    tw = (tw + 180) % 360 - 180
    bend = np.degrees(np.arccos(np.clip(straight.apply([0, 1, 0]) @ ha.apply([0, 1, 0]), -1, 1)))
    return q, dict(
        reach=round(far, 2), roll=round(x), wrist_twist=round(tw), wrist_bend=round(bend), elbow=[round(float(v), 2) for v in E - S]
    )


def arm(f, G, name, keys, t, prop='croaka_can'):
    """{bone: turns} at the times t, over a pilot who stands or sits as G (one frame); and what each key asks of the joints."""
    K = [place(f, G, name, k, prop) for k in keys]
    kt = np.array([k['t'] for k in keys], float)
    P = np.array([k[0] for k in K])
    H = R.from_matrix([k[1] for k in K])
    pole = np.array([unit(np.asarray(k['pole'], float)) for k in keys])
    lift = np.array([k.get('raise', 0) for k in keys], float)
    say = [(k['t'], pose(f, G, p, h, e, l)[1]) for k, (p, h), e, l in zip(keys, K, pole, lift)]
    if len(keys) > 1:
        x = np.clip(t, kt[0], kt[-1])
        g = lambda v: PchipInterpolator(kt, v, axis=0)(x)
        s = PchipInterpolator(kt, np.arange(len(kt)))(x)
        P, pole, lift, H = g(P), g(pole), g(lift), Slerp(np.arange(len(kt)), H)(np.clip(s, 0, len(kt) - 1)).as_matrix()
    else:
        P, pole, lift, H = (np.repeat(v, len(t), 0) for v in (P, pole, lift, H.as_matrix()))
    q = [pose(f, G, *z)[0] for z in zip(P, H, pole, lift)]
    return {b: R.from_quat(np.array([z[b].as_quat() for z in q])) for b in q[0]}, say
