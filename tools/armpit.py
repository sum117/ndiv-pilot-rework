"""The skin of the armpit. The body was made in a T-pose: with the arm down the triangles of the armpit bunch up, and they unfold unevenly
when the arm rises. Here the arm is lifted, the folds are ironed out, and every point goes back the way it came."""

import numpy as np, scipy.sparse as sp
from scipy.spatial.transform import Rotation as Ro


def lifted(rig, W, degrees, sides=('_l', '_r')):
    """The blend matrix of every point with the upper arms turned outwards and up."""
    B = np.tile(np.eye(4), (len(rig.names), 1, 1))
    for side in sides:
        up = 'upperarm' + side
        o = rig.j[up]
        R = Ro.from_rotvec([0, 0, (1 if side == '_l' else -1) * np.radians(degrees)]).as_matrix()
        for i, b in enumerate(rig.names):
            while b is not None and b != up:
                b = rig.parent.get(b)
            if b == up:
                B[i, :3, :3] = R
                B[i, :3, 3] = o - R @ o
    return np.einsum('ij,jkl->ikl', W, B)


def shade(rig, V, W, T, N, corner_normals, q):
    """In the armpit the light follows the skin as it lies with the arm lifted: at rest the triangles there are folded, and hard edges and turned faces would stay in the picture once they open. q: lift, near and far (metres around the armpit), below."""
    G = lifted(rig, W, q['lift'])
    P = np.einsum('ikl,il->ik', G[:, :3], np.c_[V, np.ones(len(V))])
    k = np.zeros(len(V))
    for side in ('_l', '_r'):
        d = np.linalg.norm((V - rig.j['upperarm' + side] + [0, q['below'], 0]) * [1, 0.8, 1], axis=1)
        m = np.clip((q['far'] - d) / (q['far'] - q['near']), 0, 1)
        k = np.maximum(k, m * m * (3 - 2 * m))
    f = np.nonzero(k[T].max(1) > 0)[0]
    ring = np.isin(T, T[f]).any(1)
    n = corner_normals(P, T[ring], np.full(ring.sum(), 180.0))
    at = np.full(len(T), -1)
    at[ring] = np.arange(ring.sum())
    n = np.einsum('fckl,fcl->fck', np.linalg.inv(G[:, :3, :3])[T[f]], n[at[f]])
    n /= np.linalg.norm(n, axis=2, keepdims=True) + 1e-9
    N = N.copy()
    w = k[T[f]][:, :, None]
    n = N[f] * (1 - w) + n * w
    N[f] = n / (np.linalg.norm(n, axis=2, keepdims=True) + 1e-9)
    return N


def smooth(rig, V, W, T, lab, c):
    """c: lift (degrees), near/far (metres around the armpit), below (armpit under the shoulder joint), steps, weight_steps, most (metres a point may move), shirt (share of it for the trunk)."""
    names = rig.names
    ix = {b: i for i, b in enumerate(names)}
    n = len(V)
    V = V.copy()
    W = W.copy()
    Vh = lambda P: np.c_[P, np.ones(n)]
    e = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    A = sp.coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (n, n)).tocsr()
    A.data[:] = 1
    L = sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
    arm = np.zeros(n)
    all_ = np.zeros(n)
    isarm = np.char.startswith(lab.astype(str), 'arm')
    for k in range(3):
        np.add.at(arm, T[:, k], isarm)
        np.add.at(all_, T[:, k], 1)
    free = c['shirt'] + (1 - c['shirt']) * (arm / np.maximum(all_, 1))
    for side in ('_l', '_r'):
        up = 'upperarm' + side
        o = rig.j[up]
        d = np.linalg.norm((V - o + [0, c['below'], 0]) * [1, 0.8, 1], axis=1)
        m = np.clip((c['far'] - d) / (c['far'] - c['near']), 0, 1)
        m = m * m * (3 - 2 * m)
        m[(W[:, ix[up]] <= 0) & (d > c['near'])] = 0
        for _ in range(c['weight_steps']):
            W += (L @ W - W) * m[:, None]
        W = np.where(W < 0.004, 0, W)
        np.put_along_axis(W, np.argsort(-W, 1)[:, 4:], 0, 1)
        W /= W.sum(1, keepdims=True)
        G = lifted(rig, W, c['lift'], (side,))
        P = np.einsum('ikl,il->ik', G[:, :3], Vh(V))
        f = (m * free)[:, None]
        for _ in range(c['steps']):
            P += (L @ P - P) * 0.6 * f
            P -= (L @ P - P) * 0.56 * f
        for _ in range(6):
            P += (L @ P - P) * 0.5 * f
        D = np.einsum('ikl,il->ik', np.linalg.inv(G)[:, :3], Vh(P)) - V
        q = np.linalg.norm(D, axis=1, keepdims=True)
        V += np.where(f > 0, D * c['most'] * np.tanh(q / c['most']) / np.maximum(q, 1e-9), 0)
    return V, W
