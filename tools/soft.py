"""Lays small places of a mesh smooth and moves single corners. Only numpy, so that Blender can use it too."""

import numpy as np


def relax(W, T, spots):
    """Lays a crumpled place smooth: [[middle, radius, rounds], …] in the units of W. A point moves towards its neighbours, one on an edge only towards those on the same edge."""
    if not spots:
        return W
    E, n = np.unique(np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1), axis=0, return_counts=True)
    rim = np.zeros(len(W), bool)
    rim[E[n == 1]] = True
    E, n = np.r_[E, E[:, ::-1]], np.r_[n, n]
    E = E[(n == 1) | ~rim[E[:, 0]]]
    k = np.maximum(np.bincount(E[:, 0], minlength=len(W)), 1)[:, None]
    for mid, r, rounds in spots:
        w = np.clip(1.5 - 1.5 * np.linalg.norm(W - mid, axis=1, keepdims=True) / r, 0, 1)
        for _ in range(rounds):
            A = np.zeros_like(W)
            np.add.at(A, E[:, 0], W[E[:, 1]])
            W = W + 0.6 * w * (A / k - W) * (np.bincount(E[:, 0], minlength=len(W)) > 0)[:, None]
    return W


def points(W, moves, near=0.002):
    """Moves single corners of the raw mesh on the placed head, on both sides: [[from, to], …] in metres, x from the middle. A corner that only one side has moves there. For a flap or a fold of a few big triangles, before the mesh becomes finer."""
    W, P = W.copy(), np.c_[np.abs(W[:, 0]), W[:, 1:]]
    side = np.where(W[:, 0] < 0, -1.0, 1.0)
    for a, b in moves:
        d = np.linalg.norm(P - a, axis=1)
        if d.min() > near:
            raise SystemExit(f'points: no corner within {near * 1000:.0f} mm of {a}')
        for s in (-1, 1):
            k = (side == s) & (d < near)
            if k.any():
                W[k & (d < d[k].min() + 1e-5)] = np.array(b, float) * [s, 1, 1]
    return W


def bends(W, tips):
    """Bends the pointed end of a lock on the raw mesh, on both sides: [[root, tip, where the tip goes, half its width], …] in metres, x from the middle. The root stays, the corners between follow in a curve, each with the nearest of the points. Keep the length, or the point looks cut or pulled."""
    if not len(tips):
        return W
    side = np.where(W[:, :1] < 0, -1.0, 1.0)
    Q, M, far = W * np.c_[side, np.ones((len(W), 2))], np.zeros_like(W), np.full(len(W), np.inf)
    for root, tip, to, near in tips:
        root, to, d = np.array(root), np.array(to), np.subtract(tip, root)
        t = (Q - root) @ d / (d @ d)
        r = np.linalg.norm(Q - root - t[:, None] * d, axis=1)
        k = (t > 0) & (t < 1.3) & (r < np.minimum(far, near))
        M[k], far[k] = t[k, None] ** 1.5 * (to - root - d), r[k]
    return (Q + M) * np.c_[side, np.ones((len(W), 2))]
