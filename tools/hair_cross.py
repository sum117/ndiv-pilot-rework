"""Where a wig cuts through itself. hair_cross.py WIG [WIG ...]   HAIR=folder with the npz files. Edges that go through another triangle, and the places where most of them lie"""

import sys, os, numpy as np


def crossings(W, T):
    """Points where an edge passes through a triangle that it doesn't touch."""
    from scipy.spatial import cKDTree

    W, i = np.unique(W.round(6), axis=0, return_inverse=True)
    T = i.ravel()[T]
    T = T[(T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 2] != T[:, 0])]
    E = np.unique(np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1), axis=0)
    A, D = W[E[:, 0]], W[E[:, 1]] - W[E[:, 0]]
    M = W[T].mean(1)
    R = np.linalg.norm(W[T] - M[:, None], axis=2).max(1)
    half = np.linalg.norm(D, axis=1) / 2
    out = []
    for lo, hi in ((0, 0.01), (0.01, 0.02), (0.02, 9)):  # by size, so that small triangles get few candidates
        k = np.nonzero((R >= lo) & (R < hi))[0]
        if not len(k):
            continue
        near = cKDTree(M[k]).query_ball_point(A + D / 2, half + R[k].max(), workers=4)
        e = np.repeat(np.arange(len(E)), [len(n) for n in near])
        t = k[np.concatenate([np.array(n, int) for n in near])]
        m = (T[t][:, :, None] != E[e][:, None]).all((1, 2))
        e, t = e[m], t[m]
        P0, U, V = W[T[t, 0]], W[T[t, 1]] - W[T[t, 0]], W[T[t, 2]] - W[T[t, 0]]
        h = np.cross(D[e], V)
        a = (U * h).sum(1)
        a = np.where(np.abs(a) < 1e-14, np.inf, a)
        s = A[e] - P0
        u = (s * h).sum(1) / a
        q = np.cross(s, U)
        v = (D[e] * q).sum(1) / a
        w = (V * q).sum(1) / a
        m = (u > 0) & (v > 0) & (u + v < 1) & (w > 1e-4) & (w < 1 - 1e-4)
        out.append((A[e] + w[:, None] * D[e])[m])
    return np.concatenate(out) if out else np.zeros((0, 3))


if __name__ == '__main__':
    for wig in sys.argv[1:]:
        h = np.load(f'{os.environ.get("HAIR", "work/hair")}/{wig}.npz')
        P = crossings(h['P'], h['I'])
        cell, n = np.unique((P / 0.03).round().astype(int), axis=0, return_counts=True)
        top = n.argsort()[::-1][:6]
        print(f'{wig}: {len(P)} crossings;', ', '.join(f'{n[i]} near ({", ".join(f"{x * 0.03:.2f}" for x in cell[i])})' for i in top))
