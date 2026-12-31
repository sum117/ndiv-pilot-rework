"""Takes small modelled lumps out of a surface that is to carry a drawing: badges, ribbon bars, the notch of a lapel. Their walls break a drawn line.
The points inside a patch are laid into the smoothest surface between its borders, spread as they are on the texture, so that no part of the picture gets stretched."""

import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sl


def flat(V, T, UV, patches):
    """patches: {"at": [x, y], "size": [half width, half height], "both": true for the other side too}, on the front of the body, in metres. UV: one per triangle corner."""
    V = V.copy()
    n = len(V)
    C = np.zeros((len(T), 3))
    uv = UV.reshape(-1, 3, 2)
    for k in range(3):
        a, b = uv[:, (k + 1) % 3] - uv[:, k], uv[:, (k + 2) % 3] - uv[:, k]
        C[:, k] = np.clip((a * b).sum(1) / (np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) + 1e-12), 0.05, 8)
    i, j, w = [
        np.concatenate([f(k) for k in range(3)]) for f in (lambda k: T[:, (k + 1) % 3], lambda k: T[:, (k + 2) % 3], lambda k: C[:, k])
    ]
    A = sp.coo_matrix((np.r_[w, w], (np.r_[i, j], np.r_[j, i])), (n, n)).tocsr()
    L = sp.diags(np.asarray(A.sum(1)).ravel()) - A
    e1, e2 = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
    ar = np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])
    m = np.zeros(n)
    np.add.at(m, T.ravel(), np.repeat(ar, 3))
    Q = (L @ sp.diags(1 / np.maximum(m, np.median(m) * 1e-2)) @ L).tocsr()
    for p in patches:
        for sg in (1, -1) if p.get('both') else (1,):
            c = np.array(p['at']) * [sg, 1]
            d = (((V[:, :2] - c) / p['size']) ** 2).sum(1)
            k = np.nonzero((d < 1) & (V[:, 2] > 0))[0]
            o = np.setdiff1d(np.arange(n), k)
            V[k] = np.stack([sl.spsolve(Q[k][:, k].tocsc(), -Q[k][:, o] @ V[o, a]) for a in range(3)], 1)
    return V
