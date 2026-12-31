"""A wig on the bald head beside its drawings, seen from five sides. ./py tools/hair_look.py out.png female_hair_bob …        SIZE=900 for one large picture per view, REF=0 without drawings, GRID=1 in two rows, CAP=1 only what stays under a hat"""

import sys, os, numpy as np, cv2

sys.path.insert(0, __file__.rsplit('/', 2)[0])
from tools import project
from tools.raster import Body, shoot
from tools.overlay import fg
from tools.export_glb import covered, hair_piece

out, wigs = sys.argv[1], sys.argv[2:]
S = int(os.environ.get('SIZE', 420))
REF = os.environ.get('REF', '1') == '1'
CAP = os.environ.get('CAP')
VIEW = [(0, 0, 'front'), (38, 8, None), (90, 0, 'left_side'), (180, 0, 'back'), (150, 50, None)]


def one(w):
    b = project.split(w)[0] + '_casual'
    B = Body(b)
    V, T, UV, vn = B.V, B.T, B.UV, B.vn
    tex = cv2.imread(f'work/look/atlas_{b}.png')[..., ::-1]
    h = hair_piece(w, CAP)
    top = V[:, 1].max()
    hid = covered(B, V, h['P'], h['I'], np.array([0, top - 0.105, -0.014]))
    keep = ~hid | (V[T][:, :, 1].min(1) > 1.76)
    T = T[keep]
    UV = UV[keep]
    ht = cv2.imread(f'work/look/{w}.png')[..., ::-1]
    n = max(tex.shape[0], ht.shape[0])
    A = np.zeros((n, 2 * n, 3), np.uint8)
    A[:, :n] = cv2.resize(tex, (n, n))
    A[:, n:] = cv2.resize(ht, (n, n))
    P = np.r_[V, h['P']]
    I = np.r_[T, h['I'] + len(V)]
    hu = h['UV'][h['I']] * [1, -1] + [0, 1]
    U = np.r_[UV * [0.5, 1], hu * [0.5, 1] + [0.5, 0]]
    N = np.r_[vn, h['N']]
    lo, hi = h['P'].min(0), h['P'].max(0)
    y0, y1 = min(lo[1], 1.50), hi[1]
    span = (y1 - y0) * 1.10
    c = (0, (y0 + y1) / 2, -0.01)
    row = []
    near = (P[I][:, :, 1].max(1) > y0 - 0.15) & (np.abs(P[I][:, :, 0]).max(1) < 0.4)
    I, U = I[near], U[near]
    for yaw, pitch, v in VIEW:
        im = shoot(P, I, U, N, A, yaw, pitch, c, span, (S, S), light=0.25)
        if REF and v:
            f = project.ref(w, v)
            if os.path.exists(f):
                r = cv2.imread(f)[..., ::-1]
                m = fg(r[..., ::-1])
                ys, xs = np.nonzero(m)
                k = S / span * (hi[1] - lo[1]) / (np.ptp(ys) + 1)
                M = np.array(
                    [
                        [
                            k,
                            0,
                            S / 2
                            - k * (511.5 if v != 'left_side' else (xs.min() + xs.max()) / 2)
                            + (0 if v != 'left_side' else S / span * -((lo[2] + hi[2]) / 2 + 0.01)),
                        ],
                        [0, k, S / 2 - S / span * (hi[1] - c[1]) - k * ys.min()],
                    ],
                    float,
                )
                im = np.hstack([im, cv2.warpAffine(r, M, (S, S), flags=cv2.INTER_AREA, borderValue=(222, 222, 222))])
        row.append(im)
    if os.environ.get('GRID'):
        row = [np.hstack(row[:3]), np.hstack(row[3:] + [np.full_like(row[0], 222)])]
    im = np.vstack(row) if len(row) == 2 else np.hstack(row)
    cv2.putText(im, w, (10, 24), 0, 0.7, (20, 20, 20), 2, 16)
    return im


R = [one(w) for w in wigs]
m = max(r.shape[1] for r in R)
cv2.imwrite(out, np.vstack([cv2.copyMakeBorder(r, 0, 0, 0, m - r.shape[1], cv2.BORDER_CONSTANT, value=(222,) * 3) for r in R])[..., ::-1])
