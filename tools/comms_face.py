"""The head of an outfit as the game's comms camera (SETTINGS > AESTHETICS > PILOT COMMS) needs it: a picture of its own that also holds the drawn eyes, brows and mouths and the seat behind the pilot.
comms_face.py female_type99      writes work/look/head_<pilot>.png, work/look/iris_head_<pilot>.png and work/body/<pilot>_head.npz

The texels of the head are moved by whole steps of GRID and not changed, so the head looks the same everywhere else. The game lays one iris mask per model over every surface, body and head alike. So the irises
have to land where the body's own triangles use no texel: the place that the head left is free."""

import sys, numpy as np, cv2

sys.path.insert(0, __file__.rsplit('/', 2)[0])
from tools import project
from tools.raster import Body

GRID = 16  # (a whole texel in the picture's fourth smaller copy, so those come out the same too)
CELS = (0, 0, 1024, 376)  # place of the drawings, half their size: still two texels for each pixel of the game's window
SEAT = (0, 384, 480, 360)
SHAPES = (1024, 2048), (2048, 1024)  # (width, height)


def islands(b, head):
    """A number for each triangle of the head: which piece of the texture it lies on."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    _, v = np.unique(np.round(b.UV[head].reshape(-1, 2), 6), axis=0, return_inverse=True)
    t = v.reshape(-1, 3)
    n = t.max() + 1
    _, c = connected_components(coo_matrix((np.ones(2 * len(t)), (t[:, [0, 1]].ravel(), t[:, [1, 2]].ravel())), (n, n)), directed=False)
    return np.unique(c[t[:, 0]], return_inverse=True)[1]


def covered(tris, size, grow):
    m = np.zeros((size, size), np.uint8)
    for t in np.round(tris * size).astype(np.int32):
        cv2.fillConvexPoly(m, t, 255)
    return cv2.dilate(m, np.ones((2 * grow + 1,) * 2, np.uint8)) > 0


def layout(pieces, iris, used, shape):
    """Where each piece (a mask in the body's picture) goes, as a shift in texels, or None. The pieces with an iris come first."""
    w, h = shape
    full = np.zeros((h // GRID, w // GRID), bool)
    for x, y, a, b in (CELS, SEAT):
        full[y // GRID : -(-(y + b) // GRID), x // GRID : -(-(x + a) // GRID)] = True
    marks = np.zeros_like(iris)
    S = len(used)
    out = {}
    for k in sorted(pieces, key=lambda k: (not iris[pieces[k]].any(), -pieces[k].sum())):
        m = pieces[k]
        cells = m.reshape(S // GRID, GRID, S // GRID, GRID).any((1, 3))
        cy, cx = np.nonzero(cells)
        y0, x0 = cy.min(), cx.min()
        cells = cells[y0 : cy.max() + 1, x0 : cx.max() + 1]
        a, b = cells.shape
        iy, ix = np.nonzero((iris > 0) & m)
        for y, x in np.ndindex(max(full.shape[0] - a + 1, 0), max(full.shape[1] - b + 1, 0)):
            if (full[y : y + a, x : x + b] & cells).any():
                continue
            dx, dy = (x - x0) * GRID, (y - y0) * GRID
            if len(ix):
                q = np.zeros_like(iris)
                for i in range(S // w):
                    for j in range(S // h):
                        q[(iy + dy) * (S // h) + j, (ix + dx) * (S // w) + i] = iris[iy, ix]
                if ((cv2.dilate(q, np.ones((5, 5), np.uint8)) > 0) & used).any():
                    continue
                marks = np.maximum(marks, q)
            full[y : y + a, x : x + b] |= cells
            out[k] = dx, dy
            break
        else:
            return None
    return out, marks


def main(p):
    b = Body(p)
    head = b.d['isheadF'][b.TF]
    atlas = cv2.imread(f'work/look/atlas_{p}.png')
    iris = cv2.imread(f'work/look/iris_{p}.png', 0)
    S = len(atlas)
    assert atlas.shape[:2] == iris.shape == (S, S) and S == max(SHAPES[0])
    uv = b.UV * [1, -1] + [0, 1]
    part = islands(b, head)
    pieces = {k: covered(uv[head][part == k], S, GRID) for k in range(part.max() + 1)}
    used = covered(uv[~head], S, 2)
    done = [(s, *r) for s in SHAPES if (r := layout(pieces, iris, used, s))]
    if not done:
        sys.exit(f'{p}: no place for the head beside the drawings')
    (w, h), shift, marks = done[0]
    out = np.zeros((h, w, 4), np.uint8)
    out[:] = (*atlas[pieces[max(pieces, key=lambda k: pieces[k].sum())]].mean(0).round().astype(int), 255)
    for k, (dx, dy) in shift.items():
        y, x = np.nonzero(pieces[k])
        ok = (y + dy >= 0) & (y + dy < h) & (x + dx >= 0) & (x + dx < w)
        out[y[ok] + dy, x[ok] + dx, :3] = atlas[y[ok], x[ok]]
    body = project.split(p)[0]
    for (x, y, a, c), im in (
        (CELS, cv2.imread(f'pilots/{body}/refs/comms/cels.png', cv2.IMREAD_UNCHANGED)),
        (SEAT, cv2.cvtColor(cv2.imread('pilots/comms/seat.png'), cv2.COLOR_BGR2BGRA)),
    ):
        out[y : y + c, x : x + a] = cv2.resize(im, (a, c), interpolation=cv2.INTER_AREA)
    cv2.imwrite(f'work/look/head_{p}.png', out, [cv2.IMWRITE_PNG_COMPRESSION, 7])
    cv2.imwrite(f'work/look/iris_head_{p}.png', marks)
    move = np.zeros((len(b.T), 2))
    move[head] = np.array([shift[k] for k in range(len(shift))])[part]
    np.savez(f'work/body/{p}_head.npz', move=move, size=(w, h), body=S, seat=SEAT)
    print(p, f'{w} x {h}', len(pieces), 'pieces', {k: tuple(map(int, v)) for k, v in shift.items()})


if __name__ == '__main__':
    main(sys.argv[1])
