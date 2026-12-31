"""Turns one reference drawing into a luminance map plus a material map, without its outline."""

import numpy as np, cv2, sys

sys.path.insert(0, __file__.rsplit('/', 2)[0])
from tools.overlay import fg


def lab(img):
    return cv2.cvtColor(img.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)


def nearest_fill(mask, arrs):
    """Fill pixels where mask is False with the value of the nearest pixel where it is True."""
    _, ix = cv2.distanceTransformWithLabels((~mask).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    lut = np.zeros(ix.max() + 1, np.int64)
    yx = np.nonzero(mask.ravel())[0]
    lut[ix.ravel()[yx]] = yx
    f = lut[ix]
    return [a.reshape(-1, *a.shape[2:])[f.ravel()].reshape(a.shape) for a in arrs]


def opened(m, r):
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    return cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, k) > 0


def materials(img, P, s_px, y0, H):
    """Brightness, and which of the outfit's tone ramps each pixel belongs to: the 'materials' of paint.json in order, each a range of colour and height. -1 is unknown, -2 is an accent or anything else to leave out."""
    L, a, b = [c for c in np.moveaxis(lab(img), 2, 0)]
    ch = np.hypot(a, b)
    hue = np.degrees(np.arctan2(b, a))
    inside = cv2.erode(fg(img), np.ones((3, 3)), iterations=4) > 0
    m = np.full(L.shape, -1, int)
    yy = (y0 - np.arange(img.shape[0]))[:, None] / s_px * H * np.ones_like(L)
    names = list(P['ramps'])
    for q in P['materials']:
        k = np.ones(L.shape, bool)
        for v, key in ((ch, 'chroma'), (hue, 'hue'), (L, 'light')):
            if key in q:
                k &= (v > q[key][0]) & (v < q[key][1])
        if 'height' in q:
            k &= np.any([(yy > lo) & (yy < hi) for lo, hi in q['height']], 0)
        if q.get('open'):
            k = opened(k, q['open'])
        if q.get('rest'):
            k &= m == -1
        else:
            k &= m != -2
        m[k] = names.index(q['ramp']) if q['ramp'] else -2
    return L, m, inside


if __name__ == '__main__':
    # viewmap.py female_casual out.png : the drawings beside the materials found in them
    from tools import project

    id = sys.argv[1]
    P = project.paint(id)
    out = []
    pal = np.array([(140, 180, 240), (60, 60, 60), (150, 90, 50), (80, 160, 80), (240, 240, 240), (60, 90, 140), (40, 40, 200)], np.uint8)
    for v in ('front', 'back', 'left_side', 'right_side'):
        img = cv2.imread(project.ref(id, v))
        L, m, ins = materials(img, P, 923, 973.5, project.body(id)['height'])
        L2, m2 = nearest_fill(ins & (m >= 0), [L, m])
        o = pal[m2]
        o[ins == 0] = 220
        o[ins & (m == -2)] = (255, 0, 255)
        o[ins & (m == -1)] //= 2
        out += [img, o]
        for q, n in enumerate(P['ramps']):
            s = (m == q) & ins
            if s.sum() > 300:
                h, _ = np.histogram(L[s], np.arange(0, 102, 3))
                print(id, v, n, int(s.sum()), 'brightness from 0 in steps of 3, %:', ' '.join(f'{int(t)}' for t in 100 * h / h.sum()))
    cv2.imwrite(sys.argv[2], np.vstack([np.hstack(out[:4]), np.hstack(out[4:])]))
