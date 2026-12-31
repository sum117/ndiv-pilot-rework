"""The upper body of a jacket's drawings with a grid in metres. [SEX=male] jacket_grid.py out.png style ..."""

import sys, numpy as np, cv2

sys.path.insert(0, '.')
from tools.jacket_drawing import *
import os

SEX = 'pilots/' + os.environ.get('SEX', 'female')
k = 5
o = []
for st in sys.argv[2:]:
    r = []
    for v, x0, x1 in (('front', -0.02, 0.30), ('back', -0.30, 0.02), ('left_side', -0.17, 0.15)):
        im = cv2.imread(f'{SEX}/refs/jacket_{st}/{v}.png')
        a, b = int(U(x0)), int(U(x1))
        c, d = int(W(1.60)), int(W(1.02))
        g = cv2.resize(im[c:d, a:b], None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
        for x in np.arange(-0.3, 0.31, 0.02):
            if x0 < x < x1:
                p = int((U(x) - a) * k)
                cv2.line(g, (p, 0), (p, g.shape[0]), (0, 0, 255) if abs(x) < 1e-6 else (200, 160, 60), 1)
                cv2.putText(g, f'{abs(x) if v != "left_side" else -x:.2f}', (p + 2, 12), 0, 0.45, (0, 0, 200), 1)
        for y in np.arange(1.02, 1.6, 0.02):
            p = int((W(y) - c) * k)
            cv2.line(g, (0, p), (g.shape[1], p), (200, 160, 60), 1)
            cv2.putText(g, f'{y:.2f}', (2, p - 2), 0, 0.45, (0, 0, 200), 1)
        r.append(g)
    o.append(np.concatenate(r, 1))
cv2.imwrite(sys.argv[1], np.concatenate(o))
