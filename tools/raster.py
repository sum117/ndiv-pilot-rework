import ctypes as ct, os, subprocess, numpy as np, cv2

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_LIB = None


def native_lib():
    """Compiles and caches tools/native/draw.c into work/cache/draw.so, or returns None if gcc is absent."""
    global _LIB
    if _LIB is not None:
        return _LIB or None
    so, src = f'{_ROOT}/work/cache/draw.so', f'{_ROOT}/tools/native/draw.c'
    try:
        if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(src):
            os.makedirs(f'{_ROOT}/work/cache', exist_ok=True)
            t = f'{so}.{os.getpid()}'
            subprocess.run(['gcc', '-O3', '-march=native', '-shared', '-fPIC', src, '-o', t, '-lm'], check=True)
            os.replace(t, so)
        lib = ct.CDLL(so)
        if not hasattr(lib, 'draw_f64'):
            t = f'{so}.{os.getpid()}'
            subprocess.run(['gcc', '-O3', '-march=native', '-shared', '-fPIC', src, '-o', t, '-lm'], check=True)
            os.replace(t, so)
            lib = ct.CDLL(so)
        _LIB = lib
        return lib
    except (OSError, subprocess.CalledProcessError):
        _LIB = False
        return None


def raster(P2, shape, depth=None):
    h, w = shape
    I = np.full(shape, -1, np.int32)
    B = np.zeros((h, w, 3), np.float32)
    Z = np.full(shape, -1e9, np.float32)
    lib = native_lib()
    if lib is not None:
        P = np.ascontiguousarray(P2, np.float64)
        D = np.ascontiguousarray(depth, np.float64) if depth is not None else None
        p = lambda a: a.ctypes.data_as(ct.c_void_p)
        lib.draw_f64(w, h, ct.c_long(len(P)), p(P), p(D) if D is not None else ct.c_void_p(0), p(I), p(B), p(Z))
        return I, B, Z
    for t in range(len(P2)):
        p = P2[t]
        x0, y0 = np.floor(p.min(0) - 0.5).astype(int)
        x1, y1 = np.ceil(p.max(0) + 0.5).astype(int)
        x0, y0 = max(x0, 0), max(y0, 0)
        x1, y1 = min(x1, w - 1), min(y1, h - 1)
        if x1 < x0 or y1 < y0:
            continue
        (ax, ay), (bx, by), (cx, cy) = p
        D = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)
        if abs(D) < 1e-9:
            continue
        X, Y = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        v = ((X - ax) * (cy - ay) - (cx - ax) * (Y - ay)) / D
        w2 = ((bx - ax) * (Y - ay) - (X - ax) * (by - ay)) / D
        u = 1 - v - w2
        m = (u >= -1e-4) & (v >= -1e-4) & (w2 >= -1e-4)
        if depth is not None:
            z = u * depth[t, 0] + v * depth[t, 1] + w2 * depth[t, 2]
            m &= z > Z[y0 : y1 + 1, x0 : x1 + 1]
            Z[y0 : y1 + 1, x0 : x1 + 1][m] = z[m]
        I[y0 : y1 + 1, x0 : x1 + 1][m] = t
        B[y0 : y1 + 1, x0 : x1 + 1][m] = np.stack([u, v, w2], -1)[m]
    return I, B, Z


class Body:
    def __init__(s, name):
        d = s.d = np.load(f'work/body/{name}.npz')
        s.V = d['V']
        Fi, Fn, uv = d['Fi'], d['Fn'], d['uv']
        st = np.r_[0, np.cumsum(Fn)[:-1]]
        if len(Fn) and (Fn == 3).all():
            s.T = Fi.reshape(-1, 3)
            s.TL = np.arange(len(Fi)).reshape(-1, 3)
            s.TF = np.arange(len(Fn))
        elif len(Fn) and (Fn <= 4).all() and (Fn >= 3).all():
            # Vectorized fan triangulation for mixed tri/quad meshes in original face order
            nt = Fn - 2
            tf = np.repeat(np.arange(len(Fn)), nt)
            off = np.arange(len(tf)) - np.repeat(np.r_[0, np.cumsum(nt)[:-1]], nt)
            a = st[tf]
            s.TL = np.stack([a, a + 1 + off, a + 2 + off], 1)
            s.T = Fi[s.TL]
            s.TF = tf
        else:
            T = []
            TL = []
            TF = []
            for f, (a, k) in enumerate(zip(st, Fn)):
                for q in range(1, k - 1):
                    T.append((Fi[a], Fi[a + q], Fi[a + q + 1]))
                    TL.append((a, a + q, a + q + 1))
                    TF.append(f)
            s.T, s.TL, s.TF = np.array(T), np.array(TL), np.array(TF)
        s.UV = uv[s.TL]
        s.fn = np.cross(s.V[s.T[:, 1]] - s.V[s.T[:, 0]], s.V[s.T[:, 2]] - s.V[s.T[:, 0]])
        vn = np.zeros_like(s.V)
        np.add.at(vn, s.T.ravel(), np.repeat(s.fn, 3, 0))
        s.vn = vn / (np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12)


def shoot(V, T, UV, vn, tex, yaw=0, pitch=0, c=(0, 0.92, 0), span=1.95, size=(700, 900), light=0.35, ss=2, bg=222):
    """Textured picture with soft light. yaw 0 looks at the front, 90 at her left side. tex is RGB."""
    w, h = size[0] * ss, size[1] * ss
    y, p = np.radians(yaw), np.radians(pitch)
    r = np.array([np.cos(y), 0, -np.sin(y)])
    f = np.array([np.sin(y) * np.cos(p), np.sin(p), np.cos(y) * np.cos(p)])
    u = np.cross(f, r)
    X = V - np.array(c)
    S = h / span
    P = np.stack([w / 2 + S * (X @ r), h / 2 - S * (X @ u)], -1)
    I, B, _ = raster(P[T], (h, w), (X @ f)[T])
    on = I >= 0
    ti = I[on]
    b = B[on][:, :, None]
    q = (UV[ti] * b).sum(1)
    n = (vn[T[ti]] * b).sum(1)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
    mx = np.zeros((h, w), np.float32)
    my = mx.copy()
    mx[on] = q[:, 0] * tex.shape[1] - 0.5
    my[on] = (1 - q[:, 1]) * tex.shape[0] - 0.5
    M = cv2.remap(tex.astype(np.float32), mx, my, cv2.INTER_LINEAR)[on]
    L = 0.35 * r + 0.75 * np.array([0, 1, 0]) + 0.6 * f
    L /= np.linalg.norm(L)
    s = 1 - light + light * np.clip(n @ L * 0.6 + 0.4, 0, 1.0) * 1.25
    img = np.full((h, w, 3), float(bg))
    img[on] = np.clip(M * s[:, None], 0, 255)
    return cv2.resize(img.astype(np.float32), size, interpolation=cv2.INTER_AREA).astype(np.uint8)
