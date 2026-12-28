"""Find a smooth warp per frame that makes tracked points follow smooth paths.

Each frame moves a pixel (x, y) by

    D(x, y) = sum_k B_k(y) * (a_k + b_k * s + c_k * s^2),    s = x scaled to [-1, 1]

where B_k are cubic B-splines over the rows. A rolling shutter exposes rows one after another,
so vibration displaces every row differently. For a track p, the solver minimizes

    p'(t-h) - 2 p'(t) + p'(t+h),    p' = p + D(p),    h = 1, 2, 4 frames

over the whole clip at once, as robust linear least squares.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl
from scipy.signal import savgol_filter

KNOTS = 20
TERMS = 3               # constant, linear and quadratic across the width
SPANS = (1, 2, 4)       # frames
SIZE_PENALTY = 1e-3
COLUMN_PENALTY = 1.0
ROW_PENALTY = 10.0      # keeps neighbouring rows similar, which prevents local stretching
HUBER = 1.0             # px
ITERATIONS = 5
PARALLAX = 1.0          # px/frame faster than typical at which a point counts half
SLOW_WINDOW = 41        # frames


def bspline_basis(y, height):
    u = np.clip(y / height, 0, 1 - 1e-9) * (KNOTS - 3)
    i = np.floor(u).astype(int)
    f = u - i
    w = np.stack([(1 - f) ** 3, 3 * f ** 3 - 6 * f ** 2 + 4, -3 * f ** 3 + 3 * f ** 2 + 3 * f + 1, f ** 3], 1) / 6
    return np.stack([i, i + 1, i + 2, i + 3], 1), w


class Warp:
    def __init__(self, frames, width, height):
        self.n, self.w, self.h = frames, width, height
        self.size = frames * KNOTS * TERMS      # unknowns per axis

    def design(self, t, x, y):
        """Coefficient indices and weights that give D at each point."""
        i, w = bspline_basis(y, self.h)
        s = 2 * x / self.w - 1
        cols = [(t[:, None] * KNOTS + i) * TERMS + m for m in range(TERMS)]
        vals = [w * (s ** m)[:, None] for m in range(TERMS)]
        return np.concatenate(cols, 1), np.concatenate(vals, 1)

    def field(self, c, t, x, y):
        cols, vals = self.design(np.full(len(x), t, np.int64), x, y)
        return (c[cols] * vals).sum(1)


def _regularizer(frames):
    diag = np.tile(np.r_[SIZE_PENALTY, np.full(TERMS - 1, COLUMN_PENALTY)], frames * KNOTS)
    d = sp.diags([-np.ones(KNOTS - 1), np.ones(KNOTS - 1)], [0, 1], shape=(KNOTS - 1, KNOTS))
    return sp.diags(diag) + ROW_PENALTY * sp.kron(sp.identity(frames), sp.kron(d.T @ d, sp.identity(TERMS)))


def _parallax_weight(frames, velocity):
    """Trust fast points less: near ground really moves, so it says little about vibration."""
    typical = np.zeros((frames.max() + 1, 2))
    for i in np.unique(frames):
        typical[i] = np.median(velocity[frames == i], axis=0)
    excess = np.linalg.norm(velocity - typical[frames], axis=1)
    return 1 / (1 + (excess / PARALLAX) ** 2)


def solve(t, ids, xy, warp):
    """Return the warp coefficients for x and y."""
    order = np.lexsort((t, ids))
    t, ids, xy = t[order], ids[order], xy[order]
    rows, cols, vals, rhs, weight, offset = [], [], [], [], [], 0
    for h in SPANS:
        a = np.arange(len(ids) - 2 * h)
        a = a[ids[a] == ids[a + 2 * h]]         # tracks have no gaps, so this is one track at t-h, t, t+h
        b, c = a + h, a + 2 * h
        for i, k in ((a, 1), (b, -2), (c, 1)):
            col, val = warp.design(t[i], xy[i, 0], xy[i, 1])
            rows.append(np.repeat((np.arange(len(a)) + offset).astype(np.int32), col.shape[1]))
            cols.append(col.ravel().astype(np.int32))
            vals.append(k * val.ravel())
        rhs.append(-(xy[a] - 2 * xy[b] + xy[c]))
        weight.append(_parallax_weight(t[a], (xy[c] - xy[a]) / (2 * h)) / h)
        offset += len(a)
    A = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(offset, warp.size))
    del rows, cols, vals
    rhs, weight = np.concatenate(rhs), np.concatenate(weight)
    R, robust = _regularizer(warp.n), np.ones(offset)
    for _ in range(ITERATIONS):
        w = weight * robust
        factor = spl.splu((A.T @ sp.diags(w) @ A + R).tocsc(), permc_spec="COLAMD")
        cx, cy = (factor.solve(A.T @ (w * rhs[:, k])) for k in range(2))
        error = np.hypot(A @ cx - rhs[:, 0], A @ cy - rhs[:, 1])
        robust = np.minimum(1, HUBER / np.maximum(error, 1e-6))
    return cx, cy


def remove_slow(c, warp):
    """Keep only fast corrections, so the real flight stays and little is cropped."""
    a = c.reshape(warp.n, KNOTS, TERMS)
    window = min(SLOW_WINDOW, warp.n - (1 - warp.n % 2))
    return (a - savgol_filter(a, window, 2, axis=0, mode="interp")).ravel()
