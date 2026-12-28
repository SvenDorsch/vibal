"""Follow points through the clip with forward-backward checked optical flow (KLT)."""
import multiprocessing as mp

import cv2
import numpy as np

SEED_EVERY = 4          # frames between searches for new points
OVERLAP = 16            # frames shared by neighbouring chunks, so the solve stays connected
BAND = 100              # rows
SPARSE = 0.10           # bands below this share of the median point count get a second pass

CRITERIA = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 30, 0.01)
NORMAL = dict(window=21, max_error=0.3, cell=64, min_response=3e-3)
LOW_CONTRAST = dict(window=41, max_error=0.5, cell=96, min_response=3e-4)       # cloud, haze, snow


def _seed(gray, existing, cell, min_response, rows):
    """Strongest corner in each grid cell that has no live point."""
    h, w = gray.shape
    occupied = np.zeros((h // cell + 1, w // cell + 1), bool)
    if len(existing):
        c = (existing / cell).astype(int)
        occupied[np.clip(c[:, 1], 0, h // cell), np.clip(c[:, 0], 0, w // cell)] = True
    response = cv2.cornerMinEigenVal(gray, 5)
    out = []
    for r, q in np.argwhere(~occupied):
        y, x = r * cell, q * cell
        patch = response[y:y + cell, x:x + cell]
        if patch.size == 0 or (rows is not None and not rows[y:y + cell].any()):
            continue
        j = np.unravel_index(np.argmax(patch), patch.shape)
        if patch[j] > min_response:
            out.append((x + j[1], y + j[0]))
    return np.float32(out).reshape(-1, 2)


def _track_chunk(args):
    path, first, last, next_id, rows = args
    cv2.setNumThreads(1)
    cfg = NORMAL if rows is None else LOW_CONTRAST
    clahe = cv2.createCLAHE(4.0, (8, 8))
    lk = dict(winSize=(cfg["window"],) * 2, maxLevel=4, criteria=CRITERIA)
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    pts, ids, prev, rec = np.empty((0, 2), np.float32), np.empty(0, np.int64), None, []
    for t in range(first, last):
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError(f"decode failed at frame {t}")
        cur = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if rows is not None:
            cur = clahe.apply(cur)
        if len(pts):
            q, s1, _ = cv2.calcOpticalFlowPyrLK(prev, cur, pts.reshape(-1, 1, 2), None, **lk)
            b, s2, _ = cv2.calcOpticalFlowPyrLK(cur, prev, q, None, **lk)
            q, b = q.reshape(-1, 2), b.reshape(-1, 2)
            h, w = cur.shape
            good = (s1.ravel() == 1) & (s2.ravel() == 1) & (np.linalg.norm(b - pts, axis=1) < cfg["max_error"])
            good &= (q[:, 0] > 2) & (q[:, 0] < w - 3) & (q[:, 1] > 2) & (q[:, 1] < h - 3)
            pts, ids = q[good], ids[good]
        if (t - first) % SEED_EVERY == 0:
            new = _seed(cur, pts, cfg["cell"], cfg["min_response"], rows)
            pts = np.vstack([pts, new])
            ids = np.r_[ids, np.arange(len(new)) + next_id]
            next_id += len(new)
        rec.append((np.full(len(pts), t, np.int32), ids.copy(), pts.copy()))
        prev = cur
    cap.release()
    return rec


def _track_pass(path, first, last, workers, rows, id_base):
    size = max(30, (last - first) // workers + 1)
    jobs = [(str(path), a, min(a + size + OVERLAP, last), id_base + i * 10_000_000, rows)
            for i, a in enumerate(range(first, last - 1, size))]
    with mp.Pool(min(workers, len(jobs))) as pool:
        records = [r for part in pool.map(_track_chunk, jobs) for r in part]
    return [np.concatenate([r[k] for r in records]) for k in range(3)]


def track(path, first, last, height, workers):
    """Return arrays of frame, track id and (x, y), one entry per tracked point per frame."""
    t, ids, xy = _track_pass(path, first, last, workers, None, 0)
    counts = np.histogram(xy[:, 1], bins=np.arange(0, height + BAND, BAND))[0]
    if not counts.any():
        raise RuntimeError("no trackable points found")
    rows = np.repeat(counts < SPARSE * np.median(counts[counts > 0]), BAND)
    if rows.any():
        t2, ids2, xy2 = _track_pass(path, first, last, workers, rows, 1_000_000_000_000)
        t, ids, xy = np.r_[t, t2], np.r_[ids, ids2], np.vstack([xy, xy2])
    return t, ids, xy
