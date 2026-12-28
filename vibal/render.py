"""Apply the warp, resampling each frame once."""
import shutil
import subprocess

import cv2
import imageio_ffmpeg
import numpy as np
from scipy.interpolate import RectBivariateSpline

GRID = (160, 90)


def required_zoom(warp, cx, cy, margin=1.002):
    """Smallest zoom that hides the moving frame edges."""
    w, h = warp.w, warp.h
    ex = np.r_[np.linspace(0, w - 1, 80), np.linspace(0, w - 1, 80), np.zeros(40), np.full(40, w - 1.0)]
    ey = np.r_[np.zeros(80), np.full(80, h - 1.0), np.linspace(0, h - 1, 40), np.linspace(0, h - 1, 40)]
    zoom = 1.0
    for t in range(warp.n):
        dx, dy = warp.field(cx, t, ex, ey), warp.field(cy, t, ex, ey)
        zoom = max(zoom, 1 + 2 * np.abs(dx).max() / w, 1 + 2 * np.abs(dy).max() / h)
    return float(zoom * margin)


def _maps(warp, cx, cy, t, zoom):
    """Source position of every output pixel, solved on a grid and upsampled.

    Upsample with a true spline. cv2.resize doesn't reproduce a linear ramp and ripples the picture.
    """
    w, h = warp.w, warp.h
    ax, ay = np.linspace(0, w - 1, GRID[0]), np.linspace(0, h - 1, GRID[1])
    gx, gy = np.meshgrid(ax, ay)
    tx, ty = (gx - w / 2) / zoom + w / 2, (gy - h / 2) / zoom + h / 2
    sx, sy = tx, ty
    for _ in range(4):          # fixed-point inverse of p + D(p) = target
        px, py = sx.ravel(), sy.ravel()
        sx = tx - warp.field(cx, t, px, py).reshape(gx.shape)
        sy = ty - warp.field(cy, t, px, py).reshape(gx.shape)
    rows, cols = np.arange(h, dtype=float), np.arange(w, dtype=float)
    return [np.float32(RectBivariateSpline(ay, ax, s)(rows, cols)) for s in (sx, sy)]


def render(src, out, first, last, warp, cx, cy, zoom, crf):
    out.parent.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    ffmpeg = shutil.which("ffmpeg") or imageio_ffmpeg.get_ffmpeg_exe()
    encoder = subprocess.Popen(
        [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{warp.w}x{warp.h}",
         "-r", f"{fps}", "-i", "-", "-an", "-c:v", "libx264", "-preset", "medium", "-crf", str(crf),
         "-tune", "grain", "-pix_fmt", "yuv420p", str(out)], stdin=subprocess.PIPE)
    for t in range(warp.n):
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError(f"decode failed at frame {first + t}")
        mx, my = _maps(warp, cx, cy, t, zoom)
        encoder.stdin.write(cv2.remap(frame, mx, my, cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT).tobytes())
    cap.release()
    encoder.stdin.close()
    if encoder.wait():
        raise RuntimeError("ffmpeg failed")
