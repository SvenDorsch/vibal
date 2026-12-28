"""Stabilize one clip: python -m vibal INPUT OUTPUT"""
import argparse
import os
from pathlib import Path

import cv2

from .render import render, required_zoom
from .solve import Warp, remove_slow, solve
from .track import track


def main():
    ap = argparse.ArgumentParser(prog="vibal", description="Remove jitter and rolling-shutter wobble from a clip.")
    ap.add_argument("input", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--start", type=int, default=0, help="first frame")
    ap.add_argument("--end", type=int, help="frame to stop before (default: end of clip)")
    ap.add_argument("--crf", type=int, default=15, help="x264 quality, lower is better (default: 15)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2), help="tracking processes")
    a = ap.parse_args()
    if a.input.resolve() == a.output.resolve():
        ap.error("output must not overwrite the input")

    cap = cv2.VideoCapture(str(a.input))
    if not cap.isOpened():
        ap.error(f"can't open {a.input}")
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    first, last = a.start, min(a.end or count, count)
    if first < 0 or last - first < 10:
        ap.error("need at least 10 frames")

    print("Tracking points...", flush=True)
    t, ids, xy = track(a.input, first, last, height, a.workers)
    print(f"Solving for smooth motion from {len(t):,} samples...", flush=True)
    warp = Warp(last - first, width, height)
    cx, cy = (remove_slow(c, warp) for c in solve(t - first, ids, xy, warp))
    del t, ids, xy
    zoom = required_zoom(warp, cx, cy)
    print(f"Rendering with {100 * (zoom - 1):.1f}% zoom...", flush=True)
    render(a.input, a.output, first, last, warp, cx, cy, zoom, a.crf)
    print(f"Saved {a.output}")


if __name__ == "__main__":
    main()
