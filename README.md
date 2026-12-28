# Vibal

A vibe coded virtual gimbal for drone footage. It removes the jitter and rolling-shutter wobble left by a broken gimbal, using only the video itself.

![How the stabilizer works, in five steps](docs/how-it-works.webp)

*Real footage in slow motion. The row nudges in step 4 are drawn 6 times larger.*

## How it works

1. **Track** thousands of points from frame to frame.
2. **Solve** for a smooth warp per frame that makes those points move smoothly. The warp varies by row, because a rolling shutter records the picture from top to bottom.
3. **Keep the flight** by removing the slow part of the warp, so only the shake is corrected.
4. **Render** each frame once, with a slight zoom to hide the moving edges.

There is no AI model, and it needs no gyro data.

## The math

**The problem.** A rolling shutter records the rows of a frame one after the other. Vibration moves the camera during this time. Thus, each row has a different displacement. One shift or rotation of the full frame cannot correct this.

**The model.** Each frame has a smooth correction $D$. The correction of a point $(x, y)$ is:

$$D(x, y) = \sum_k B_k(y)\,(a_k + b_k s + c_k s^2)$$

$B_k$ are 20 smooth curves (cubic B-splines) along the height of the frame. $s$ is the horizontal position, from -1 to 1. The value $a$ moves a row, $b$ stretches it, and $c$ bends it.

**The solution.** The drone moves smoothly. Thus, a tracked point $p$ must have an almost constant speed. The corrected point is $q = p + D(p)$. The solver makes this change of speed as small as possible:

$$q_{t-h} - 2q_t + q_{t+h}, \quad h = 1, 2, 4 \text{ frames}$$

This is a linear least-squares problem. The solver calculates all frames together, five times. After each calculation, it decreases the weight of points with large errors.

**The limits on the solution.** Points near the drone move quickly, but this motion is real. Thus, fast points have a low weight. Adjacent rows must have almost the same correction. This prevents local distortion.

**The real flight.** The solver also removes some of the slow camera motion. A filter (Savitzky-Golay, 41 frames) finds the slow part of $D$. The program subtracts this part and keeps only the fast correction.

## Usage

Install [uv](https://docs.astral.sh/uv/), then run:

```bash
uv run python -m vibal input.mp4 output.mp4
```

## Limits

- Tuned on 4K, 30 fps footage from one drone, and only run on Windows so far.
- It can't remove motion blur or slow sway of about 1 Hz.
- Audio is dropped.
- Long clips need a lot of memory. Use `--start` and `--end` to process part of a clip.
