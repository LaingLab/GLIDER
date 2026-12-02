"""Render the synthetic arena clip the no-hardware demo plays.

    python tools/make_demo_video.py            # writes src/glider/assets/demo_arena.mp4
    python tools/make_demo_video.py out.mp4    # somewhere else

A top-down "arena": a light, slightly noisy floor with a darker wall, the
stimulus zone painted on it, and a dark elongated ellipse -- the "animal" --
wandering a smooth random path that visits the zone a few times. Nothing in it
was filmed, so there are no rights to clear; it is only there so the demo has
something to track.

Deterministic: a fixed seed, so re-running it gives the same path (the encoder
may still differ by a few bytes between OpenCV builds). The zone comes from
:mod:`glider.demo`, which the demo experiment uses too, so the two cannot drift
apart without ``tests/unit/test_demo.py`` noticing.

Everything runs on the main thread, including ``cv2.VideoWriter``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from glider.demo import ZONE_RECT, demo_video_path  # noqa: E402

WIDTH, HEIGHT = 640, 480
FPS = 30
SECONDS = 20
SEED = 47

#: The arena wall's inner edge, in pixels. The animal stays inside it.
MARGIN = 40
#: Animal ellipse half-axes, pixels: long along the heading, short across it.
BODY = (26, 11)
#: How many waypoints the path threads, and which of them lie in the zone.
WAYPOINTS = 11
IN_ZONE = (2, 5, 8)


def _floor(rng: np.random.Generator) -> np.ndarray:
    """The static background: bedding-like texture, a wall, the painted zone."""
    texture = rng.normal(0.0, 6.0, (HEIGHT // 4, WIDTH // 4)).astype(np.float32)
    texture = cv2.resize(texture, (WIDTH, HEIGHT), interpolation=cv2.INTER_CUBIC)
    floor = np.clip(196.0 + texture + rng.normal(0.0, 2.0, (HEIGHT, WIDTH)), 0, 255)
    img = cv2.cvtColor(floor.astype(np.uint8), cv2.COLOR_GRAY2BGR)

    # The arena wall: a darker band round the edge.
    wall = np.zeros((HEIGHT, WIDTH), np.uint8)
    wall[:] = 1
    wall[MARGIN - 12 : HEIGHT - MARGIN + 12, MARGIN - 12 : WIDTH - MARGIN + 12] = 0
    img[wall == 1] = (img[wall == 1] * 0.62).astype(np.uint8)

    # The zone: a faint tint and an outline, as tape on the floor would look.
    (x1, y1), (x2, y2) = ZONE_RECT
    p1 = (int(x1 * WIDTH), int(y1 * HEIGHT))
    p2 = (int(x2 * WIDTH), int(y2 * HEIGHT))
    tint = img.copy()
    cv2.rectangle(tint, p1, p2, (150, 205, 230), -1)
    img = cv2.addWeighted(tint, 0.25, img, 0.75, 0)
    cv2.rectangle(img, p1, p2, (60, 140, 200), 2)
    return img


def _waypoints(rng: np.random.Generator) -> np.ndarray:
    """Random points in the arena, some of them forced into the zone."""
    (x1, y1), (x2, y2) = ZONE_RECT
    inner = (
        MARGIN + BODY[0],
        WIDTH - MARGIN - BODY[0],
        MARGIN + BODY[0],
        HEIGHT - MARGIN - BODY[0],
    )
    pts = []
    for i in range(WAYPOINTS):
        if i in IN_ZONE:
            # Well inside, so the centroid clearly crosses the edge.
            x = rng.uniform(x1 + 0.25 * (x2 - x1), x2 - 0.25 * (x2 - x1)) * WIDTH
            y = rng.uniform(y1 + 0.25 * (y2 - y1), y2 - 0.25 * (y2 - y1)) * HEIGHT
        else:
            # Outside the zone, on the open floor to its left.
            x = rng.uniform(inner[0], x1 * WIDTH - 60)
            y = rng.uniform(inner[2], inner[3])
        pts.append((x, y))
    return np.array(pts, dtype=np.float64)


def _catmull_rom(points: np.ndarray, samples: int) -> np.ndarray:
    """A smooth curve through ``points``, resampled to ``samples`` positions."""
    padded = np.vstack([points[0], points, points[-1]])
    segments = len(points) - 1
    out = []
    for t in np.linspace(0.0, segments, samples, endpoint=False):
        i = min(int(t), segments - 1)
        u = t - i
        p0, p1, p2, p3 = padded[i], padded[i + 1], padded[i + 2], padded[i + 3]
        out.append(
            0.5
            * (
                2 * p1
                + (-p0 + p2) * u
                + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u**2
                + (-p0 + 3 * p1 - 3 * p2 + p3) * u**3
            )
        )
    return np.array(out)


def path(seed: int = SEED) -> np.ndarray:
    """The animal's centroid on every frame, ``(frames, 2)`` in pixels."""
    rng = np.random.default_rng(seed)
    _floor(rng)  # consume the same draws as render(), so the path is the same
    return _catmull_rom(_waypoints(rng), FPS * SECONDS)


def render(out: Path, seed: int = SEED) -> Path:
    """Write the clip to ``out`` and return it."""
    rng = np.random.default_rng(seed)
    floor = _floor(rng)
    centres = _catmull_rom(_waypoints(rng), FPS * SECONDS)
    noise_rng = np.random.default_rng(seed + 1)

    out.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (WIDTH, HEIGHT))
    if not writer.isOpened():
        raise RuntimeError(f"could not open a video writer for {out}")
    try:
        heading = 0.0
        for n, (x, y) in enumerate(centres):
            nxt = centres[min(n + 1, len(centres) - 1)]
            dx, dy = nxt[0] - x, nxt[1] - y
            if abs(dx) + abs(dy) > 1e-6:
                heading = float(np.degrees(np.arctan2(dy, dx)))
            frame = floor.copy()
            centre = (int(round(x)), int(round(y)))
            # A soft shadow, then the body, then a lighter head spot.
            cv2.ellipse(frame, centre, (BODY[0] + 3, BODY[1] + 3), heading, 0, 360, (150,) * 3, -1)
            cv2.ellipse(frame, centre, BODY, heading, 0, 360, (45, 42, 40), -1, cv2.LINE_AA)
            rad = np.radians(heading)
            head = (int(x + 0.7 * BODY[0] * np.cos(rad)), int(y + 0.7 * BODY[0] * np.sin(rad)))
            cv2.circle(frame, head, 4, (70, 66, 62), -1, cv2.LINE_AA)
            # A little sensor noise, so the clip is not unnaturally clean.
            grain = noise_rng.normal(0.0, 1.5, frame.shape[:2]).astype(np.int16)
            frame = np.clip(frame.astype(np.int16) + grain[..., None], 0, 255).astype(np.uint8)
            writer.write(frame)
    finally:
        writer.release()
    return out


def main(argv: list[str]) -> int:
    out = Path(argv[1]) if len(argv) > 1 else demo_video_path()
    render(out)
    size_kb = out.stat().st_size / 1024
    print(f"wrote {out} ({size_kb:.0f} KB, {FPS * SECONDS} frames)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
