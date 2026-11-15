"""
scripts/make_test_video.py
Creates sample_videos/test_clip.mp4 - a 12-second vertical video (360x640)
with 4 colour scenes of 3 seconds each and big white text overlaid.
Uses imageio-ffmpeg (H.264) so the clip plays in every browser.

Run from the project root:
    .venv/Scripts/python scripts/make_test_video.py
"""

import sys
from pathlib import Path

import cv2
import numpy as np

# ── Make sure we can import imageio[ffmpeg] ──────────────────────────────────
try:
    import imageio
    import imageio_ffmpeg  # noqa: F401 – just checks the package is there
except ImportError:
    sys.exit("Please install imageio-ffmpeg first:\n"
             "  .venv\\Scripts\\python -m pip install imageio[ffmpeg]")

# ── Video parameters ─────────────────────────────────────────────────────────
OUT_PATH = Path(__file__).parent.parent / "sample_videos" / "test_clip.mp4"
WIDTH, HEIGHT = 360, 640      # vertical / portrait (exact 360x640)
FPS = 30
SCENE_DURATION = 3            # seconds per scene
SCENES = [
    {"color": (30,  20,  80),  "text": "MANHWA RECOMMENDATION"},    # dark purple/navy
    {"color": (180, 40,  40),  "text": "Top 3 reasons to read it"},  # crimson red
    {"color": (30,  160, 50),  "text": "Episode 1 is free online"},  # emerald green
    {"color": (220, 150, 30),  "text": "Follow for more"},           # amber orange
]

# ── Font settings ─────────────────────────────────────────────────────────────
FONT = cv2.FONT_HERSHEY_DUPLEX
FONT_SCALE = 0.9
FONT_THICKNESS = 2
TEXT_COLOR = (255, 255, 255)  # white


def _draw_frame(scene: dict) -> np.ndarray:
    """Draw one BGR frame: solid background + centred white text."""
    # Note: OpenCV colour order is BGR, not RGB
    bgr_color = scene["color"][::-1]          # convert RGB -> BGR
    frame = np.full((HEIGHT, WIDTH, 3), bgr_color, dtype=np.uint8)

    # Wrap text so it fits comfortably within the video width
    words = scene["text"].split()
    lines, line = [], ""
    for word in words:
        test = (line + " " + word).strip()
        (tw, _), _ = cv2.getTextSize(test, FONT, FONT_SCALE, FONT_THICKNESS)
        if tw > WIDTH - 40:
            lines.append(line)
            line = word
        else:
            line = test
    lines.append(line)

    # Centre the block of text vertically
    line_h = cv2.getTextSize("A", FONT, FONT_SCALE, FONT_THICKNESS)[0][1] + 16
    total_h = line_h * len(lines)
    y = (HEIGHT - total_h) // 2 + line_h

    for ln in lines:
        (tw, _), _ = cv2.getTextSize(ln, FONT, FONT_SCALE, FONT_THICKNESS)
        x = (WIDTH - tw) // 2
        cv2.putText(frame, ln, (x, y), FONT, FONT_SCALE,
                    TEXT_COLOR, FONT_THICKNESS, cv2.LINE_AA)
        y += line_h

    return frame


def main():
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    # imageio writer with H.264 codec -> browser-compatible playback
    writer = imageio.get_writer(
        str(OUT_PATH),
        fps=FPS,
        codec="libx264",
        macro_block_size=None,
        pixelformat="yuv420p",
        output_params=["-crf", "23", "-preset", "fast"],
    )

    total_frames = len(SCENES) * SCENE_DURATION * FPS
    written = 0
    for scene in SCENES:
        bgr = _draw_frame(scene)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)  # imageio wants RGB
        for _ in range(SCENE_DURATION * FPS):
            writer.append_data(rgb)
            written += 1

    writer.close()
    print(f"✅  Wrote {written} frames → {OUT_PATH}")
    print(f"    Resolution: {WIDTH}x{HEIGHT}")
    print(f"    Duration  : {written / FPS:.1f} s")
    print(f"    Size      : {OUT_PATH.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
