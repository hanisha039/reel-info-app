"""
scripts/make_popular_reel.py
Creates sample_videos/test_clip_popular.mp4 - a vertical video (360x640)
for a known popular title ('Solo Leveling') with clear on-screen text and visual keyframes.
"""

from pathlib import Path
import cv2
import numpy as np
import imageio

ROOT_DIR = Path(__file__).resolve().parent.parent
OUT_PATH = ROOT_DIR / "sample_videos" / "test_clip_popular.mp4"
IMG_PATH = ROOT_DIR / "data" / "library" / "images" / "anilist_anime_151807_0.png"

WIDTH, HEIGHT = 360, 640
FPS = 30
DURATION_SEC = 4.0

FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 1.1
FONT_THICKNESS = 3


def main():
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    
    # Read the library image
    if IMG_PATH.exists():
        img = cv2.imread(str(IMG_PATH))
    else:
        img_files = list((ROOT_DIR / "data" / "library" / "images").glob("*.jpg"))
        img = cv2.imread(str(img_files[0]))

    # Scale image to fit vertical frame
    h, w = img.shape[:2]
    scale = min(WIDTH / w, HEIGHT / h)
    nw, nh = int(w * scale), int(h * scale)
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)

    canvas = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    y_off = (HEIGHT - nh) // 2
    x_off = (WIDTH - nw) // 2
    canvas[y_off : y_off + nh, x_off : x_off + nw] = resized

    # Prominent header banner for OCR readability
    cv2.rectangle(canvas, (0, 30), (WIDTH, 130), (0, 0, 0), -1)
    text1 = "SOLO LEVELING"
    (tw1, th1), _ = cv2.getTextSize(text1, FONT, FONT_SCALE, FONT_THICKNESS)
    cv2.putText(canvas, text1, ((WIDTH - tw1) // 2, 95), FONT, FONT_SCALE, (255, 255, 255), FONT_THICKNESS, cv2.LINE_AA)

    # Sub-caption banner at bottom
    cv2.rectangle(canvas, (0, HEIGHT - 100), (WIDTH, HEIGHT - 30), (20, 20, 20), -1)
    text2 = "#sololeveling"
    (tw2, th2), _ = cv2.getTextSize(text2, FONT, 0.8, 2)
    cv2.putText(canvas, text2, ((WIDTH - tw2) // 2, HEIGHT - 55), FONT, 0.8, (0, 230, 255), 2, cv2.LINE_AA)

    # Write video
    writer = imageio.get_writer(
        str(OUT_PATH),
        fps=FPS,
        codec="libx264",
        macro_block_size=None,
        pixelformat="yuv420p",
        output_params=["-crf", "20", "-preset", "fast"],
    )

    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    total_frames = int(FPS * DURATION_SEC)
    for _ in range(total_frames):
        writer.append_data(rgb)
    writer.close()
    print(f"Created popular test reel: {OUT_PATH}")


if __name__ == "__main__":
    main()
