"""
scripts/make_clip_from_image.py
Generates two 5-second vertical test clips (360x640, H.264) from a library image:
1. Clean clip: standard vertical reel fitting the image.
2. Harder clip: cropped, darkened, contrast-adjusted, with reel caption overlay.

Usage:
    python scripts/make_clip_from_image.py
    python scripts/make_clip_from_image.py --image data/library/images/tmdb_movie_1726_0.jpg
"""

import sys
import argparse
from pathlib import Path
import cv2
import numpy as np

try:
    import imageio
    import imageio_ffmpeg  # noqa: F401
except ImportError:
    sys.exit(
        "Please install imageio[ffmpeg] first:\n"
        "  .venv\\Scripts\\python -m pip install imageio[ffmpeg]"
    )

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_IMAGES_DIR = ROOT_DIR / "data" / "library" / "images"
SAMPLE_DIR = ROOT_DIR / "sample_videos"

WIDTH, HEIGHT = 360, 640
FPS = 30
DURATION_SEC = 5.0


def find_default_image() -> Path:
    """Find a representative image from data/library/images/."""
    if not DEFAULT_IMAGES_DIR.exists():
        raise FileNotFoundError(
            f"Images directory not found at {DEFAULT_IMAGES_DIR}. Run build_library.py first."
        )

    # Prefer Iron Man or Solo Leveling if available
    for candidate in ["*1726*.jpg", "*iron*.jpg", "*solo*.jpg"]:
        matches = list(DEFAULT_IMAGES_DIR.glob(candidate))
        if matches:
            return matches[0]

    all_images = list(DEFAULT_IMAGES_DIR.glob("*.jpg")) + list(DEFAULT_IMAGES_DIR.glob("*.png"))
    if not all_images:
        raise FileNotFoundError(f"No image files found in {DEFAULT_IMAGES_DIR}")
    return all_images[0]


def make_clean_frame(img_bgr: np.ndarray) -> np.ndarray:
    """Resize/pad the image into 360x640 vertical format with letterbox padding."""
    h, w = img_bgr.shape[:2]
    scale = min(WIDTH / w, HEIGHT / h)
    nw, nh = int(w * scale), int(h * scale)

    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)

    # Centre the resized image on the canvas
    y_off = (HEIGHT - nh) // 2
    x_off = (WIDTH - nw) // 2
    canvas[y_off : y_off + nh, x_off : x_off + nw] = resized
    return canvas


def make_hard_frame(img_bgr: np.ndarray) -> np.ndarray:
    """
    Creates a challenging reel frame:
    1. Center crop (zoom in on the central 65% region)
    2. Darker exposure and altered contrast
    3. Resized to 360x640
    4. Social media caption overlay ("WATCH TILL THE END 🍿")
    """
    h, w = img_bgr.shape[:2]

    # Center crop: central 65% area
    crop_h = int(h * 0.65)
    crop_w = int(w * 0.65)
    y1 = (h - crop_h) // 2
    x1 = (w - crop_w) // 2
    cropped = img_bgr[y1 : y1 + crop_h, x1 : x1 + crop_w]

    # Resize to vertical reel aspect ratio
    resized = cv2.resize(cropped, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)

    # Darker brightness & slight contrast change: I_new = 0.65 * I - 10
    darkened = np.clip(resized.astype(np.float32) * 0.65 - 10, 0, 255).astype(np.uint8)

    # Add reel overlay text and banner
    # Dark semi-transparent banner at bottom
    overlay = darkened.copy()
    cv2.rectangle(overlay, (0, HEIGHT - 120), (WIDTH, HEIGHT - 30), (20, 20, 20), -1)
    darkened = cv2.addWeighted(overlay, 0.6, darkened, 0.4, 0)

    # Text overlay
    font = cv2.FONT_HERSHEY_DUPLEX
    cv2.putText(
        darkened,
        "WAIT FOR THE ENDING!",
        (25, HEIGHT - 75),
        font,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        darkened,
        "Best scene ever #reel",
        (45, HEIGHT - 45),
        font,
        0.50,
        (200, 200, 200),
        1,
        cv2.LINE_AA,
    )

    return darkened


def write_video_clip(frame_bgr: np.ndarray, out_path: Path, duration_sec: float = 5.0, fps: int = 30):
    """Write static/looping video using imageio libx264."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

    writer = imageio.get_writer(
        str(out_path),
        fps=fps,
        codec="libx264",
        macro_block_size=None,
        pixelformat="yuv420p",
        output_params=["-crf", "23", "-preset", "fast"],
    )

    total_frames = int(duration_sec * fps)
    for _ in range(total_frames):
        writer.append_data(frame_rgb)

    writer.close()
    print(f"✅ Generated {out_path.name} ({duration_sec}s, {WIDTH}x{HEIGHT}, {out_path.stat().st_size / 1024:.0f} KB)")


def main():
    parser = argparse.ArgumentParser(description="Generate clean and hard test clips from a library image")
    parser.add_argument("--image", type=str, default=None, help="Path to input library image")
    parser.add_argument(
        "--output-clean",
        type=str,
        default=str(SAMPLE_DIR / "test_clip_clean.mp4"),
        help="Path for clean test clip",
    )
    parser.add_argument(
        "--output-hard",
        type=str,
        default=str(SAMPLE_DIR / "test_clip_hard.mp4"),
        help="Path for hard test clip",
    )
    parser.add_argument("--duration", type=float, default=DURATION_SEC, help="Duration in seconds")
    parser.add_argument("--fps", type=int, default=FPS, help="Frames per second")
    args = parser.parse_args()

    # Determine input image
    if args.image:
        img_path = Path(args.image)
        if not img_path.exists():
            sys.exit(f"Specified image not found: {img_path}")
    else:
        img_path = find_default_image()

    print(f"Input source image: {img_path}")
    img_bgr = cv2.imread(str(img_path))
    if img_bgr is None:
        sys.exit(f"Failed to read image at {img_path}")

    # 1. Clean clip
    clean_frame = make_clean_frame(img_bgr)
    write_video_clip(clean_frame, Path(args.output_clean), duration_sec=args.duration, fps=args.fps)

    # 2. Harder clip (cropped, darker, overlaid)
    hard_frame = make_hard_frame(img_bgr)
    write_video_clip(hard_frame, Path(args.output_hard), duration_sec=args.duration, fps=args.fps)

    print("\nBoth test clips successfully generated in sample_videos/!")


if __name__ == "__main__":
    main()
