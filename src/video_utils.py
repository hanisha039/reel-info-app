"""
Video utilities: save uploads, read video metadata, extract keyframes.
Used by pipeline.py – returns plain dicts and numpy arrays.
"""

import math
import tempfile
from pathlib import Path
import numpy as np
import cv2


# ── 1. Save an uploaded file to a temp file and return its path ─────────────

def save_upload_to_temp(uploaded_file) -> str:
    """Write a Streamlit UploadedFile to a temp file; return the path string."""
    suffix = Path(uploaded_file.name).suffix or ".mp4"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        if hasattr(uploaded_file, "getvalue"):
            tmp.write(uploaded_file.getvalue())
        else:
            tmp.write(uploaded_file.read())
        return tmp.name


# ── 2. Read basic info about a video file ───────────────────────────────────

def get_video_info(path: str) -> dict:
    """
    Open the video and return fps, total frame count, width, height,
    duration in seconds, and file size. Raises ValueError if file cannot be opened.
    """
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {path!r}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    if frames <= 0 or width <= 0 or height <= 0:
        raise ValueError(f"Could not read valid frames from video: {path!r}")

    # Guard against missing or invalid fps metadata (assume 30 fps)
    if not fps or math.isnan(fps) or fps <= 0:
        fps = 30.0

    duration = frames / fps if frames > 0 else 0.0
    size_bytes = Path(path).stat().st_size if Path(path).exists() else 0

    return {
        "fps": round(fps, 2),
        "frames": frames,
        "width": width,
        "height": height,
        "duration_seconds": round(duration, 2),
        "size_bytes": size_bytes,
        "size_mb": round(size_bytes / (1024 * 1024), 2),
    }


# ── 3. Extract keyframes ─────────────────────────────────────────────────────

def _tiny_gray(bgr_img, size=32):
    """Shrink a BGR image to a tiny square and convert to grayscale.
    Used for fast 'looks similar?' comparison."""
    small = cv2.resize(bgr_img, (size, size), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)


def _mean_abs_diff(a, b):
    """Average absolute pixel difference between two tiny grayscale images."""
    return float(np.mean(np.abs(a.astype(np.float32) - b.astype(np.float32))))


def _shrink_if_large(bgr_img, max_side: int):
    """Resize so neither dimension exceeds max_side, keeping aspect ratio."""
    h, w = bgr_img.shape[:2]
    if h <= max_side and w <= max_side:
        return bgr_img
    scale = max_side / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    return cv2.resize(bgr_img, (new_w, new_h), interpolation=cv2.INTER_AREA)


def extract_keyframes(
    path: str,
    max_frames: int = 8,
    every_seconds: float = 1.0,
    min_change: float = 3.0,
    max_side: int = 1280,
) -> list:
    """
    Pull up to max_frames representative frames from the video.

    Strategy:
    - Look at one frame every every_seconds (use grab/retrieve so skipped
      frames are fast – we don't decode what we don't need).
    - Skip a frame that looks almost the same as the last kept one
      (mean-absolute-difference of tiny grayscale thumbnails < min_change).
    - If we collected more than max_frames, keep an evenly spread subset.
    - Shrink frames whose longest side exceeds max_side.

    Returns a list of (time_seconds, bgr_image) tuples.
    """
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {path!r}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not fps or math.isnan(fps) or fps <= 0:
        fps = 30.0

    # How many frames to skip between samples
    step = max(1, int(fps * every_seconds))

    candidates = []          # (time_seconds, bgr_image)
    last_thumb = None        # tiny grayscale of the last kept frame
    frame_idx = 0

    while frame_idx < total_frames:
        # Seek to the target frame index
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.retrieve() if cap.grab() else (False, None)
        if not ok or frame is None:
            frame_idx += step
            continue

        thumb = _tiny_gray(frame)

        # Keep this frame only if it differs enough from the last kept one
        if last_thumb is None or _mean_abs_diff(thumb, last_thumb) >= min_change:
            t = frame_idx / fps
            frame_out = _shrink_if_large(frame, max_side)
            candidates.append((t, frame_out))
            last_thumb = thumb

        frame_idx += step

    cap.release()

    # If we collected too many, keep an evenly spread subset
    if len(candidates) > max_frames:
        if max_frames <= 1:
            candidates = candidates[:1]
        else:
            indices = [
                round(i * (len(candidates) - 1) / (max_frames - 1))
                for i in range(max_frames)
            ]
            candidates = [candidates[i] for i in sorted(set(indices))]

    return candidates
