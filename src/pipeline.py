"""
Main pipeline: receives a video path and returns all results as a plain dict.
app.py calls only this file; this file calls the src/ modules.

Result shape:
{
  "data": {
      "video_info": {...},
      "keyframe_times": [0.0, 3.0, ...],
      "timings_seconds": {"video_info": 0.01, ...},
      "errors": {"video_info": "...", ...}
  },
  "frames": [(time_float, bgr_numpy_array), ...]
}
"""

import time


def save_upload_to_temp(uploaded_file) -> str:
    """Helper to save an uploaded file to a temporary location."""
    from src.video_utils import save_upload_to_temp as _save
    return _save(uploaded_file)


def analyze_video(video_path: str, max_frames: int = 8) -> dict:
    """
    Run all analysis steps on the given video file.
    Each step is wrapped in a try/except so one failure never stops the rest.
    Returns a dict with 'data' (JSON-friendly) and 'frames' (numpy arrays).
    """
    # Import here so heavy modules load only when needed
    from src.video_utils import get_video_info, extract_keyframes

    data = {
        "video_info": {},
        "timings_seconds": {},
        "errors": {},
    }
    frames = []

    # ── Step 1: Video metadata ───────────────────────────────────────────────
    t0 = time.perf_counter()
    try:
        data["video_info"] = get_video_info(video_path)
    except Exception as e:
        data["errors"]["video_info"] = str(e)
    data["timings_seconds"]["video_info"] = round(time.perf_counter() - t0, 3)

    # ── Step 2: Keyframes ────────────────────────────────────────────────────
    t0 = time.perf_counter()
    try:
        frames = extract_keyframes(video_path, max_frames=max_frames)
        # Store timestamps (the images themselves live outside 'data')
        data["keyframe_times"] = [round(t, 2) for t, _ in frames]
    except Exception as e:
        data["errors"]["keyframes"] = str(e)
    data["timings_seconds"]["keyframes"] = round(time.perf_counter() - t0, 3)

    return {"data": data, "frames": frames}
