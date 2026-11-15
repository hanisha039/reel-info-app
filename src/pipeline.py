"""
Main pipeline: receives a video path and returns all results as a plain dict.
app.py calls only this file; this file calls the src/ modules.

Result shape:
{
  "data": {
      "video_info": {...},
      "keyframe_times": [0.0, 3.0, ...],
      "speech": {
          "language": "en",
          "language_probability": 0.98,
          "text": "Full transcript...",
          "segments": [{"start": 0.0, "end": 2.5, "text": "..."}]
      },
      "timings_seconds": {"video_info": 0.01, "keyframes": 0.12, "speech": 1.2},
      "errors": {"speech": "Video has no audio track."}
  },
  "frames": [(time_float, bgr_numpy_array), ...]
}
"""

import time


def save_upload_to_temp(uploaded_file) -> str:
    """Helper to save an uploaded file to a temporary location."""
    from src.video_utils import save_upload_to_temp as _save
    return _save(uploaded_file)


def load_whisper_model(model_size: str = "base"):
    """Helper to lazily load the speech recognition model."""
    from src.asr import load_whisper
    return load_whisper(model_size)


def analyze_video(
    video_path: str,
    max_frames: int = 8,
    whisper_model=None,
    speech_model_size: str = "base",
) -> dict:
    """
    Run all analysis steps on the given video file.
    Each step is wrapped in try/except so one failure never stops the rest.
    Returns a dict with 'data' (JSON-friendly) and 'frames' (numpy arrays).
    """
    from src.video_utils import get_video_info, extract_keyframes

    data = {
        "video_info": {},
        "timings_seconds": {},
        "errors": {},
        "speech": {
            "language": "unknown",
            "language_probability": 0.0,
            "text": "",
            "segments": [],
        },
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
        data["keyframe_times"] = [round(t, 2) for t, _ in frames]
    except Exception as e:
        data["errors"]["keyframes"] = str(e)
    data["timings_seconds"]["keyframes"] = round(time.perf_counter() - t0, 3)

    # ── Step 3: Speech to text (faster-whisper) ───────────────────────────────
    t0 = time.perf_counter()
    try:
        from src.asr import transcribe, load_whisper

        model = whisper_model
        if model is None:
            model = load_whisper(speech_model_size)

        speech_result = transcribe(model, video_path)
        data["speech"] = speech_result
    except Exception as e:
        data["errors"]["speech"] = str(e)
    data["timings_seconds"]["speech"] = round(time.perf_counter() - t0, 3)

    return {"data": data, "frames": frames}
