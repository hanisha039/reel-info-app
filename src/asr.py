"""
src/asr.py
Automatic Speech Recognition (ASR) using faster-whisper.
Extracts audio directly from video files and transcribes speech to text.
"""

from typing import Optional
from pathlib import Path


def load_whisper(model_size: str = "base", download_root: Optional[str] = None):
    """
    Lazily loads and returns a faster-whisper WhisperModel instance.
    Runs on CPU with int8 quantization for lightweight and fast execution.
    Stores weights in data/models/whisper to avoid OS permission issues.
    """
    from faster_whisper import WhisperModel

    if download_root is None:
        download_root = str(
            Path(__file__).resolve().parent.parent / "data" / "models" / "whisper"
        )
    Path(download_root).mkdir(parents=True, exist_ok=True)

    return WhisperModel(
        model_size,
        device="cpu",
        compute_type="int8",
        download_root=download_root,
    )


def transcribe(model, video_path: str, language: Optional[str] = None) -> dict:
    """
    Transcribes audio from a video file using the provided WhisperModel.

    Parameters:
    - model: WhisperModel instance (or mock object for tests)
    - video_path: Path to video/audio file
    - language: Optional language code (e.g., 'en', 'hi')

    Returns:
    - dict with keys:
        'language': detected language code
        'language_probability': confidence score (0.0 to 1.0)
        'text': full concatenated transcript string
        'segments': list of dicts with [{'start', 'end', 'text'}]
    """
    try:
        segments_gen, info = model.transcribe(
            video_path,
            language=language,
            vad_filter=True,
            beam_size=5,
        )
    except IndexError:
        raise ValueError("Video has no audio track.")

    segments_list = []
    text_parts = []

    try:
        for seg in segments_gen:
            seg_text = seg.text.strip() if hasattr(seg, "text") else ""
            start = round(float(seg.start), 2) if hasattr(seg, "start") else 0.0
            end = round(float(seg.end), 2) if hasattr(seg, "end") else 0.0

            segments_list.append({
                "start": start,
                "end": end,
                "text": seg_text,
            })
            if seg_text:
                text_parts.append(seg_text)
    except IndexError:
        raise ValueError("Video has no audio track.")

    detected_lang = getattr(info, "language", "unknown") if info else "unknown"
    lang_prob = getattr(info, "language_probability", 0.0) if info else 0.0

    return {
        "language": detected_lang,
        "language_probability": round(float(lang_prob), 2),
        "text": " ".join(text_parts),
        "segments": segments_list,
    }
