"""
src/manipulation.py
Task 9: Manipulation check - baseline synthetic-media detection and metadata provenance.

Components:
  A) Synthetic-media signal:
     - Detects faces in keyframes using OpenCV's built-in Haar Cascade (zero big download).
     - Crops the detected face (or uses the full frame if no face is present).
     - Evaluates synthetic-media probability with an image-classification model (dima806/deepfake_vs_real_image_detection).
     - Reports scores as 'possible synthetic-media signal: 0.xx' (never a bare 'FAKE' stamp).

  B) Provenance and metadata:
     - Extracts container and stream metadata (encoder, creation time, resolution, frame rate) via PyAV.
     - Identifies missing metadata fields.
     - If no provenance metadata is found (standard for compressed social media reels),
       displays: "No provenance data found. This does not mean the video is fake."

  C) Context helper data structures:
     - Provides keyframe image access for reverse image search (Google Lens, TinEye, Yandex, InVID).
"""

import logging
import os
from functools import lru_cache
from typing import List, Dict, Any, Tuple, Optional

import cv2
import numpy as np
from PIL import Image

from src.config import DEEPFAKE_MODEL_NAME

logger = logging.getLogger(__name__)


# ── Part A: Face Detection (OpenCV Built-in Haar Cascade) ────────────────────

@lru_cache(maxsize=1)
def get_face_cascade() -> Optional[cv2.CascadeClassifier]:
    """Load OpenCV's built-in frontal face Haar Cascade classifier.

    Requires no external downloads; uses the xml bundled with opencv-python-headless.
    """
    try:
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        if os.path.exists(cascade_path):
            cascade = cv2.CascadeClassifier(cascade_path)
            if not cascade.empty():
                return cascade
    except Exception as e:
        logger.warning(f"[manipulation] Failed to load Haar cascade: {e}")
    return None


def detect_faces(frame_bgr: np.ndarray) -> List[Tuple[int, int, int, int]]:
    """Detect faces in a BGR video frame using Haar cascade.

    Returns:
        List of bounding boxes: [(x, y, w, h), ...]
    """
    cascade = get_face_cascade()
    if cascade is None or frame_bgr is None or frame_bgr.size == 0:
        return []

    try:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        faces = cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=4,
            minSize=(30, 30),
            flags=cv2.CASCADE_SCALE_IMAGE,
        )
        return [tuple(map(int, box)) for box in faces]
    except Exception as e:
        logger.warning(f"[manipulation] Face detection failed: {e}")
        return []


def get_analysis_crop(
    frame_bgr: np.ndarray,
    faces: List[Tuple[int, int, int, int]],
    margin_ratio: float = 0.15,
) -> Tuple[Image.Image, bool]:
    """Extract face crop (if faces found) or full frame, converted to PIL Image.

    Returns:
        (PIL.Image, face_detected: bool)
    """
    h_img, w_img = frame_bgr.shape[:2]

    if faces:
        # Choose the largest face by area
        best_box = max(faces, key=lambda b: b[2] * b[3])
        x, y, w, h = best_box

        # Add margin around face
        mx = int(w * margin_ratio)
        my = int(h * margin_ratio)
        x1 = max(0, x - mx)
        y1 = max(0, y - my)
        x2 = min(w_img, x + w + mx)
        y2 = min(h_img, y + h + my)

        crop_bgr = frame_bgr[y1:y2, x1:x2]
        crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        return Image.fromarray(crop_rgb), True

    # No face detected: use full frame
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(frame_rgb), False


# ── Part A: Pretrained Deepfake / Synthetic Media Classifier ─────────────────

@lru_cache(maxsize=1)
def _load_deepfake_classifier():
    """Load pretrained image classification model for synthetic media detection.

    Strategy:
      1. Try local HuggingFace cache first (offline-safe).
      2. If not cached, download with informative log message.
      3. If download fails, raise RuntimeError for fail-safe handling.
    """
    from transformers import AutoImageProcessor, AutoModelForImageClassification

    model_name = DEEPFAKE_MODEL_NAME
    try:
        processor = AutoImageProcessor.from_pretrained(model_name, local_files_only=True)
        model = AutoModelForImageClassification.from_pretrained(model_name, local_files_only=True)
        logger.info(f"[manipulation] Loaded {model_name} from local cache.")
    except Exception:
        logger.info(
            f"[manipulation] {model_name} not in local cache. "
            "Downloading (~327 MB, Apache-2.0)..."
        )
        try:
            processor = AutoImageProcessor.from_pretrained(model_name)
            model = AutoModelForImageClassification.from_pretrained(model_name)
        except Exception as e:
            raise RuntimeError(
                f"Cannot load deepfake detection model '{model_name}': {e}. "
                "Ensure internet access or pre-cache model weights."
            )

    model.eval()
    return processor, model


def score_frame_synthetic(crop_image: Image.Image) -> float:
    """Predict the probability that the given crop/image contains synthetic or manipulated media.

    Returns:
        Float score between 0.0 and 1.0 (probability of synthetic/manipulated).
    """
    import torch

    processor, model = _load_deepfake_classifier()
    inputs = processor(images=crop_image, return_tensors="pt")

    with torch.no_grad():
        logits = model(**inputs).logits.squeeze(0)
    probs = torch.nn.functional.softmax(logits, dim=0).tolist()

    # Identify which index corresponds to "Fake" / "Synthetic"
    id2label = getattr(model.config, "id2label", {})
    fake_idx = 1  # Default for dima806/deepfake_vs_real_image_detection ('0': Real, '1': Fake)

    for idx, label_name in id2label.items():
        if any(term in str(label_name).lower() for term in ["fake", "synthetic", "ai", "deepfake"]):
            fake_idx = int(idx)
            break

    score = float(probs[fake_idx]) if fake_idx < len(probs) else 0.0
    return max(0.0, min(1.0, score))


def analyze_keyframes_synthetic(
    keyframes: List[Tuple[float, np.ndarray]],
) -> Dict[str, Any]:
    """Run face detection and synthetic-media classification across all keyframes.

    Args:
        keyframes: List of (timestamp_seconds, frame_bgr_ndarray) tuples.

    Returns:
        dict with:
          - "status": "ok" | "error"
          - "average_score": float
          - "summary_label": str ("possible synthetic-media signal: 0.xx")
          - "frame_results": list of per-frame dicts
    """
    if not keyframes:
        return {
            "status": "No keyframes provided",
            "average_score": 0.0,
            "summary_label": "possible synthetic-media signal: 0.00",
            "frame_results": [],
        }

    results = []
    scores = []

    for idx, (timestamp, frame_bgr) in enumerate(keyframes):
        faces = detect_faces(frame_bgr)
        crop_image, face_detected = get_analysis_crop(frame_bgr, faces)

        try:
            score = score_frame_synthetic(crop_image)
            status = "ok"
        except Exception as e:
            logger.warning(f"[manipulation] Scoring frame {idx} failed: {e}")
            score = 0.0
            status = f"Classifier error: {e}"

        scores.append(score)
        results.append({
            "frame_index": idx,
            "timestamp": round(float(timestamp), 2),
            "face_detected": face_detected,
            "face_count": len(faces),
            "synthetic_score": round(score, 3),
            "label": f"possible synthetic-media signal: {score:.2f}",
            "status": status,
        })

    avg_score = float(np.mean(scores)) if scores else 0.0

    return {
        "status": "ok",
        "average_score": round(avg_score, 3),
        "summary_label": f"possible synthetic-media signal: {avg_score:.2f}",
        "frame_results": results,
    }


# ── Part B: Provenance and Video Metadata ─────────────────────────────────────

def extract_provenance(video_path: str) -> Dict[str, Any]:
    """Inspect video container and codec metadata using PyAV.

    Identifies standard camera/production metadata and highlights missing provenance.
    """
    result: Dict[str, Any] = {
        "has_provenance": False,
        "note": "No provenance data found. This does not mean the video is fake.",
        "container_metadata": {},
        "video_stream": {},
        "missing_fields": [],
    }

    if not video_path or not os.path.exists(video_path):
        result["note"] = "Video file not found."
        return result

    try:
        import av

        container = av.open(video_path)
        meta = dict(container.metadata or {})
        result["container_metadata"] = meta

        v_stream = next((s for s in container.streams if s.type == "video"), None)
        if v_stream:
            fps = float(v_stream.average_rate) if v_stream.average_rate else None
            result["video_stream"] = {
                "codec": getattr(v_stream.codec_context, "name", None),
                "width": v_stream.width,
                "height": v_stream.height,
                "resolution": f"{v_stream.width}x{v_stream.height}" if v_stream.width else "Unknown",
                "frame_rate": round(fps, 2) if fps else "Unknown",
                "stream_metadata": dict(v_stream.metadata or {}),
            }

        container.close()

        # Check for genuine provenance indicators (e.g. camera make/model, original creation date, GPS)
        provenance_keys = ["creation_time", "camera", "model", "make", "location", "author", "artist"]
        found_provenance = any(
            any(pk in k.lower() for pk in provenance_keys)
            for k in meta.keys()
        )

        missing = []
        if "creation_time" not in meta:
            missing.append("Creation timestamp / original recording date")
        if not any(k in str(meta).lower() for k in ["camera", "make", "model", "device"]):
            missing.append("Camera hardware / recording device make and model")
        if not any(k in str(meta).lower() for k in ["location", "gps", "coordinates"]):
            missing.append("Geolocation / GPS tags")
        if not any(k in str(meta).lower() for k in ["author", "artist", "copyright"]):
            missing.append("Original author or copyright provenance")

        result["missing_fields"] = missing

        if found_provenance:
            result["has_provenance"] = True
            result["note"] = "Some device or authoring provenance tags were found in container metadata."
        else:
            result["has_provenance"] = False
            result["note"] = "No provenance data found. This does not mean the video is fake."

    except Exception as e:
        logger.warning(f"[manipulation] Metadata extraction failed: {e}")
        result["note"] = f"Metadata extraction failed: {e}"

    return result


# ── High-Level Manipulation Check Pipeline ───────────────────────────────────

def check_video_manipulation(
    video_path: str,
    keyframes: List[Tuple[float, np.ndarray]],
) -> Dict[str, Any]:
    """Execute the full Task 9 manipulation check.

    Returns:
        dict containing 'synthetic' detection results and 'provenance' metadata.
    """
    synthetic_res = analyze_keyframes_synthetic(keyframes)
    provenance_res = extract_provenance(video_path)

    return {
        "synthetic": synthetic_res,
        "provenance": provenance_res,
    }


def extract_image_provenance(image_path: str) -> Dict[str, Any]:
    """Inspect image EXIF/metadata using Pillow, highlighting missing provenance."""
    result: Dict[str, Any] = {
        "has_provenance": False,
        "note": "No provenance data found. This does not mean the image is fake.",
        "container_metadata": {},
        "video_stream": {},
        "missing_fields": [],
    }
    if not image_path or not os.path.exists(image_path):
        result["note"] = "Image file not found."
        return result

    try:
        from PIL import Image, ExifTags

        with Image.open(image_path) as img:
            w, h = img.size
            fmt = img.format or "Unknown"
            exif_raw = img.getexif()
            exif_dict = {}
            if exif_raw:
                for tag_id, val in exif_raw.items():
                    tag_name = ExifTags.TAGS.get(tag_id, str(tag_id))
                    exif_dict[str(tag_name)] = str(val)[:200]

        result["container_metadata"] = {
            "encoder": exif_dict.get("Software", "Unknown"),
            **exif_dict,
        }
        result["video_stream"] = {
            "codec": fmt,
            "width": w,
            "height": h,
            "resolution": f"{w}x{h}",
            "frame_rate": "N/A (image)",
        }

        keys_lower = " ".join(k.lower() for k in exif_dict.keys())
        missing = []
        if not any(k in keys_lower for k in ("datetime", "date")):
            missing.append("Creation timestamp / original recording date")
        if not any(k in keys_lower for k in ("make", "model", "camera", "lens")):
            missing.append("Camera hardware / recording device make and model")
        if "gps" not in keys_lower:
            missing.append("Geolocation / GPS tags")
        if not any(k in keys_lower for k in ("artist", "author", "copyright")):
            missing.append("Original author or copyright provenance")

        result["missing_fields"] = missing
        has_prov = any(
            k in keys_lower for k in ("make", "model", "datetimeoriginal", "gps", "artist", "copyright")
        )
        result["has_provenance"] = has_prov
        if has_prov:
            result["note"] = "Some camera or authoring EXIF tags were found in image metadata."
        else:
            result["note"] = "No provenance data found. This does not mean the image is fake."
    except Exception as e:
        logger.warning(f"[manipulation] Image metadata extraction failed: {e}")
        result["note"] = f"Metadata extraction failed: {e}"

    return result


def check_image_manipulation(
    image_path: str,
    frames: List[Tuple[float, np.ndarray]],
) -> Dict[str, Any]:
    """Run synthetic-media detection and EXIF provenance check on a photo."""
    return {
        "synthetic": analyze_keyframes_synthetic(frames),
        "provenance": extract_image_provenance(image_path),
    }
