"""
src/identify.py
Visual matching module: identifies which reference library titles
the video keyframes look like using OpenCLIP and FAISS.
"""

import json
from pathlib import Path
from typing import List, Dict, Any, Optional

import cv2
import numpy as np
import torch
from PIL import Image
import faiss

from src.config import (
    CLIP_MODEL_NAME,
    CLIP_PRETRAINED_TAG,
    LIBRARY_INDEX_FILE,
    LIBRARY_IMAGE_META_FILE,
    LIBRARY_TITLES_FILE,
)

# Global module cache so repeated calls avoid reloading weights
_CACHED_LIBRARY: Optional[Dict[str, Any]] = None


def load_library(
    index_path: Optional[Path] = None,
    meta_path: Optional[Path] = None,
    titles_path: Optional[Path] = None,
    model_name: Optional[str] = None,
    pretrained_tag: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Lazy loader for the reference library.
    Loads the FAISS index, image metadata, titles catalog, and the OpenCLIP model.
    Caches the loaded library in memory for subsequent calls.
    Raises FileNotFoundError if library files do not exist.
    """
    global _CACHED_LIBRARY
    if _CACHED_LIBRARY is not None and index_path is None:
        return _CACHED_LIBRARY

    index_file = index_path or LIBRARY_INDEX_FILE
    meta_file = meta_path or LIBRARY_IMAGE_META_FILE
    titles_file = titles_path or LIBRARY_TITLES_FILE

    # Validate that all library artifacts exist
    if not index_file.exists() or not meta_file.exists() or not titles_file.exists():
        raise FileNotFoundError(
            "Reference library files not found. "
            "Please build the library first by running: python scripts/build_library.py"
        )

    # 1. Load FAISS index
    index = faiss.read_index(str(index_file))

    # 2. Load image metadata (row -> title_id + image_file)
    with open(meta_file, "r", encoding="utf-8") as f:
        meta = json.load(f)

    # 3. Load titles catalog (id -> title dict)
    with open(titles_file, "r", encoding="utf-8") as f:
        titles_list = json.load(f)
    titles_dict = {t["id"]: t for t in titles_list}

    # 4. Load OpenCLIP model
    import open_clip

    m_name = model_name or CLIP_MODEL_NAME
    p_tag = pretrained_tag or CLIP_PRETRAINED_TAG
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model, _, preprocess = open_clip.create_model_and_transforms(
        m_name, pretrained=p_tag
    )
    model.to(device)
    model.eval()

    library_data = {
        "index": index,
        "meta": meta,
        "titles": titles_dict,
        "model": model,
        "preprocess": preprocess,
        "device": device,
    }

    if index_path is None:
        _CACHED_LIBRARY = library_data

    return library_data


def embed_frames(
    frames: List[np.ndarray],
    model: Any,
    preprocess: Any,
    device: Optional[str] = None,
) -> np.ndarray:
    """
    Computes L2-normalized OpenCLIP embeddings for a list of video frames.
    Frames are expected as BGR numpy arrays (standard OpenCV format)
    and are converted to RGB before preprocessing.
    Returns:
        np.ndarray of shape (len(frames), 512), dtype float32.
    """
    if not frames:
        return np.empty((0, 512), dtype=np.float32)

    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tensors = []

    for frame in frames:
        # Convert BGR (OpenCV) to RGB (PIL/OpenCLIP)
        if len(frame.shape) == 3 and frame.shape[2] == 3:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        else:
            rgb_frame = frame
        pil_img = Image.fromarray(rgb_frame)
        tensor = preprocess(pil_img)
        tensors.append(tensor)

    batch_tensor = torch.stack(tensors).to(dev)

    with torch.no_grad():
        embeddings = model.encode_image(batch_tensor)
        # L2-normalize vectors so inner product equals cosine similarity
        embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True)
        emb_np = embeddings.cpu().numpy().astype(np.float32)

    return emb_np


def visual_candidates(
    frames: List[np.ndarray],
    keyframe_times: Optional[List[float]] = None,
    library: Optional[Dict[str, Any]] = None,
    top_k: int = 10,
) -> List[Dict[str, Any]]:
    """
    Search the reference library index for the given keyframes.
    Each title receives a score based on its best similarity per frame
    (mean similarity across matched frames, plus a bonus when matching multiple frames).

    Returns:
        List of dicts:
        [
            {
                "title_id": str,
                "title": str,
                "type": str,
                "year": str,
                "visual_score": float,
                "matched_frames": List[str],
                "url": str,
                "overview": str,
            },
            ...
        ]
    """
    if not frames:
        return []

    lib = library if library is not None else load_library()
    index = lib["index"]
    meta = lib["meta"]
    titles = lib["titles"]
    model = lib["model"]
    preprocess = lib["preprocess"]
    device = lib["device"]

    n_frames = len(frames)
    times = (
        keyframe_times
        if keyframe_times is not None and len(keyframe_times) == n_frames
        else [float(i) for i in range(n_frames)]
    )

    # 1. Compute frame embeddings
    frame_embeddings = embed_frames(frames, model, preprocess, device)

    # 2. Query FAISS index for each keyframe
    # Query up to 30 neighbors per frame to catch diverse titles
    search_k = min(30, index.ntotal)
    if search_k <= 0:
        return []

    # Map each title_id to a dict: {frame_idx: max_score_on_this_frame}
    title_frame_scores: Dict[str, Dict[int, float]] = {}

    for frame_idx in range(n_frames):
        q_vec = frame_embeddings[frame_idx : frame_idx + 1]
        scores, match_indices = index.search(q_vec, search_k)

        for rank in range(search_k):
            hit_row = match_indices[0][rank]
            if hit_row < 0 or hit_row >= len(meta):
                continue
            sim_score = float(scores[0][rank])

            # Filter out negative or very weak similarities
            if sim_score < 0.20:
                continue

            hit_meta = meta[hit_row]
            title_id = hit_meta["title_id"]

            if title_id not in title_frame_scores:
                title_frame_scores[title_id] = {}

            # Keep the highest similarity for this title on this specific frame
            current_max = title_frame_scores[title_id].get(frame_idx, 0.0)
            if sim_score > current_max:
                title_frame_scores[title_id][frame_idx] = sim_score

    # 3. Aggregate scores per title
    candidates = []
    for title_id, frame_scores in title_frame_scores.items():
        matched_frame_indices = sorted(frame_scores.keys())
        n_matched = len(matched_frame_indices)

        # Base score: average similarity across frames where it matched
        scores_list = [frame_scores[idx] for idx in matched_frame_indices]
        mean_sim = float(np.mean(scores_list))

        # Small multi-frame bonus: reward titles that consistently match across several scenes
        # (+0.02 for each additional matching frame beyond the first)
        multiframe_bonus = 0.02 * (n_matched - 1) if n_matched > 1 else 0.0
        final_score = round(min(1.0, mean_sim + multiframe_bonus), 4)

        # Formatted list of timestamps for display, e.g. ["0.0s", "1.5s"]
        matched_time_labels = [f"{times[idx]:.1f}s" for idx in matched_frame_indices]

        title_info = titles.get(title_id, {})
        candidates.append(
            {
                "title_id": title_id,
                "title": title_info.get("title", title_id),
                "type": title_info.get("type", "unknown"),
                "year": title_info.get("year", ""),
                "visual_score": final_score,
                "matched_frames": matched_time_labels,
                "url": title_info.get("url", ""),
                "overview": title_info.get("overview", ""),
            }
        )

    # 4. Sort descending by visual_score
    candidates.sort(key=lambda c: c["visual_score"], reverse=True)

    return candidates[:top_k]
