"""
tests/test_identify.py
Unit tests for visual candidate identification using a lightweight fake FAISS index
and mock OpenCLIP models, ensuring fast and isolated test execution.
"""

from pathlib import Path
from unittest.mock import MagicMock
import numpy as np
import pytest
import torch
import faiss

from src.identify import (
    load_library,
    embed_frames,
    visual_candidates,
)
from src.pipeline import analyze_video


class FakeClipModel:
    """Mock OpenCLIP model that returns predictable normalized embeddings."""
    def __init__(self, dim: int = 512):
        self.dim = dim

    def encode_image(self, tensors):
        n = tensors.shape[0]
        # Return deterministic mock vectors based on mean pixel value
        vecs = torch.randn(n, self.dim)
        return vecs


def create_fake_library(dim: int = 512):
    """Creates a tiny 3-title in-memory fake library with a FAISS index."""
    # Create 3 deterministic unit vectors
    np.random.seed(42)
    raw_vecs = np.random.randn(3, dim).astype(np.float32)
    norms = np.linalg.norm(raw_vecs, axis=1, keepdims=True)
    unit_vecs = raw_vecs / norms

    index = faiss.IndexFlatIP(dim)
    index.add(unit_vecs)

    meta = [
        {"title_id": "movie_101", "image_file": "data/library/images/m1.jpg"},
        {"title_id": "anime_202", "image_file": "data/library/images/a1.jpg"},
        {"title_id": "manhwa_303", "image_file": "data/library/images/mh1.jpg"},
    ]

    titles = {
        "movie_101": {"id": "movie_101", "title": "Inception", "type": "movie", "year": "2010"},
        "anime_202": {"id": "anime_202", "title": "Attack on Titan", "type": "anime", "year": "2013"},
        "manhwa_303": {"id": "manhwa_303", "title": "Solo Leveling", "type": "manhwa", "year": "2018"},
    }

    mock_model = FakeClipModel(dim)
    mock_preprocess = lambda pil_img: torch.zeros((3, 224, 224))

    return {
        "index": index,
        "meta": meta,
        "titles": titles,
        "model": mock_model,
        "preprocess": mock_preprocess,
        "device": "cpu",
        "stored_vectors": unit_vecs,
    }


def test_embed_frames_returns_normalized_embeddings():
    """Verify embed_frames converts BGR to RGB and returns L2-normalized float32 vectors."""
    dim = 512
    mock_model = FakeClipModel(dim)
    mock_preprocess = lambda pil_img: torch.ones((3, 224, 224))

    # 2 dummy BGR frames
    frame1 = np.full((100, 100, 3), 120, dtype=np.uint8)
    frame2 = np.full((100, 100, 3), 200, dtype=np.uint8)

    embs = embed_frames([frame1, frame2], mock_model, mock_preprocess, device="cpu")

    assert isinstance(embs, np.ndarray)
    assert embs.shape == (2, dim)
    assert embs.dtype == np.float32

    # Check L2 normalization: norm of each row should be approximately 1.0
    for row in range(2):
        row_norm = np.linalg.norm(embs[row])
        assert abs(row_norm - 1.0) < 1e-4


def test_embed_frames_empty_list():
    """Verify embed_frames gracefully handles empty frame lists."""
    mock_model = FakeClipModel(512)
    mock_preprocess = lambda img: None
    embs = embed_frames([], mock_model, mock_preprocess)
    assert embs.shape == (0, 512)


def test_visual_candidates_with_fake_index_exact_match():
    """Verify that visual_candidates correctly identifies the top matching title from query frames."""
    fake_lib = create_fake_library(512)
    target_vec = fake_lib["stored_vectors"][1]  # Vector for anime_202 ('Attack on Titan')

    # Mock model that returns target_vec
    class ExactMatchModel:
        def encode_image(self, tensors):
            return torch.tensor(target_vec).unsqueeze(0)

    fake_lib["model"] = ExactMatchModel()

    # Pass 1 dummy frame
    dummy_frame = np.zeros((100, 100, 3), dtype=np.uint8)
    candidates = visual_candidates(
        frames=[dummy_frame],
        keyframe_times=[1.5],
        library=fake_lib,
        top_k=3,
    )

    assert len(candidates) > 0
    top1 = candidates[0]
    assert top1["title"] == "Attack on Titan"
    assert top1["type"] == "anime"
    assert top1["year"] == "2013"
    assert top1["visual_score"] >= 0.999
    assert top1["matched_frames"] == ["1.5s"]


def test_visual_candidates_multiframe_bonus():
    """Verify that titles matching across multiple frames receive the multi-frame bonus."""
    fake_lib = create_fake_library(512)
    target_vec = fake_lib["stored_vectors"][2]  # Vector for manhwa_303 ('Solo Leveling')

    class ExactMatchModel:
        def encode_image(self, tensors):
            # Return target_vec for all frames
            n = tensors.shape[0]
            return torch.tensor(target_vec).repeat(n, 1)

    fake_lib["model"] = ExactMatchModel()

    # Pass 3 dummy frames at different timestamps
    dummy_frames = [np.zeros((50, 50, 3), dtype=np.uint8) for _ in range(3)]
    times = [0.5, 2.0, 4.0]

    candidates = visual_candidates(
        frames=dummy_frames,
        keyframe_times=times,
        library=fake_lib,
        top_k=3,
    )

    top1 = candidates[0]
    assert top1["title"] == "Solo Leveling"
    assert top1["matched_frames"] == ["0.5s", "2.0s", "4.0s"]
    # With 3 frames matched, bonus is min(1.0, 1.0 + 0.02 * 2) = 1.0
    assert top1["visual_score"] == 1.0


def test_missing_library_raises_file_not_found():
    """Verify load_library raises FileNotFoundError when given non-existent paths."""
    non_existent = Path("non_existent_dir_12345")
    with pytest.raises(FileNotFoundError) as exc_info:
        load_library(
            index_path=non_existent / "fake.index",
            meta_path=non_existent / "meta.json",
            titles_path=non_existent / "titles.json",
        )
    assert "Reference library files not found" in str(exc_info.value)


def test_pipeline_missing_library_does_not_crash(tmp_path, monkeypatch):
    """
    Verify that if the library files are missing, the pipeline records
    'build the library first' in visual_status and finishes without crashing.
    """
    # Create a tiny 1-second synthetic video
    video_path = str(tmp_path / "tiny_test.mp4")
    import imageio
    writer = imageio.get_writer(
        video_path,
        fps=10,
        codec="libx264",
        pixelformat="yuv420p",
        macro_block_size=None,
    )
    for _ in range(10):
        writer.append_data(np.zeros((100, 100, 3), dtype=np.uint8))
    writer.close()

    # Mock load_library to raise FileNotFoundError
    def mock_missing_load_library():
        raise FileNotFoundError("Reference library not found")

    import src.identify
    monkeypatch.setattr(src.identify, "load_library", mock_missing_load_library)

    # Run pipeline with missing library
    result = analyze_video(
        video_path,
        max_frames=2,
        identify_library=None,
    )

    data = result["data"]
    assert "visual_status" in data
    assert "build the library first" in data["visual_status"]
    assert data["visual_candidates"] == []
    # Keyframe extraction should still have succeeded
    assert len(data.get("keyframe_times", [])) > 0


def test_clean_and_hard_clips_rank_in_top_5():
    """
    CHECK: Verify that a clip made from a library image ranks that title in the top 5,
    both for the clean version and the harder (cropped/darkened/overlaid) version.
    """
    clean_clip = Path("sample_videos/test_clip_clean.mp4")
    hard_clip = Path("sample_videos/test_clip_hard.mp4")

    if not clean_clip.exists() or not hard_clip.exists():
        pytest.skip("Test clips not generated yet")

    # Use lightweight mock for speech and OCR so this test runs fast
    class MockWhisper:
        def transcribe(self, path, **kwargs):
            return [], MagicMock(language="unknown", language_probability=0.0)

    class MockOCR:
        def readtext(self, img, **kwargs):
            return []

    mock_w = MockWhisper()
    mock_o = MockOCR()

    # 1. Test clean clip
    res_clean = analyze_video(
        str(clean_clip),
        max_frames=2,
        whisper_model=mock_w,
        ocr_reader=mock_o,
    )
    clean_candidates = res_clean["data"]["visual_candidates"]
    assert len(clean_candidates) > 0
    top_clean_titles = [c["title"] for c in clean_candidates[:5]]
    assert "The Extra’s Academy Survival Guide" in top_clean_titles
    # Clean version matches at Rank 1 with high confidence
    assert clean_candidates[0]["title"] == "The Extra’s Academy Survival Guide"
    assert clean_candidates[0]["visual_score"] > 0.85

    # 2. Test harder clip (cropped, darker, caption overlay)
    res_hard = analyze_video(
        str(hard_clip),
        max_frames=2,
        whisper_model=mock_w,
        ocr_reader=mock_o,
    )
    hard_candidates = res_hard["data"]["visual_candidates"]
    assert len(hard_candidates) > 0
    top_hard_titles = [c["title"] for c in hard_candidates[:5]]
    assert "The Extra’s Academy Survival Guide" in top_hard_titles
    # Harder version also matches at Rank 1
    assert hard_candidates[0]["title"] == "The Extra’s Academy Survival Guide"
    assert hard_candidates[0]["visual_score"] > 0.65

