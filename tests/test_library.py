"""
tests/test_library.py
Unit tests for the reference library and FAISS similarity search index.
"""

import json
from pathlib import Path
import numpy as np
import pytest
import faiss

from src.config import (
    LIBRARY_DIR,
    LIBRARY_IMAGES_DIR,
    LIBRARY_TITLES_FILE,
    LIBRARY_INDEX_FILE,
    LIBRARY_IMAGE_META_FILE,
)


def test_library_artifacts_exist():
    """Verify that all library artifacts are present and well-formed."""
    assert LIBRARY_DIR.exists(), f"Library directory missing: {LIBRARY_DIR}"
    assert LIBRARY_IMAGES_DIR.exists(), f"Images directory missing: {LIBRARY_IMAGES_DIR}"
    assert LIBRARY_TITLES_FILE.exists(), f"Titles file missing: {LIBRARY_TITLES_FILE}"
    assert LIBRARY_INDEX_FILE.exists(), f"FAISS index file missing: {LIBRARY_INDEX_FILE}"
    assert LIBRARY_IMAGE_META_FILE.exists(), f"Image metadata missing: {LIBRARY_IMAGE_META_FILE}"

    with open(LIBRARY_TITLES_FILE, "r", encoding="utf-8") as f:
        titles = json.load(f)
    assert len(titles) > 0, "titles.json is empty"

    with open(LIBRARY_IMAGE_META_FILE, "r", encoding="utf-8") as f:
        meta = json.load(f)
    assert len(meta) > 0, "image_meta.json is empty"

    index = faiss.read_index(str(LIBRARY_INDEX_FILE))
    assert index.ntotal == len(meta), "FAISS vector count doesn't match metadata count"
    assert index.d == 512, f"Expected 512-dim index, got {index.d}"


def test_library_self_search_rank_1_synthetic_vector():
    """
    Test FAISS index search using the index's own stored vector reconstruction.
    Verifies that querying with an indexed vector returns the identical row at rank 1.
    """
    index = faiss.read_index(str(LIBRARY_INDEX_FILE))
    assert index.ntotal > 0

    with open(LIBRARY_IMAGE_META_FILE, "r", encoding="utf-8") as f:
        meta = json.load(f)

    with open(LIBRARY_TITLES_FILE, "r", encoding="utf-8") as f:
        titles = {t["id"]: t for t in json.load(f)}

    # Test top, middle, and bottom vectors
    test_rows = [0, index.ntotal // 2, index.ntotal - 1]

    for row_id in test_rows:
        # Reconstruct stored vector
        vec = index.reconstruct(row_id).reshape(1, -1)
        scores, indices = index.search(vec, 1)

        matched_row = int(indices[0][0])
        score = float(scores[0][0])

        assert matched_row == row_id, f"Expected row {row_id}, got {matched_row}"
        assert score >= 0.999, f"Expected near 1.0 cosine similarity, got {score}"

        # Verify title ID matches
        expected_title_id = meta[row_id]["title_id"]
        matched_title_id = meta[matched_row]["title_id"]
        assert matched_title_id == expected_title_id
        assert expected_title_id in titles
