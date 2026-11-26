"""
scripts/check_library_search.py
Verification script to check the reference library index.
Validates:
1. data/library artifacts exist (images, titles.json, images.index, image_meta.json)
2. Loads OpenCLIP and the FAISS index
3. Searches the index with multiple test images from the library
4. Asserts that each image returns its own title at rank 1 with cosine similarity >= 0.99
"""

import sys
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
import faiss
import open_clip

# Add project root to sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.config import (
    CLIP_MODEL_NAME,
    CLIP_PRETRAINED_TAG,
    LIBRARY_DIR,
    LIBRARY_IMAGES_DIR,
    LIBRARY_TITLES_FILE,
    LIBRARY_INDEX_FILE,
    LIBRARY_IMAGE_META_FILE,
)


def verify_library():
    print("=" * 65)
    print("      CHECK: REFERENCE LIBRARY & FAISS SELF-SEARCH RANKING")
    print("=" * 65)

    # 1. Check artifact existence
    assert LIBRARY_DIR.exists(), f"Missing directory: {LIBRARY_DIR}"
    assert LIBRARY_IMAGES_DIR.exists(), f"Missing images directory: {LIBRARY_IMAGES_DIR}"
    assert LIBRARY_TITLES_FILE.exists(), f"Missing titles file: {LIBRARY_TITLES_FILE}"
    assert LIBRARY_INDEX_FILE.exists(), f"Missing FAISS index: {LIBRARY_INDEX_FILE}"
    assert LIBRARY_IMAGE_META_FILE.exists(), f"Missing image meta: {LIBRARY_IMAGE_META_FILE}"

    # Load titles and metadata
    with open(LIBRARY_TITLES_FILE, "r", encoding="utf-8") as f:
        titles_list = json.load(f)
    titles_by_id = {t["id"]: t for t in titles_list}

    with open(LIBRARY_IMAGE_META_FILE, "r", encoding="utf-8") as f:
        meta_list = json.load(f)

    index = faiss.read_index(str(LIBRARY_INDEX_FILE))
    image_count = len(list(LIBRARY_IMAGES_DIR.glob("*.*")))

    print(f"\n[1] Artifact Verification:")
    print(f"  - Images directory : {LIBRARY_IMAGES_DIR} ({image_count} files)")
    print(f"  - titles.json      : {len(titles_list)} titles recorded")
    print(f"  - image_meta.json  : {len(meta_list)} image entries mapped")
    print(f"  - images.index     : {index.ntotal} vectors indexed ({index.d}-dimensional)")

    assert len(titles_list) > 0, "titles.json is empty!"
    assert index.ntotal > 0, "FAISS index has 0 vectors!"
    assert len(meta_list) == index.ntotal, "Metadata count mismatch with FAISS index!"

    # 2. Load OpenCLIP model
    print(f"\n[2] Loading OpenCLIP ({CLIP_MODEL_NAME}, {CLIP_PRETRAINED_TAG})...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _, preprocess = open_clip.create_model_and_transforms(
        CLIP_MODEL_NAME, pretrained=CLIP_PRETRAINED_TAG
    )
    model.to(device)
    model.eval()

    # 3. Test self-search on sample entries across categories (first, middle, later)
    # Pick sample indices
    test_indices = [
        0,  # Movie
        min(150, len(meta_list) - 1),  # TV / Anime
        min(400, len(meta_list) - 1),  # Anime / Manhwa
        len(meta_list) - 1,  # Last entry
    ]
    # Remove duplicate indices if library is small
    test_indices = sorted(list(set(test_indices)))

    print(f"\n[3] Testing Index Self-Search on {len(test_indices)} Sample Images:")
    all_passed = True

    for rank_idx, idx in enumerate(test_indices, start=1):
        sample = meta_list[idx]
        title_id = sample["title_id"]
        img_rel = sample["image_file"]
        expected_title_info = titles_by_id.get(title_id, {})
        expected_title = expected_title_info.get("title", "Unknown")
        expected_type = expected_title_info.get("type", "unknown")

        img_path = ROOT_DIR / img_rel
        assert img_path.exists(), f"Image file not found: {img_path}"

        # Preprocess and encode image
        with Image.open(img_path) as pil_img:
            img_tensor = preprocess(pil_img.convert("RGB")).unsqueeze(0).to(device)

        with torch.no_grad():
            emb = model.encode_image(img_tensor)
            # L2 normalize
            emb = emb / emb.norm(dim=-1, keepdim=True)
            emb_np = emb.cpu().numpy().astype(np.float32)

        # Search top-3 in FAISS index
        scores, match_indices = index.search(emb_np, 3)

        top1_idx = match_indices[0][0]
        top1_score = float(scores[0][0])
        top1_meta = meta_list[top1_idx]
        top1_title_id = top1_meta["title_id"]
        top1_title = titles_by_id[top1_title_id]["title"]

        is_match = (top1_title_id == title_id)
        is_high_sim = (top1_score >= 0.99)
        passed = is_match and is_high_sim

        print(f"\n  Sample #{rank_idx} (Index {idx}):")
        print(f"    Input Image   : {img_rel}")
        print(f"    Expected Title: '{expected_title}' [{expected_type}] (ID: {title_id})")
        print(f"    Rank 1 Result : '{top1_title}' (Score: {top1_score:.4f}, Vector #{top1_idx})")
        print(f"    Status        : {'[PASSED] Exact Rank 1 Match' if passed else '[FAILED]'}")

        if not passed:
            all_passed = False

    print("\n" + "=" * 65)
    if all_passed:
        print("RESULT: ALL SELF-SEARCH CHECKS PASSED (Rank 1 Match Guaranteed)")
    else:
        print("RESULT: ONE OR MORE CHECKS FAILED")
    print("=" * 65)

    return all_passed


if __name__ == "__main__":
    success = verify_library()
    sys.exit(0 if success else 1)
