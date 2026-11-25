"""
scripts/build_library.py
Build a reference library of known titles (movies, TV shows, anime, manhwa),
download their posters and stills, compute OpenCLIP image embeddings,
and store a FAISS similarity search index for entity recognition.

Usage:
    python scripts/build_library.py --limit 20
    python scripts/build_library.py --movies 150 --tv 50 --anime 150 --manhwa 100 --images-per-title 5
"""

import os
import re
import sys
import time
import json
import argparse
from pathlib import Path
from typing import List, Dict, Any, Optional

import requests
from dotenv import load_dotenv
from PIL import Image
import numpy as np
import torch
import faiss
from tqdm import tqdm

# Ensure src module is importable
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

# Load secrets (.env)
load_dotenv(ROOT_DIR / ".env")

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}


# ── TMDB Ingestion (Movies & TV) ─────────────────────────────────────────────

def get_tmdb_session():
    session = requests.Session()
    session.headers.update(HEADERS)
    return session


def fetch_tmdb_titles(
    media_type: str, count: int, tmdb_key: str, images_per_title: int
) -> List[Dict[str, Any]]:
    """
    Fetch popular movies or TV shows from TMDB with posters and backdrops.
    Uses api.tmdb.org (CloudFront) as primary with automatic fallback.
    """
    session = get_tmdb_session()
    base_urls = ["https://api.tmdb.org/3", "https://api.themoviedb.org/3"]
    results = []
    page = 1

    print(f"Fetching {count} {media_type} titles from TMDB...")
    pbar = tqdm(total=count, desc=f"TMDB {media_type.upper()}")

    while len(results) < count:
        items = None
        for base in base_urls:
            url = f"{base}/{media_type}/popular"
            try:
                resp = session.get(
                    url,
                    params={"api_key": tmdb_key, "page": page},
                    timeout=10,
                )
                if resp.status_code == 200:
                    items = resp.json().get("results", [])
                    break
                elif resp.status_code == 429:
                    time.sleep(1.0)
            except requests.RequestException:
                continue

        if not items:
            break

        for item in items:
            if len(results) >= count:
                break

            item_id = item.get("id")
            title = item.get("title") if media_type == "movie" else item.get("name")
            original_title = (
                item.get("original_title")
                if media_type == "movie"
                else item.get("original_name")
            )
            date_str = (
                item.get("release_date")
                if media_type == "movie"
                else item.get("first_air_date")
            )
            year = date_str[:4] if date_str and len(date_str) >= 4 else ""
            overview = item.get("overview", "")
            web_url = f"https://www.themoviedb.org/{media_type}/{item_id}"

            alt_titles = []
            if original_title and original_title != title:
                alt_titles.append(original_title)

            # Collect image URLs (poster + backdrops)
            image_urls = []
            poster_path = item.get("poster_path")
            if poster_path:
                image_urls.append(f"https://image.tmdb.org/t/p/w780{poster_path}")

            # Fetch extra backdrops/posters from images endpoint
            if len(image_urls) < images_per_title:
                for base in base_urls:
                    img_url = f"{base}/{media_type}/{item_id}/images"
                    try:
                        img_resp = session.get(
                            img_url,
                            params={"api_key": tmdb_key},
                            timeout=8,
                        )
                        if img_resp.status_code == 200:
                            img_data = img_resp.json()
                            backdrops = img_data.get("backdrops", [])
                            for b in backdrops:
                                fp = b.get("file_path")
                                if fp:
                                    image_urls.append(
                                        f"https://image.tmdb.org/t/p/w780{fp}"
                                    )
                                if len(image_urls) >= images_per_title:
                                    break
                            break
                    except requests.RequestException:
                        continue

            results.append(
                {
                    "id": f"tmdb_{media_type}_{item_id}",
                    "source": "tmdb",
                    "type": media_type,
                    "title": title,
                    "alt_titles": alt_titles,
                    "year": year,
                    "overview": overview,
                    "url": web_url,
                    "wikipedia_url": "",
                    "raw_image_urls": image_urls[:images_per_title],
                    "image_files": [],
                }
            )
            pbar.update(1)

        page += 1
        time.sleep(0.1)

    pbar.close()
    return results


# ── Jikan & AniList Ingestion (Anime & Manhwa) ───────────────────────────────

def fetch_jikan_titles(
    category: str, count: int, images_per_title: int
) -> Optional[List[Dict[str, Any]]]:
    """
    Attempt to fetch Anime or Manhwa from Jikan (MAL API).
    Complies with rate limit (~3 req/sec) and handles 429 retries.
    Returns None if Jikan is unreachable so caller can fallback seamlessly.
    """
    session = requests.Session()
    session.headers.update(HEADERS)
    results = []
    page = 1

    endpoint = (
        "https://api.jikan.moe/v4/top/anime"
        if category == "anime"
        else "https://api.jikan.moe/v4/top/manga?type=manhwa"
    )

    print(f"Connecting to Jikan for {category}...")
    try:
        # Initial quick probe
        probe = session.get(endpoint, params={"limit": 1}, timeout=5)
        if probe.status_code not in (200, 429):
            return None
    except requests.RequestException:
        return None

    pbar = tqdm(total=count, desc=f"Jikan {category.upper()}")
    while len(results) < count:
        params = {"page": page}
        try:
            resp = session.get(endpoint, params=params, timeout=10)
            if resp.status_code == 429:
                time.sleep(2.0)
                continue
            if resp.status_code != 200:
                break
            data = resp.json().get("data", [])
            if not data:
                break

            for item in data:
                if len(results) >= count:
                    break

                item_id = item.get("mal_id")
                title = item.get("title")
                title_english = item.get("title_english")
                title_japanese = item.get("title_japanese")
                alt_titles = []
                for t in [title_english, title_japanese]:
                    if t and t != title and t not in alt_titles:
                        alt_titles.append(t)

                year = str(item.get("year", "")) if category == "anime" else ""
                if not year:
                    published = item.get("published", {}).get("prop", {}).get("from", {})
                    year = str(published.get("year", "")) if published else ""

                overview = item.get("synopsis", "") or ""
                url = item.get("url", "")

                # Images
                image_urls = []
                images_obj = item.get("images", {})
                jpg_obj = images_obj.get("jpg", {})
                main_img = jpg_obj.get("large_image_url") or jpg_obj.get("image_url")
                if main_img:
                    image_urls.append(main_img)

                results.append(
                    {
                        "id": f"mal_{category}_{item_id}",
                        "source": "mal",
                        "type": category,
                        "title": title,
                        "alt_titles": alt_titles,
                        "year": year,
                        "overview": overview,
                        "url": url,
                        "wikipedia_url": "",
                        "raw_image_urls": image_urls[:images_per_title],
                        "image_files": [],
                    }
                )
                pbar.update(1)

            page += 1
            time.sleep(0.35)  # Stay within ~3 requests per second
        except requests.RequestException:
            break

    pbar.close()
    return results if results else None


def fetch_anilist_titles(
    category: str, count: int, images_per_title: int
) -> List[Dict[str, Any]]:
    """
    AniList GraphQL fallback for Anime and Manhwa when Jikan is blocked or unreachable.
    Fast, reliable, and provides high-res covers and banner images.
    """
    session = requests.Session()
    session.headers.update(HEADERS)
    results = []
    page = 1

    print(f"Fetching {count} {category} titles from AniList...")
    pbar = tqdm(total=count, desc=f"AniList {category.upper()}")

    while len(results) < count:
        per_page = min(50, count - len(results))
        if category == "anime":
            query = """
            query ($page: Int, $perPage: Int) {
              Page(page: $page, perPage: $perPage) {
                media(sort: POPULARITY_DESC, type: ANIME) {
                  id
                  title { romaji english native }
                  startDate { year }
                  description(asHtml: false)
                  siteUrl
                  coverImage { extraLarge large }
                  bannerImage
                }
              }
            }
            """
            variables = {"page": page, "perPage": per_page}
        else:
            query = """
            query ($page: Int, $perPage: Int) {
              Page(page: $page, perPage: $perPage) {
                media(sort: POPULARITY_DESC, type: MANGA, countryOfOrigin: "KR") {
                  id
                  title { romaji english native }
                  startDate { year }
                  description(asHtml: false)
                  siteUrl
                  coverImage { extraLarge large }
                  bannerImage
                }
              }
            }
            """
            variables = {"page": page, "perPage": per_page}

        try:
            resp = session.post(
                "https://graphql.anilist.co",
                json={"query": query, "variables": variables},
                timeout=12,
            )
            if resp.status_code == 429:
                time.sleep(2.0)
                continue
            if resp.status_code != 200:
                break

            data = resp.json().get("data", {}).get("Page", {}).get("media", [])
            if not data:
                break

            for item in data:
                if len(results) >= count:
                    break

                item_id = item.get("id")
                t_obj = item.get("title", {})
                title = t_obj.get("english") or t_obj.get("romaji") or t_obj.get("native")
                alt_titles = []
                for candidate in [t_obj.get("romaji"), t_obj.get("native"), t_obj.get("english")]:
                    if candidate and candidate != title and candidate not in alt_titles:
                        alt_titles.append(candidate)

                year_val = item.get("startDate", {}).get("year")
                year = str(year_val) if year_val else ""
                overview = item.get("description", "") or ""
                # Strip HTML tags from description if any remain
                overview = re.sub(r"<[^>]+>", "", overview)
                site_url = item.get("siteUrl", "")

                # Collect high-res images
                image_urls = []
                cov = item.get("coverImage", {})
                if cov.get("extraLarge"):
                    image_urls.append(cov["extraLarge"])
                elif cov.get("large"):
                    image_urls.append(cov["large"])

                if item.get("bannerImage") and len(image_urls) < images_per_title:
                    image_urls.append(item["bannerImage"])

                results.append(
                    {
                        "id": f"anilist_{category}_{item_id}",
                        "source": "anilist",
                        "type": category,
                        "title": title,
                        "alt_titles": alt_titles,
                        "year": year,
                        "overview": overview,
                        "url": site_url,
                        "wikipedia_url": "",
                        "raw_image_urls": image_urls[:images_per_title],
                        "image_files": [],
                    }
                )
                pbar.update(1)

            page += 1
            time.sleep(0.3)
        except requests.RequestException:
            break

    pbar.close()
    return results


def fetch_anime_and_manhwa(
    category: str, count: int, images_per_title: int
) -> List[Dict[str, Any]]:
    """Tries Jikan first; if unreachable, falls back to AniList."""
    items = fetch_jikan_titles(category, count, images_per_title)
    if items and len(items) >= count:
        return items
    # Fallback to AniList
    print(f"Jikan was unreachable or timed out for {category}; switching to AniList.")
    return fetch_anilist_titles(category, count, images_per_title)


# ── Image Downloader ─────────────────────────────────────────────────────────

def download_library_images(titles: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Download image files to data/library/images/.
    Skips existing files so the script is safely resumable.
    """
    LIBRARY_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update(HEADERS)

    total_images = sum(len(t.get("raw_image_urls", [])) for t in titles)
    print(f"Downloading up to {total_images} images to {LIBRARY_IMAGES_DIR}...")
    pbar = tqdm(total=total_images, desc="Downloading Images")

    for title_item in titles:
        title_id = title_item["id"]
        safe_id = re.sub(r"[^\w\-]", "_", title_id)
        saved_files = []

        for idx, img_url in enumerate(title_item.get("raw_image_urls", [])):
            ext = ".jpg"
            if ".png" in img_url.lower():
                ext = ".png"
            elif ".webp" in img_url.lower():
                ext = ".webp"

            filename = f"{safe_id}_{idx}{ext}"
            file_path = LIBRARY_IMAGES_DIR / filename
            rel_path = f"data/library/images/{filename}"

            # Skip if already downloaded and non-empty
            if file_path.exists() and file_path.stat().st_size > 1024:
                saved_files.append(rel_path)
                pbar.update(1)
                continue

            try:
                resp = session.get(img_url, timeout=12)
                if resp.status_code == 200 and len(resp.content) > 1024:
                    with open(file_path, "wb") as f:
                        f.write(resp.content)
                    saved_files.append(rel_path)
            except requests.RequestException:
                pass

            pbar.update(1)

        title_item["image_files"] = saved_files

    pbar.close()
    return titles


# ── OpenCLIP Embedding & FAISS Indexing ──────────────────────────────────────

def compute_embeddings_and_build_index(
    titles: List[Dict[str, Any]], batch_size: int = 32
):
    """
    Loads OpenCLIP ViT-B-32, computes L2-normalized embeddings in batches,
    and saves a FAISS Inner-Product index and image_meta.json.
    """
    import open_clip

    # Collect all valid image paths and their corresponding title IDs
    image_entries = []
    for t in titles:
        t_id = t["id"]
        for img_rel in t.get("image_files", []):
            img_path = ROOT_DIR / img_rel
            if img_path.exists() and img_path.stat().st_size > 0:
                image_entries.append({"title_id": t_id, "image_file": img_rel, "path": img_path})

    if not image_entries:
        print("Warning: No images downloaded; cannot build FAISS index.")
        return 0, 0.0

    print(f"\nComputing OpenCLIP embeddings for {len(image_entries)} images...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"OpenCLIP: Model={CLIP_MODEL_NAME}, Pretrained={CLIP_PRETRAINED_TAG}, Device={device}")

    model, _, preprocess = open_clip.create_model_and_transforms(
        CLIP_MODEL_NAME, pretrained=CLIP_PRETRAINED_TAG
    )
    model.to(device)
    model.eval()

    all_embeddings = []
    valid_meta = []

    pbar = tqdm(total=len(image_entries), desc="Encoding Images")
    for i in range(0, len(image_entries), batch_size):
        batch_slice = image_entries[i : i + batch_size]
        tensors = []
        batch_meta = []

        for entry in batch_slice:
            try:
                with Image.open(entry["path"]) as img:
                    img_rgb = img.convert("RGB")
                    tensor = preprocess(img_rgb)
                    tensors.append(tensor)
                    batch_meta.append({"title_id": entry["title_id"], "image_file": entry["image_file"]})
            except Exception as e:
                # Corrupt or unreadable image; skip
                continue

        if not tensors:
            pbar.update(len(batch_slice))
            continue

        batch_tensor = torch.stack(tensors).to(device)
        with torch.no_grad():
            emb = model.encode_image(batch_tensor)
            # L2 normalize
            emb = emb / emb.norm(dim=-1, keepdim=True)
            emb_np = emb.cpu().numpy().astype(np.float32)

        all_embeddings.append(emb_np)
        valid_meta.extend(batch_meta)
        pbar.update(len(batch_slice))

    pbar.close()

    if not all_embeddings:
        print("No embeddings generated.")
        return 0, 0.0

    full_matrix = np.vstack(all_embeddings)
    dim = full_matrix.shape[1]

    # Build FAISS IndexFlatIP (Inner Product = Cosine Similarity for L2-normalized vectors)
    index = faiss.IndexFlatIP(dim)
    index.add(full_matrix)

    # Save index
    LIBRARY_DIR.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(LIBRARY_INDEX_FILE))

    # Save image_meta.json
    with open(LIBRARY_IMAGE_META_FILE, "w", encoding="utf-8") as f:
        json.dump(valid_meta, f, indent=2, ensure_ascii=False)

    index_size_mb = LIBRARY_INDEX_FILE.stat().st_size / (1024 * 1024)
    return index.ntotal, index_size_mb


# ── Main Orchestrator ────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Build Reference Title & Poster/Still Library")
    parser.add_argument("--movies", type=int, default=150, help="Number of movies from TMDB")
    parser.add_argument("--tv", type=int, default=50, help="Number of TV shows from TMDB")
    parser.add_argument("--anime", type=int, default=150, help="Number of anime from Jikan/AniList")
    parser.add_argument("--manhwa", type=int, default=100, help="Number of manhwa from Jikan/AniList")
    parser.add_argument("--images-per-title", type=int, default=5, help="Max images per title")
    parser.add_argument("--limit", type=int, default=None, help="Quick test: total titles limit")
    parser.add_argument("--batch-size", type=int, default=32, help="OpenCLIP batch size")
    args = parser.parse_args()

    start_time = time.time()

    # Calculate counts per category
    if args.limit is not None and args.limit > 0:
        total_orig = args.movies + args.tv + args.anime + args.manhwa
        n_movies = max(1, round(args.limit * (args.movies / total_orig)))
        n_tv = max(1, round(args.limit * (args.tv / total_orig)))
        n_anime = max(1, round(args.limit * (args.anime / total_orig)))
        n_manhwa = max(1, args.limit - (n_movies + n_tv + n_anime))
    else:
        n_movies = args.movies
        n_tv = args.tv
        n_anime = args.anime
        n_manhwa = args.manhwa

    print("\n" + "=" * 60)
    print("         REEL INFO ASSISTANT - REFERENCE LIBRARY BUILDER")
    print("=" * 60)
    print(f"Target counts: Movies={n_movies}, TV={n_tv}, Anime={n_anime}, Manhwa={n_manhwa}")
    print(f"Images per title: {args.images_per_title}")
    if args.limit:
        print(f"Running in QUICK TEST mode (--limit {args.limit})")
    print("=" * 60 + "\n")

    # Check TMDB Key
    tmdb_key = os.getenv("TMDB_API_KEY")
    if not tmdb_key:
        print("ERROR: TMDB_API_KEY not found in .env! Please add it before running.")
        sys.exit(1)

    all_titles = []

    # 1. TMDB Movies & TV
    movies = fetch_tmdb_titles("movie", n_movies, tmdb_key, args.images_per_title)
    tv_shows = fetch_tmdb_titles("tv", n_tv, tmdb_key, args.images_per_title)
    all_titles.extend(movies)
    all_titles.extend(tv_shows)

    # 2. Anime & Manhwa
    anime = fetch_anime_and_manhwa("anime", n_anime, args.images_per_title)
    manhwa = fetch_anime_and_manhwa("manhwa", n_manhwa, args.images_per_title)
    all_titles.extend(anime)
    all_titles.extend(manhwa)

    # 3. Download Images
    all_titles = download_library_images(all_titles)

    # 4. Save titles.json (remove raw_image_urls temporary field)
    LIBRARY_DIR.mkdir(parents=True, exist_ok=True)
    clean_titles = []
    for t in all_titles:
        item = {k: v for k, v in t.items() if k != "raw_image_urls"}
        clean_titles.append(item)

    with open(LIBRARY_TITLES_FILE, "w", encoding="utf-8") as f:
        json.dump(clean_titles, f, indent=2, ensure_ascii=False)
    print(f"\nSaved metadata for {len(clean_titles)} titles to {LIBRARY_TITLES_FILE}")

    # 5. Compute OpenCLIP embeddings & Build FAISS Index
    n_vectors, index_size_mb = compute_embeddings_and_build_index(
        all_titles, batch_size=args.batch_size
    )

    elapsed_sec = time.time() - start_time
    elapsed_min = elapsed_sec / 60.0

    # 6. Final Summary
    total_imgs = sum(len(t.get("image_files", [])) for t in all_titles)
    print("\n" + "=" * 60)
    print("                   LIBRARY BUILD SUMMARY")
    print("=" * 60)
    print(f"Titles collected : {len(all_titles)} total")
    print(f"  - Movies       : {len(movies)}")
    print(f"  - TV Shows     : {len(tv_shows)}")
    print(f"  - Anime        : {len(anime)}")
    print(f"  - Manhwa       : {len(manhwa)}")
    print(f"Images indexed   : {total_imgs} images ({n_vectors} embedded)")
    print(f"FAISS index size : {index_size_mb:.2f} MB ({n_vectors} vectors, 512-dim)")
    print(f"Total time       : {elapsed_min:.2f} minutes ({elapsed_sec:.1f} seconds)")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
