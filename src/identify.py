"""
src/identify.py
Multimodal identification module: combines visual keyframe matching (OpenCLIP + FAISS)
and text clue matching (OCR + transcript fuzzy matching and external searches)
into a unified 'What is this?' result.
"""

import json
import os
import re
import time
import urllib.parse
from pathlib import Path
from typing import List, Dict, Any, Optional

import cv2
import numpy as np
import requests
import torch
from PIL import Image
import faiss
from rapidfuzz import fuzz

from src.config import (
    CLIP_MODEL_NAME,
    CLIP_PRETRAINED_TAG,
    LIBRARY_INDEX_FILE,
    LIBRARY_IMAGE_META_FILE,
    LIBRARY_TITLES_FILE,
    CACHE_DIR,
    SEARCH_CACHE_FILE,
    VISUAL_WEIGHT,
    TEXT_WEIGHT,
    MULTIMODAL_BONUS,
    CONFIDENCE_THRESHOLD_HIGH,
    CONFIDENCE_THRESHOLD_MEDIUM,
    CONFIDENCE_THRESHOLD_LOW,
    CONTENT_TYPES,
    CONTENT_TYPE_PROMPTS,
    CONTENT_TYPE_KEYWORDS,
    CONTENT_TYPE_WEIGHTS,
)

# Global module cache so repeated calls avoid reloading weights
_CACHED_LIBRARY: Optional[Dict[str, Any]] = None


# ── Step 1: Reference Library Loader & Visual Embedder ──────────────────────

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

    frame_embeddings = embed_frames(frames, model, preprocess, device)

    search_k = min(30, index.ntotal)
    if search_k <= 0:
        return []

    title_frame_scores: Dict[str, Dict[int, float]] = {}

    for frame_idx in range(n_frames):
        q_vec = frame_embeddings[frame_idx : frame_idx + 1]
        scores, match_indices = index.search(q_vec, search_k)

        for rank in range(search_k):
            hit_row = match_indices[0][rank]
            if hit_row < 0 or hit_row >= len(meta):
                continue
            sim_score = float(scores[0][rank])

            if sim_score < 0.20:
                continue

            hit_meta = meta[hit_row]
            title_id = hit_meta["title_id"]

            if title_id not in title_frame_scores:
                title_frame_scores[title_id] = {}

            current_max = title_frame_scores[title_id].get(frame_idx, 0.0)
            if sim_score > current_max:
                title_frame_scores[title_id][frame_idx] = sim_score

    candidates = []
    for title_id, frame_scores in title_frame_scores.items():
        matched_frame_indices = sorted(frame_scores.keys())
        n_matched = len(matched_frame_indices)

        scores_list = [frame_scores[idx] for idx in matched_frame_indices]
        mean_sim = float(np.mean(scores_list))

        multiframe_bonus = 0.02 * (n_matched - 1) if n_matched > 1 else 0.0
        final_score = round(min(1.0, mean_sim + multiframe_bonus), 4)

        matched_time_labels = [f"{times[idx]:.1f}s" for idx in matched_frame_indices]

        title_info = titles.get(title_id, {})
        image_files = title_info.get("image_files", [])
        poster = image_files[0] if image_files else ""

        candidates.append(
            {
                "title_id": title_id,
                "title": title_info.get("title", title_id),
                "type": title_info.get("type", "unknown"),
                "year": title_info.get("year", ""),
                "visual_score": final_score,
                "matched_frames": matched_time_labels,
                "url": title_info.get("url", ""),
                "wikipedia_url": title_info.get("wikipedia_url", ""),
                "overview": title_info.get("overview", ""),
                "poster": poster,
            }
        )

    candidates.sort(key=lambda c: c["visual_score"], reverse=True)
    return candidates[:top_k]


# ── Step 2: Phrase Extraction & External Search ──────────────────────────────

def _load_search_cache() -> Dict[str, Any]:
    """Load cached search results from data/cache/external_search.json."""
    if SEARCH_CACHE_FILE.exists():
        try:
            with open(SEARCH_CACHE_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def _save_search_cache(cache_data: Dict[str, Any]) -> None:
    """Save search results to local cache file."""
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        with open(SEARCH_CACHE_FILE, "w", encoding="utf-8") as f:
            json.dump(cache_data, f, indent=2, ensure_ascii=False)
    except Exception:
        pass


def extract_promising_phrases(ocr_lines: List[str], transcript: str) -> List[str]:
    """
    Extract promising entity candidates from OCR lines and speech transcript:
      - Quoted text (e.g. "Solo Leveling")
      - Hashtags (e.g. #sololeveling -> 'Solo Leveling')
      - @handles
      - Clean OCR lines
      - Capitalized sequences from transcript (e.g. 'Attack on Titan')
    """
    phrases = []
    combined_text = (transcript or "") + " " + " ".join(ocr_lines or [])

    # 1. Quoted text
    quotes = re.findall(r'["\u201c\u201d\']([^"\u201c\u201d\']{3,60})["\u201c\u201d\']', combined_text)
    for q in quotes:
        q_clean = q.strip()
        if len(q_clean) >= 3 and not q_clean.isdigit():
            phrases.append(q_clean)

    # 2. Hashtags (e.g. #sololeveling or #SoloLeveling)
    hashtags = re.findall(r'#([A-Za-z0-9_]{3,40})', combined_text)
    for tag in hashtags:
        # Split CamelCase if present (e.g., SoloLeveling -> Solo Leveling)
        split_camel = re.sub(r'([a-z])([A-Z])', r'\1 \2', tag)
        clean_tag = split_camel.replace('_', ' ').strip()
        if clean_tag and len(clean_tag) >= 3:
            phrases.append(clean_tag)
        if tag.lower() != clean_tag.lower():
            phrases.append(tag)

    # 3. Mentions / handles
    handles = re.findall(r'@([A-Za-z0-9_]{3,30})', combined_text)
    for h in handles:
        h_clean = h.replace('_', ' ').strip()
        if len(h_clean) >= 3:
            phrases.append(h_clean)

    # Common genre labels / social-media filler words that appear on reels but are
    # NOT title names.  Skip them so they don't fuzzy-match unrelated library titles.
    _NOISE_WORDS = {
        "manhwa", "manga", "anime", "webtoon", "novel", "light novel",
        "recommendation", "recommendations", "review", "reaction",
        "watch", "follow", "like", "share", "subscribe", "comment",
        "edit", "trailer", "clip", "scene", "episode", "ep",
        "top", "best", "worst", "ranked", "ranking", "list",
        "new", "latest", "update", "news", "leak",
        "fyp", "foryou", "foryoupage", "viral", "trending",
        "ost", "opening", "ending", "amv", "mmd",
        "credit", "credits", "source", "repost",
        "english", "sub", "dub", "dubbed", "subtitles",
        "chapter", "volume", "vol",
    }

    # 4. OCR lines (often clean title names or captions)
    for line in ocr_lines or []:
        line_clean = re.sub(r'[^\w\s\':-]', ' ', line).strip()
        if len(line_clean) >= 3 and not line_clean.isdigit():
            # Skip if the entire line is a known noise/genre word
            if line_clean.lower().strip() not in _NOISE_WORDS:
                phrases.append(line_clean)

    # 5. Capitalized phrases from transcript (supporting lowercase connective words like 'no', 'of', 'on', 'the')
    if transcript:
        cap_matches = re.findall(r'\b[A-Z][a-zA-Z0-9]*(?:\s+(?:(?:no|of|on|the|in|and|to|de|da)\s+)?[A-Z][a-zA-Z0-9]*)*\b', transcript)
        for m in cap_matches:
            m_clean = m.strip()
            if len(m_clean) >= 4 and m_clean.lower() not in {"this video", "welcome to", "thank you", "hello everyone"}:
                phrases.append(m_clean)

    # Deduplicate while preserving order
    seen = set()
    unique_phrases = []
    for p in phrases:
        norm = re.sub(r'\s+', ' ', p.strip().lower())
        if norm and len(norm) >= 3 and norm not in seen:
            seen.add(norm)
            unique_phrases.append(p.strip())

    return unique_phrases


def query_wikipedia_search(query: str, timeout: float = 4.0) -> List[Dict[str, Any]]:
    """Query Wikipedia opensearch API for candidate titles."""
    headers = {"User-Agent": "ReelInfoApp/1.0 (academic-project; https://github.com/)"}
    url = f"https://en.wikipedia.org/w/api.php?action=opensearch&search={urllib.parse.quote(query)}&limit=3&namespace=0&format=json"
    results = []
    try:
        resp = requests.get(url, headers=headers, timeout=timeout)
        if resp.status_code == 200:
            data = resp.json()
            if len(data) >= 4:
                titles = data[1]
                overviews = data[2]
                urls = data[3]
                for t, ov, u in zip(titles, overviews, urls):
                    if "disambiguation" in t.lower() or "list of" in t.lower():
                        continue
                    results.append({
                        "title": t,
                        "type": "reference",
                        "year": "",
                        "overview": ov,
                        "url": u,
                        "wikipedia_url": u,
                        "source": "wikipedia",
                    })
    except Exception:
        pass
    return results


def query_tmdb_search(query: str, api_key: Optional[str] = None, timeout: float = 4.0) -> List[Dict[str, Any]]:
    """Query TMDB multi-search endpoint (CloudFront api.tmdb.org) for movies/TV."""
    key = api_key or os.getenv("TMDB_API_KEY", "")
    if not key or key == "your_tmdb_api_key_here":
        return []

    url = f"https://api.tmdb.org/3/search/multi?api_key={key}&query={urllib.parse.quote(query)}&include_adult=false"
    results = []
    try:
        resp = requests.get(url, timeout=timeout)
        if resp.status_code == 200:
            data = resp.json()
            for item in data.get("results", [])[:3]:
                media_type = item.get("media_type")
                if media_type not in ("movie", "tv"):
                    continue
                name = item.get("title") or item.get("name")
                date_str = item.get("release_date") or item.get("first_air_date") or ""
                year = date_str[:4] if date_str else ""
                item_id = item.get("id")
                poster_path = item.get("poster_path")
                poster_url = f"https://image.tmdb.org/t/p/w780{poster_path}" if poster_path else ""
                tmdb_url = f"https://www.themoviedb.org/{media_type}/{item_id}" if item_id else ""

                results.append({
                    "title": name,
                    "type": media_type,
                    "year": year,
                    "overview": item.get("overview", ""),
                    "url": tmdb_url,
                    "tmdb_url": tmdb_url,
                    "poster": poster_url,
                    "source": "tmdb",
                })
    except Exception:
        pass
    return results


def query_jikan_search(query: str, timeout: float = 4.0) -> List[Dict[str, Any]]:
    """Query Jikan v4 anime search with automatic fallback to AniList GraphQL."""
    results = []
    # 1. Try Jikan API
    try:
        url = f"https://api.jikan.moe/v4/anime?q={urllib.parse.quote(query)}&limit=2"
        resp = requests.get(url, timeout=timeout)
        if resp.status_code == 200:
            data = resp.json().get("data", [])
            for item in data[:2]:
                title = item.get("title")
                year = str(item.get("year") or "")
                synopsis = item.get("synopsis") or ""
                mal_url = item.get("url") or ""
                images = item.get("images", {}).get("jpg", {})
                poster = images.get("large_image_url") or images.get("image_url") or ""
                results.append({
                    "title": title,
                    "type": "anime",
                    "year": year,
                    "overview": synopsis,
                    "url": mal_url,
                    "mal_url": mal_url,
                    "poster": poster,
                    "source": "jikan",
                })
            if results:
                return results
    except Exception:
        pass

    # 2. Fallback to AniList GraphQL
    try:
        anilist_url = "https://graphql.anilist.co"
        graphql_query = """
        query ($search: String) {
          Page(page: 1, perPage: 2) {
            media(search: $search, type: ANIME) {
              id
              title { romaji english }
              startDate { year }
              description
              siteUrl
              coverImage { large }
            }
          }
        }
        """
        resp = requests.post(
            anilist_url,
            json={"query": graphql_query, "variables": {"search": query}},
            timeout=timeout,
        )
        if resp.status_code == 200:
            media_list = resp.json().get("data", {}).get("Page", {}).get("media", [])
            for m in media_list:
                t_obj = m.get("title", {})
                title = t_obj.get("english") or t_obj.get("romaji")
                year = str(m.get("startDate", {}).get("year") or "")
                desc = re.sub(r'<[^>]+>', '', m.get("description") or "")
                results.append({
                    "title": title,
                    "type": "anime",
                    "year": year,
                    "overview": desc,
                    "url": m.get("siteUrl", ""),
                    "poster": m.get("coverImage", {}).get("large", ""),
                    "source": "anilist",
                })
    except Exception:
        pass

    return results


def query_anilist_manga_search(query: str, timeout: float = 4.0) -> List[Dict[str, Any]]:
    """Query AniList GraphQL for manga, manhwa, and webtoon titles."""
    results = []
    try:
        anilist_url = "https://graphql.anilist.co"
        graphql_query = """
        query ($search: String) {
          Page(page: 1, perPage: 2) {
            media(search: $search, type: MANGA) {
              id
              title { romaji english }
              startDate { year }
              description
              siteUrl
              coverImage { large }
              countryOfOrigin
            }
          }
        }
        """
        resp = requests.post(
            anilist_url,
            json={"query": graphql_query, "variables": {"search": query}},
            timeout=timeout,
        )
        if resp.status_code == 200:
            media_list = resp.json().get("data", {}).get("Page", {}).get("media", [])
            for m in media_list:
                t_obj = m.get("title", {})
                title = t_obj.get("english") or t_obj.get("romaji")
                year = str(m.get("startDate", {}).get("year") or "")
                desc = re.sub(r'<[^>]+>', '', m.get("description") or "")
                origin = (m.get("countryOfOrigin") or "").upper()
                media_type = "manhwa" if origin == "KR" else "manga"
                results.append({
                    "title": title,
                    "type": media_type,
                    "year": year,
                    "overview": desc,
                    "url": m.get("siteUrl", ""),
                    "poster": m.get("coverImage", {}).get("large", ""),
                    "source": "anilist",
                })
    except Exception:
        pass
    return results


def query_openlibrary_search(query: str, timeout: float = 4.0) -> List[Dict[str, Any]]:
    """Query Open Library Search API for book titles."""
    headers = {"User-Agent": "ReelInfoApp/1.0 (academic-project; https://github.com/)"}
    url = f"https://openlibrary.org/search.json?q={urllib.parse.quote(query)}&limit=2"
    results = []
    try:
        resp = requests.get(url, headers=headers, timeout=timeout)
        if resp.status_code == 200:
            docs = resp.json().get("docs", [])[:2]
            for d in docs:
                title = d.get("title")
                if not title:
                    continue
                year = str(d.get("first_publish_year") or "")
                authors = ", ".join(d.get("author_name", [])[:2])
                key = d.get("key", "")
                ol_url = f"https://openlibrary.org{key}" if key else ""
                cover_id = d.get("cover_i")
                poster = f"https://covers.openlibrary.org/b/id/{cover_id}-L.jpg" if cover_id else ""
                overview = f"By {authors}." if authors else ""
                results.append({
                    "title": title,
                    "type": "book",
                    "year": year,
                    "overview": overview,
                    "url": ol_url,
                    "poster": poster,
                    "source": "openlibrary",
                })
    except Exception:
        pass
    return results


def query_google_books_search(query: str, timeout: float = 4.0) -> List[Dict[str, Any]]:
    """Query Google Books Volumes API for book titles (no key required for public search)."""
    url = f"https://www.googleapis.com/books/v1/volumes?q={urllib.parse.quote(query)}&maxResults=2"
    results = []
    try:
        resp = requests.get(url, timeout=timeout)
        if resp.status_code == 200:
            items = resp.json().get("items", [])[:2]
            for item in items:
                info = item.get("volumeInfo", {})
                title = info.get("title")
                if not title:
                    continue
                pub_date = info.get("publishedDate") or ""
                year = pub_date[:4] if pub_date else ""
                poster = (info.get("imageLinks") or {}).get("thumbnail", "")
                results.append({
                    "title": title,
                    "type": "book",
                    "year": year,
                    "overview": (info.get("description") or "")[:300],
                    "url": info.get("infoLink") or "",
                    "poster": poster,
                    "source": "google_books",
                })
    except Exception:
        pass
    return results


def query_book_quote_search(quote_line: str, timeout: float = 4.0) -> List[Dict[str, Any]]:
    """
    Search Open Library, Google Books, and Wikipedia full-text search for a
    quoted line/sentence from a book page so we can identify the book even when
    the title itself is not printed in the photo.
    """
    clean_q = re.sub(r'["\u201c\u201d]', '', (quote_line or "")).strip()[:140]
    if len(clean_q.split()) < 4:
        return []

    quoted = f'"{clean_q}"'
    results: List[Dict[str, Any]] = []
    headers = {"User-Agent": "ReelInfoApp/1.0 (academic-project; https://github.com/)"}

    # 1. Open Library full-text / quote search
    for item in query_openlibrary_search(quoted, timeout=timeout):
        item["quote_match"] = True
        results.append(item)

    # 2. Google Books exact-phrase search
    for item in query_google_books_search(quoted, timeout=timeout):
        item["quote_match"] = True
        results.append(item)

    # 3. Wikipedia full-text search (often indexes famous book opening lines / quotes)
    try:
        wiki_url = (
            "https://en.wikipedia.org/w/api.php?action=query&list=search"
            f"&srsearch={urllib.parse.quote(quoted)}&srlimit=2&format=json"
        )
        resp = requests.get(wiki_url, headers=headers, timeout=timeout)
        if resp.status_code == 200:
            hits = resp.json().get("query", {}).get("search", [])[:2]
            for h in hits:
                title = h.get("title", "")
                if not title or "disambiguation" in title.lower():
                    continue
                snippet = re.sub(r'<[^>]+>', '', h.get("snippet", ""))
                page_url = f"https://en.wikipedia.org/wiki/{urllib.parse.quote(title.replace(' ', '_'))}"
                results.append({
                    "title": title,
                    "type": "book",
                    "year": "",
                    "overview": snippet,
                    "url": page_url,
                    "wikipedia_url": page_url,
                    "source": "wikipedia_quote",
                    "quote_match": True,
                })
    except Exception:
        pass

    return results


# ── Step 3: Text Candidates Extraction ───────────────────────────────────────

def text_candidates(
    ocr_lines: List[str],
    transcript: str,
    library_titles: Optional[Dict[str, Any]] = None,
    titles_path: Optional[Path] = None,
    max_queries: int = 3,
    tmdb_api_key: Optional[str] = None,
    content_type: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Identifies candidate titles from on-screen OCR text and speech transcript.
    (a) Scans and fuzzy-matches (rapidfuzz) extracted phrases against titles and alt_titles in titles.json.
    (b) Queries external search APIs (TMDB, Jikan, Wikipedia) for promising phrases, caching results.
    Returns:
        List of dicts with title, type, year, text_score, matched_phrase, source, urls.
    """
    combined_text = (transcript or "") + " " + " ".join(ocr_lines or [])
    combined_text_lower = combined_text.lower()

    # 1. Load library titles catalog if not provided
    titles_dict = library_titles
    if titles_dict is None:
        t_file = titles_path or LIBRARY_TITLES_FILE
        if t_file.exists():
            try:
                with open(t_file, "r", encoding="utf-8") as f:
                    titles_list = json.load(f)
                titles_dict = {t["id"]: t for t in titles_list}
            except Exception:
                titles_dict = {}
        else:
            titles_dict = {}

    candidates_by_key: Dict[str, Dict[str, Any]] = {}

    # 2a. Direct scan for known library titles and alt_titles across full text
    for tid, tinfo in titles_dict.items():
        targets = [tinfo.get("title", "")] + list(tinfo.get("alt_titles", []))
        for target in targets:
            if not target or len(target.strip()) < 3:
                continue
            tgt_clean = target.strip().lower()
            pattern = r'(?:\b|^)' + re.escape(tgt_clean) + r'(?:\b|$)'
            if re.search(pattern, combined_text_lower):
                img_files = tinfo.get("image_files", [])
                poster = img_files[0] if img_files else ""
                candidates_by_key[tid] = {
                    "title_id": tid,
                    "title": tinfo.get("title", tid),
                    "type": tinfo.get("type", "unknown"),
                    "year": tinfo.get("year", ""),
                    "text_score": 1.0,
                    "matched_phrase": target,
                    "source": "library",
                    "url": tinfo.get("url", ""),
                    "wikipedia_url": tinfo.get("wikipedia_url", ""),
                    "overview": tinfo.get("overview", ""),
                    "poster": poster,
                }
                break

    # 2b. Extract phrases for fuzzy matching and external searches
    phrases = extract_promising_phrases(ocr_lines, transcript)

    for phrase in phrases:
        p_lower = phrase.lower().strip()
        if len(p_lower) < 3:
            continue

        for tid, tinfo in titles_dict.items():
            targets = [tinfo.get("title", "")] + list(tinfo.get("alt_titles", []))
            best_score = 0.0

            for target in targets:
                if not target:
                    continue
                tgt_lower = target.lower().strip()

                if p_lower == tgt_lower:
                    best_score = max(best_score, 100.0)
                    continue

                # Exact substring match bonus
                if len(tgt_lower) >= 4 and tgt_lower in p_lower:
                    best_score = max(best_score, 92.0)
                elif len(p_lower) >= 4 and p_lower in tgt_lower:
                    best_score = max(best_score, 88.0)

                score_set = fuzz.token_set_ratio(p_lower, tgt_lower)
                score_sort = fuzz.token_sort_ratio(p_lower, tgt_lower)
                score_ratio = fuzz.ratio(p_lower, tgt_lower)
                # Only use partial_ratio for longer phrases (>= 8 chars) so that short
                # common words like "manhwa" don't accidentally match inside long alt-titles.
                score_partial = (
                    fuzz.partial_ratio(p_lower, tgt_lower)
                    if min(len(p_lower), len(tgt_lower)) >= 8
                    else 0.0
                )
                match_val = max(score_set, score_sort, score_partial, score_ratio)
                best_score = max(best_score, match_val)

            if best_score >= 65.0:
                scaled_score = round(best_score / 100.0, 4)
                existing = candidates_by_key.get(tid)
                if existing is None or scaled_score > existing["text_score"]:
                    img_files = tinfo.get("image_files", [])
                    poster = img_files[0] if img_files else ""
                    candidates_by_key[tid] = {
                        "title_id": tid,
                        "title": tinfo.get("title", tid),
                        "type": tinfo.get("type", "unknown"),
                        "year": tinfo.get("year", ""),
                        "text_score": scaled_score,
                        "matched_phrase": phrase,
                        "source": "library",
                        "url": tinfo.get("url", ""),
                        "wikipedia_url": tinfo.get("wikipedia_url", ""),
                        "overview": tinfo.get("overview", ""),
                        "poster": poster,
                    }

    # 3. External search for most promising phrases not perfectly matched locally
    cache = _load_search_cache()
    queries_made = 0
    cache_dirty = False

    searchable_phrases = [
        p for p in phrases
        if 3 <= len(p) <= 45 and not p.isdigit()
    ]

    for phrase in searchable_phrases:
        if queries_made >= max_queries:
            break

        cache_key = f"{content_type}:{phrase.lower().strip()}" if content_type else phrase.lower().strip()
        ext_results = []

        if cache_key in cache:
            ext_results = cache[cache_key]
        else:
            if queries_made > 0:
                time.sleep(0.25)  # Respect public API rate limits
            queries_made += 1

            combined_items: List[Dict[str, Any]] = []
            if content_type == "anime":
                combined_items.extend(query_jikan_search(phrase))
                combined_items.extend(query_wikipedia_search(phrase))
            elif content_type == "manhwa_manga_webtoon":
                combined_items.extend(query_anilist_manga_search(phrase))
                combined_items.extend(query_wikipedia_search(phrase))
            elif content_type in ("movie", "tv_show"):
                combined_items.extend(query_tmdb_search(phrase, api_key=tmdb_api_key))
                combined_items.extend(query_wikipedia_search(phrase))
            elif content_type == "book":
                combined_items.extend(query_openlibrary_search(phrase))
                combined_items.extend(query_google_books_search(phrase))
                combined_items.extend(query_wikipedia_search(phrase))
            elif content_type == "other_video":
                combined_items.extend(query_wikipedia_search(phrase))
            else:
                combined_items.extend(query_wikipedia_search(phrase))
                combined_items.extend(query_tmdb_search(phrase, api_key=tmdb_api_key))
                combined_items.extend(query_jikan_search(phrase))

            cache[cache_key] = combined_items
            ext_results = combined_items
            cache_dirty = True

        for item in ext_results:
            item_title = item.get("title", "")
            if not item_title:
                continue
            p_low = phrase.lower().strip()
            it_low = item_title.lower().strip()
            is_sub = (len(p_low) >= 3 and p_low in it_low) or (len(it_low) >= 3 and it_low in p_low)

            ext_score = max(
                fuzz.token_set_ratio(p_low, it_low),
                fuzz.partial_ratio(p_low, it_low),
                fuzz.ratio(p_low, it_low),
                88.0 if is_sub else 0.0,
            )
            if ext_score >= 55.0:
                scaled_ext_score = round(ext_score / 100.0, 4)
                ext_key = f"ext_{item.get('source', 'web')}_{re.sub(r'[^a-z0-9]', '', item_title.lower())}"
                existing = candidates_by_key.get(ext_key)
                if existing is None or scaled_ext_score > existing["text_score"]:
                    candidates_by_key[ext_key] = {
                        "title_id": ext_key,
                        "title": item_title,
                        "type": item.get("type", "reference"),
                        "year": item.get("year", ""),
                        "text_score": scaled_ext_score,
                        "matched_phrase": phrase,
                        "source": item.get("source", "external"),
                        "url": item.get("url", ""),
                        "wikipedia_url": item.get("wikipedia_url", ""),
                        "tmdb_url": item.get("tmdb_url", ""),
                        "mal_url": item.get("mal_url", ""),
                        "overview": item.get("overview", ""),
                        "poster": item.get("poster", ""),
                    }

    # 3b. Book quote / line search for longer sentences (e.g. photo of a book page)
    has_strong_match = any(c.get("text_score", 0.0) >= 0.85 for c in candidates_by_key.values())
    if max_queries > 0 and (content_type == "book" or not has_strong_match):
        raw_lines = list(ocr_lines or [])
        if transcript:
            raw_lines.extend(re.split(r'[.!?]+', transcript))
        quote_candidates = [
            re.sub(r'\s+', ' ', ln).strip()
            for ln in raw_lines
            if 25 <= len(ln.strip()) <= 140 and len(ln.strip().split()) >= 5
        ]
        # Prefer longest, most distinctive lines first (max 2)
        quote_candidates.sort(key=len, reverse=True)
        for q_line in quote_candidates[:2]:
            q_key = f"bookquote:{q_line.lower()}"
            if q_key in cache:
                q_results = cache[q_key]
            else:
                if queries_made > 0:
                    time.sleep(0.25)
                queries_made += 1
                q_results = query_book_quote_search(q_line)
                cache[q_key] = q_results
                cache_dirty = True

            for rank_idx, item in enumerate(q_results[:4]):
                item_title = item.get("title", "")
                if not item_title:
                    continue
                quote_score = round(max(0.55, 0.82 - (rank_idx * 0.08)), 4)
                ext_key = f"ext_{item.get('source', 'book')}_{re.sub(r'[^a-z0-9]', '', item_title.lower())}"
                existing = candidates_by_key.get(ext_key)
                if existing is None or quote_score > existing["text_score"]:
                    candidates_by_key[ext_key] = {
                        "title_id": ext_key,
                        "title": item_title,
                        "type": item.get("type", "book"),
                        "year": item.get("year", ""),
                        "text_score": quote_score,
                        "matched_phrase": q_line[:60] + ("..." if len(q_line) > 60 else ""),
                        "source": item.get("source", "book_quote"),
                        "url": item.get("url", ""),
                        "wikipedia_url": item.get("wikipedia_url", ""),
                        "tmdb_url": item.get("tmdb_url", ""),
                        "mal_url": item.get("mal_url", ""),
                        "overview": item.get("overview", ""),
                        "poster": item.get("poster", ""),
                    }

    if cache_dirty:
        _save_search_cache(cache)

    candidates = list(candidates_by_key.values())
    candidates.sort(key=lambda c: c["text_score"], reverse=True)
    return candidates


# ── Step 4: Multimodal Combine (Visual + Text Clues) ─────────────────────────

def combine(
    visual_candidates: List[Dict[str, Any]],
    text_candidates: List[Dict[str, Any]],
    visual_weight: float = VISUAL_WEIGHT,
    text_weight: float = TEXT_WEIGHT,
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    """
    Combines visual match candidates and text clue candidates into a unified top list.
    Computes final multimodal scores, confidence labels (High / Medium / Low / Not sure),
    and an interpretable 'why' reason explaining the evidence.
    """
    merged: Dict[str, Dict[str, Any]] = {}

    def get_merge_key(c: Dict[str, Any]) -> str:
        tid = c.get("title_id", "")
        if tid and not tid.startswith("ext_"):
            return tid
        t_clean = re.sub(r"[^a-z0-9]", "", c.get("title", "").lower())
        return t_clean or tid or "unknown"

    # 1. Incorporate visual candidates
    for vc in visual_candidates:
        key = get_merge_key(vc)
        merged[key] = {
            "title_id": vc.get("title_id", key),
            "title": vc.get("title", ""),
            "type": vc.get("type", "unknown"),
            "year": vc.get("year", ""),
            "visual_score": vc.get("visual_score", 0.0),
            "text_score": 0.0,
            "matched_frames": vc.get("matched_frames", []),
            "matched_phrase": "",
            "source": "library",
            "url": vc.get("url", ""),
            "wikipedia_url": vc.get("wikipedia_url", ""),
            "tmdb_url": vc.get("tmdb_url", ""),
            "mal_url": vc.get("mal_url", ""),
            "overview": vc.get("overview", ""),
            "poster": vc.get("poster", ""),
        }

    # 2. Merge text candidates
    for tc in text_candidates:
        key = get_merge_key(tc)
        if key in merged:
            merged[key]["text_score"] = max(merged[key]["text_score"], tc.get("text_score", 0.0))
            if not merged[key]["matched_phrase"]:
                merged[key]["matched_phrase"] = tc.get("matched_phrase", "")
            if not merged[key].get("url") and tc.get("url"):
                merged[key]["url"] = tc["url"]
            if not merged[key].get("wikipedia_url") and tc.get("wikipedia_url"):
                merged[key]["wikipedia_url"] = tc["wikipedia_url"]
            if not merged[key].get("tmdb_url") and tc.get("tmdb_url"):
                merged[key]["tmdb_url"] = tc["tmdb_url"]
            if not merged[key].get("mal_url") and tc.get("mal_url"):
                merged[key]["mal_url"] = tc["mal_url"]
            if not merged[key].get("poster") and tc.get("poster"):
                merged[key]["poster"] = tc["poster"]
            if not merged[key].get("overview") and tc.get("overview"):
                merged[key]["overview"] = tc["overview"]
        else:
            merged[key] = {
                "title_id": tc.get("title_id", key),
                "title": tc.get("title", ""),
                "type": tc.get("type", "unknown"),
                "year": tc.get("year", ""),
                "visual_score": 0.0,
                "text_score": tc.get("text_score", 0.0),
                "matched_frames": [],
                "matched_phrase": tc.get("matched_phrase", ""),
                "source": tc.get("source", "text"),
                "url": tc.get("url", ""),
                "wikipedia_url": tc.get("wikipedia_url", ""),
                "tmdb_url": tc.get("tmdb_url", ""),
                "mal_url": tc.get("mal_url", ""),
                "overview": tc.get("overview", ""),
                "poster": tc.get("poster", ""),
            }

    # 3. Compute final scores, confidence labels, and explanations
    has_text_cands = len(text_candidates) > 0
    results = []
    for cand in merged.values():
        v_score = cand["visual_score"]
        t_score = cand["text_score"]

        # Multimodal confirmation bonus: both visual and text clues support this title
        multimodal_bonus = MULTIMODAL_BONUS if (v_score >= 0.20 and t_score >= 0.40) else 0.0
        if not has_text_cands and v_score > 0:
            # Pure visual / panel video (no speech or title text clues): don't penalize by 0.55x
            final_score = round(min(1.0, v_score * 0.90), 4)
        else:
            final_score = round(min(1.0, (visual_weight * v_score) + (text_weight * t_score) + multimodal_bonus), 4)
        cand["final_score"] = final_score

        # Determine confidence label
        if final_score >= CONFIDENCE_THRESHOLD_HIGH:
            confidence = "High"
        elif final_score >= CONFIDENCE_THRESHOLD_MEDIUM:
            confidence = "Medium"
        elif final_score >= CONFIDENCE_THRESHOLD_LOW:
            confidence = "Low"
        else:
            confidence = "Not sure"
        cand["confidence"] = confidence

        # Formulate interpretable 'why' description
        reasons = []
        if t_score > 0 and cand.get("matched_phrase"):
            src_note = f" via {cand['source']}" if cand.get("source") and cand.get("source") != "library" else ""
            reasons.append(f"on-screen text '{cand['matched_phrase']}' matched{src_note} (score {t_score:.2f})")
        if v_score > 0 and cand.get("matched_frames"):
            reasons.append(f"visual similarity to reference library frames at {', '.join(cand['matched_frames'])} (score {v_score:.2f})")
        elif v_score > 0:
            reasons.append(f"visual similarity score {v_score:.2f}")

        if reasons:
            why_text = "; ".join(reasons) + "."
            if multimodal_bonus > 0:
                why_text += " Multimodal bonus (+0.10) applied for visual and text agreement."
        else:
            why_text = "Weak candidate based on partial signals."
        cand["why"] = why_text

        results.append(cand)

    results.sort(key=lambda c: c["final_score"], reverse=True)
    return results[:top_k]


# ── Step 5: Content Type Classification (Task A) ─────────────────────────────

def _map_candidate_type(raw_type: str) -> Optional[str]:
    """Map candidate media type strings into one of CONTENT_TYPES."""
    t = (raw_type or "").strip().lower()
    if t == "anime":
        return "anime"
    if t == "movie":
        return "movie"
    if t in ("tv", "tv_show", "series"):
        return "tv_show"
    if t in ("manhwa", "manga", "webtoon", "manhwa_manga_webtoon"):
        return "manhwa_manga_webtoon"
    if t in ("book", "novel"):
        return "book"
    return None


def _score_text_content_type(ocr_lines: List[str], transcript: str) -> tuple[Dict[str, float], List[str]]:
    """Score each content type using keyword cues from OCR and transcript."""
    combined = ((transcript or "") + " " + " ".join(ocr_lines or [])).lower()
    raw_hits: Dict[str, int] = {ct: 0 for ct in CONTENT_TYPES}
    matched_words: List[str] = []

    for ct, keywords in CONTENT_TYPE_KEYWORDS.items():
        for kw in keywords:
            if re.search(r"\b" + re.escape(kw.lower()) + r"\b", combined):
                raw_hits[ct] += 1
                if kw not in matched_words:
                    matched_words.append(kw)

    total_hits = sum(raw_hits.values())
    if total_hits == 0:
        return {}, []

    scores = {ct: round(raw_hits[ct] / total_hits, 4) for ct in CONTENT_TYPES}
    return scores, matched_words[:5]


def _score_clip_content_type(
    frames: List[np.ndarray],
    model: Any,
    preprocess: Any,
    device: str = "cpu",
) -> Dict[str, float]:
    """Zero-shot OpenCLIP classification over keyframes averaged across frames."""
    if not frames or model is None or preprocess is None:
        return {}
    if not hasattr(model, "encode_text") or not hasattr(model, "encode_image"):
        return {}

    try:
        import open_clip

        frame_embs = embed_frames(frames, model, preprocess, device=device)
        if frame_embs.shape[0] == 0:
            return {}

        prompts = [CONTENT_TYPE_PROMPTS[ct] for ct in CONTENT_TYPES]
        tokens = open_clip.tokenize(prompts).to(device)
        with torch.no_grad():
            text_embs = model.encode_text(tokens)
            text_embs = text_embs / text_embs.norm(dim=-1, keepdim=True)
            img_tensor = torch.from_numpy(frame_embs).to(device)
            # Cosine similarity per frame: (n_frames, n_types), scaled & softmaxed
            logits = (img_tensor @ text_embs.T) * 25.0
            probs = torch.softmax(logits, dim=-1).mean(dim=0).cpu().numpy()

        return {ct: round(float(probs[i]), 4) for i, ct in enumerate(CONTENT_TYPES)}
    except Exception:
        return {}


def _score_candidate_content_type(candidates: List[Dict[str, Any]]) -> Dict[str, float]:
    """Aggregate content-type signal from the top title candidates."""
    if not candidates:
        return {}
    scores = {ct: 0.0 for ct in CONTENT_TYPES}
    total = 0.0
    for cand in candidates[:3]:
        mapped = _map_candidate_type(cand.get("type", ""))
        if mapped:
            w = max(0.1, float(cand.get("final_score", 0.0) or 0.1))
            scores[mapped] += w
            total += w
    if total == 0.0:
        return {}
    return {ct: round(scores[ct] / total, 4) for ct in CONTENT_TYPES}


def classify_content_type(
    frames: Optional[List[np.ndarray]] = None,
    ocr_lines: Optional[List[str]] = None,
    transcript: str = "",
    candidates: Optional[List[Dict[str, Any]]] = None,
    library: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Classify the video into one of CONTENT_TYPES by combining:
      a) text cues from transcript and OCR lines
      b) zero-shot OpenCLIP prompt similarity averaged over keyframes
      c) types of the top title candidates
    Returns dict with 'type', 'confidence', 'why', and per-signal 'scores'.
    """
    text_scores, matched_kws = _score_text_content_type(ocr_lines or [], transcript)

    clip_scores: Dict[str, float] = {}
    if frames and library is not None:
        clip_scores = _score_clip_content_type(
            frames=frames,
            model=library.get("model"),
            preprocess=library.get("preprocess"),
            device=library.get("device", "cpu"),
        )

    cand_scores = _score_candidate_content_type(candidates or [])

    active_signals = []
    if text_scores:
        active_signals.append(("text", CONTENT_TYPE_WEIGHTS["text"], text_scores))
    if clip_scores:
        active_signals.append(("clip", CONTENT_TYPE_WEIGHTS["clip"], clip_scores))
    if cand_scores:
        active_signals.append(("candidates", CONTENT_TYPE_WEIGHTS["candidates"], cand_scores))

    if not active_signals:
        return {
            "type": "other_video",
            "confidence": 0.0,
            "why": "No text cues, visual prompts, or title candidates were available.",
            "scores": {ct: 0.0 for ct in CONTENT_TYPES},
            "signals": {"text": {}, "clip": {}, "candidates": {}},
        }

    total_w = sum(w for _, w, _ in active_signals)
    combined = {ct: 0.0 for ct in CONTENT_TYPES}
    for _, w, sig_scores in active_signals:
        norm_w = w / total_w
        for ct in CONTENT_TYPES:
            combined[ct] += norm_w * sig_scores.get(ct, 0.0)

    combined = {ct: round(val, 4) for ct, val in combined.items()}
    best_type = max(CONTENT_TYPES, key=lambda ct: combined[ct])
    best_conf = combined[best_type]

    why_parts = []
    if text_scores and matched_kws:
        why_parts.append(f"text cues ({', '.join(matched_kws)})")
    if clip_scores:
        top_clip = max(CONTENT_TYPES, key=lambda ct: clip_scores.get(ct, 0.0))
        why_parts.append(f"zero-shot OpenCLIP frames favored '{top_clip}' ({clip_scores[top_clip]:.2f})")
    if cand_scores:
        top_cand_t = max(CONTENT_TYPES, key=lambda ct: cand_scores.get(ct, 0.0))
        why_parts.append(f"top title candidates are '{top_cand_t}'")

    return {
        "type": best_type,
        "confidence": best_conf,
        "why": "; ".join(why_parts) + "." if why_parts else "Classified from available signals.",
        "scores": combined,
        "signals": {
            "text": text_scores,
            "clip": clip_scores,
            "candidates": cand_scores,
        },
    }
