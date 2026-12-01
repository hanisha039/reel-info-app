"""
src/info_sources.py
Fetches rich, multi-source title information from official public APIs only:
- Wikipedia REST API & Wikidata (all types)
- AniList GraphQL & Jikan v4 (anime, manga, manhwa, webtoon)
- TMDB v3 (movies, TV shows)
- Open Library & Google Books (books)

Every fact preserves its source name and URL. Missing fields say "not found".
Results are cached in data/cache/info_panel_cache.json.
"""

import json
import os
import re
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests
from dotenv import load_dotenv

from src.config import CACHE_DIR, GEMINI_MODEL
from src.llm import get_gemini_api_key

load_dotenv()

INFO_CACHE_FILE = CACHE_DIR / "info_panel_cache.json"
DEFAULT_TIMEOUT = 5.0
USER_AGENT = "ReelInfoAssistant/1.0 (academic-project; https://github.com/)"
TMDB_ATTRIBUTION_TEXT = (
    "This product uses the TMDB API but is not endorsed or certified by TMDB."
)

# Jikan allows ~3 requests/second and 60/minute; enforce >= 0.35s between calls.
_jikan_lock = threading.Lock()
_last_jikan_call = 0.0


def _jikan_rate_limit(min_interval: float = 0.35) -> None:
    """Sleep if needed so Jikan API calls stay within 3 requests/second."""
    global _last_jikan_call
    with _jikan_lock:
        now = time.monotonic()
        wait = min_interval - (now - _last_jikan_call)
        if wait > 0:
            time.sleep(wait)
        _last_jikan_call = time.monotonic()


def _clean_html(text: Optional[str]) -> str:
    """Strip HTML tags and normalize whitespace."""
    if not text:
        return ""
    cleaned = re.sub(r"<[^>]+>", " ", str(text))
    return re.sub(r"\s+", " ", cleaned).strip()


def _normalize_media_group(media_type: str) -> str:
    """Map raw media type strings into: anime, manga, movie, tv, book, or other."""
    t = (media_type or "").strip().lower()
    if t == "anime":
        return "anime"
    if t in ("manga", "manhwa", "webtoon", "manhwa_manga_webtoon"):
        return "manga"
    if t in ("movie", "film"):
        return "movie"
    if t in ("tv", "tv_show", "series", "drama"):
        return "tv"
    if t in ("book", "novel"):
        return "book"
    return "other"


def _load_info_cache(cache_path: Optional[Path] = None) -> Dict[str, Any]:
    """Load cached info panel results from disk."""
    path = cache_path or INFO_CACHE_FILE
    if path.exists():
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, dict):
                    return data
        except Exception:
            pass
    return {}


def _save_info_cache(cache_data: Dict[str, Any], cache_path: Optional[Path] = None) -> None:
    """Save info panel results to disk."""
    path = cache_path or INFO_CACHE_FILE
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(cache_data, f, indent=2, ensure_ascii=False)
    except Exception:
        pass


# ── 1. Wikipedia REST API ────────────────────────────────────────────────────

def fetch_wikipedia_info(
    title: str,
    media_type: str = "",
    timeout: float = DEFAULT_TIMEOUT,
) -> Dict[str, Any]:
    """Fetch summary, page link, image, and Wikidata Q-ID from Wikipedia REST API."""
    source_name = "Wikipedia"
    headers = {"User-Agent": USER_AGENT}
    try:
        search_resp = requests.get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "list": "search",
                "srsearch": title,
                "format": "json",
                "srlimit": 1,
            },
            headers=headers,
            timeout=timeout,
        )
        if search_resp.status_code != 200:
            return {
                "ok": False,
                "source": source_name,
                "source_url": "https://en.wikipedia.org",
                "error": f"HTTP {search_resp.status_code}",
            }

        hits = search_resp.json().get("query", {}).get("search", [])
        if not hits:
            return {
                "ok": False,
                "source": source_name,
                "source_url": "https://en.wikipedia.org",
                "error": "No Wikipedia page found",
            }

        page_title = hits[0]["title"]
        slug = urllib.parse.quote(page_title.replace(" ", "_"), safe="")
        sum_resp = requests.get(
            f"https://en.wikipedia.org/api/rest_v1/page/summary/{slug}",
            headers=headers,
            timeout=timeout,
        )
        if sum_resp.status_code != 200:
            return {
                "ok": False,
                "source": source_name,
                "source_url": f"https://en.wikipedia.org/wiki/{slug}",
                "error": f"Summary HTTP {sum_resp.status_code}",
            }

        data = sum_resp.json()
        page_url = (
            data.get("content_urls", {}).get("desktop", {}).get("page")
            or f"https://en.wikipedia.org/wiki/{slug}"
        )
        image_url = (
            (data.get("originalimage") or {}).get("source")
            or (data.get("thumbnail") or {}).get("source")
            or ""
        )
        return {
            "ok": True,
            "source": source_name,
            "source_url": page_url,
            "title": data.get("title") or page_title,
            "synopsis": (data.get("extract") or "").strip(),
            "image": image_url,
            "wikibase_item": data.get("wikibase_item") or "",
        }
    except Exception as e:
        return {
            "ok": False,
            "source": source_name,
            "source_url": "https://en.wikipedia.org",
            "error": str(e),
        }


# ── 2. Wikidata API ──────────────────────────────────────────────────────────

def _extract_wikidata_qids(claims: Dict[str, Any], prop: str, limit: int = 5) -> List[str]:
    """Extract target Q-IDs from a Wikidata claim property."""
    qids = []
    for st in claims.get(prop, [])[:limit]:
        val = st.get("mainsnak", {}).get("datavalue", {}).get("value", {})
        if isinstance(val, dict) and val.get("id"):
            qids.append(val["id"])
    return qids


def _extract_wikidata_strings(claims: Dict[str, Any], prop: str, limit: int = 3) -> List[str]:
    """Extract plain string/URL values from a Wikidata claim property."""
    vals = []
    for st in claims.get(prop, [])[:limit]:
        val = st.get("mainsnak", {}).get("datavalue", {}).get("value")
        if isinstance(val, str) and val:
            vals.append(val)
    return vals


def fetch_wikidata_info(
    title: str,
    wikibase_id: Optional[str] = None,
    timeout: float = DEFAULT_TIMEOUT,
) -> Dict[str, Any]:
    """Fetch creator, cast, release year, genres, official website, and external IDs from Wikidata."""
    source_name = "Wikidata"
    headers = {"User-Agent": USER_AGENT}
    try:
        qid = (wikibase_id or "").strip()
        if not qid:
            s_resp = requests.get(
                "https://www.wikidata.org/w/api.php",
                params={
                    "action": "wbsearchentities",
                    "search": title,
                    "language": "en",
                    "format": "json",
                    "limit": 1,
                },
                headers=headers,
                timeout=timeout,
            )
            if s_resp.status_code != 200:
                return {
                    "ok": False,
                    "source": source_name,
                    "source_url": "https://www.wikidata.org",
                    "error": f"HTTP {s_resp.status_code}",
                }
            hits = s_resp.json().get("search", [])
            if not hits:
                return {
                    "ok": False,
                    "source": source_name,
                    "source_url": "https://www.wikidata.org",
                    "error": "No Wikidata entity found",
                }
            qid = hits[0]["id"]

        e_resp = requests.get(
            "https://www.wikidata.org/w/api.php",
            params={
                "action": "wbgetentities",
                "ids": qid,
                "languages": "en",
                "format": "json",
                "props": "claims|labels",
            },
            headers=headers,
            timeout=timeout,
        )
        if e_resp.status_code != 200:
            return {
                "ok": False,
                "source": source_name,
                "source_url": f"https://www.wikidata.org/wiki/{qid}",
                "error": f"Entity HTTP {e_resp.status_code}",
            }

        entity = e_resp.json().get("entities", {}).get(qid, {})
        claims = entity.get("claims", {})
        entity_url = f"https://www.wikidata.org/wiki/{qid}"

        # Collect Q-IDs for creators, cast, and genres to resolve labels in one call
        role_props = [
            ("P57", "Director"),
            ("P50", "Author"),
            ("P170", "Creator"),
            ("P178", "Developer"),
            ("P161", "Cast"),
        ]
        genre_qids = _extract_wikidata_qids(claims, "P136", limit=5)
        people_qids: List[tuple[str, str]] = []
        for prop, role in role_props:
            for person_qid in _extract_wikidata_qids(claims, prop, limit=4):
                people_qids.append((person_qid, role))

        all_qids = list(dict.fromkeys([q for q, _ in people_qids] + genre_qids))
        labels_map: Dict[str, str] = {}
        if all_qids:
            l_resp = requests.get(
                "https://www.wikidata.org/w/api.php",
                params={
                    "action": "wbgetentities",
                    "ids": "|".join(all_qids[:30]),
                    "languages": "en",
                    "format": "json",
                    "props": "labels",
                },
                headers=headers,
                timeout=timeout,
            )
            if l_resp.status_code == 200:
                for k, v in l_resp.json().get("entities", {}).items():
                    lbl = v.get("labels", {}).get("en", {}).get("value")
                    if lbl:
                        labels_map[k] = lbl

        # Release year (P577)
        year = ""
        for st in claims.get("P577", [])[:1]:
            t_val = st.get("mainsnak", {}).get("datavalue", {}).get("value", {})
            time_str = t_val.get("time", "") if isinstance(t_val, dict) else ""
            m = re.search(r"(\d{4})", time_str)
            if m:
                year = m.group(1)
                break

        official_sites = _extract_wikidata_strings(claims, "P856", limit=1)
        external_ids = {}
        ext_prop_map = {
            "IMDb": "P345",
            "TMDB Movie": "P4947",
            "TMDB TV": "P4983",
            "MyAnimeList Anime": "P4086",
            "MyAnimeList Manga": "P4087",
            "AniList": "P8729",
            "Open Library": "P648",
        }
        for label, prop in ext_prop_map.items():
            vals = _extract_wikidata_strings(claims, prop, limit=1)
            if vals:
                external_ids[label] = vals[0]

        creators_or_cast = []
        for person_qid, role in people_qids:
            if person_qid in labels_map:
                creators_or_cast.append({"name": labels_map[person_qid], "role": role})

        genres = [labels_map[g] for g in genre_qids if g in labels_map]

        return {
            "ok": True,
            "source": source_name,
            "source_url": entity_url,
            "qid": qid,
            "title": entity.get("labels", {}).get("en", {}).get("value") or title,
            "year": year,
            "genres": genres,
            "creators_or_cast": creators_or_cast,
            "official_website": official_sites[0] if official_sites else "",
            "external_ids": external_ids,
        }
    except Exception as e:
        return {
            "ok": False,
            "source": source_name,
            "source_url": "https://www.wikidata.org",
            "error": str(e),
        }


# ── 3. AniList GraphQL API (Anime / Manga / Manhwa) ──────────────────────────

def fetch_anilist_info(
    title: str,
    media_type: str = "anime",
    timeout: float = DEFAULT_TIMEOUT,
) -> Dict[str, Any]:
    """Fetch anime/manga/manhwa details, score, studio, and streaming links from AniList."""
    source_name = "AniList"
    group = _normalize_media_group(media_type)
    anilist_type = "MANGA" if group == "manga" else "ANIME"
    query = """
    query ($search: String, $type: MediaType) {
      Media(search: $search, type: $type) {
        id
        title { romaji english }
        description(asHtml: false)
        genres
        status
        episodes
        chapters
        volumes
        startDate { year }
        averageScore
        siteUrl
        coverImage { large }
        studios(isMain: true) { nodes { name } }
        staff(perPage: 5) { edges { role node { name { full } } } }
        externalLinks { site url type }
        streamingEpisodes { title site url }
      }
    }
    """
    try:
        resp = requests.post(
            "https://graphql.anilist.co",
            json={"query": query, "variables": {"search": title, "type": anilist_type}},
            headers={"User-Agent": USER_AGENT},
            timeout=timeout,
        )
        if resp.status_code != 200:
            return {
                "ok": False,
                "source": source_name,
                "source_url": "https://anilist.co",
                "error": f"HTTP {resp.status_code}",
            }

        m = resp.json().get("data", {}).get("Media")
        if not m:
            return {
                "ok": False,
                "source": source_name,
                "source_url": "https://anilist.co",
                "error": "No AniList match found",
            }

        t_obj = m.get("title") or {}
        best_title = t_obj.get("english") or t_obj.get("romaji") or title
        creators = []
        for s in (m.get("studios") or {}).get("nodes", []):
            if s.get("name"):
                creators.append({"name": s["name"], "role": "Studio"})
        for edge in (m.get("staff") or {}).get("edges", []):
            name = (edge.get("node") or {}).get("name", {}).get("full")
            if name:
                creators.append({"name": name, "role": edge.get("role") or "Staff"})

        watch_links = []
        ext_links = []
        for link in m.get("externalLinks") or []:
            site = link.get("site") or "Link"
            url = link.get("url") or ""
            if not url:
                continue
            if (link.get("type") or "").upper() == "STREAMING":
                watch_links.append({"name": site, "kind": "Streaming", "url": url})
            else:
                ext_links.append({"label": site, "url": url})

        seen_sites = {w["name"] for w in watch_links}
        for ep in m.get("streamingEpisodes") or []:
            site = ep.get("site") or ""
            url = ep.get("url") or ""
            if site and url and site not in seen_sites:
                seen_sites.add(site)
                watch_links.append({"name": site, "kind": "Streaming", "url": url})

        avg = m.get("averageScore")
        rating = f"{avg}/100" if avg is not None else ""
        year = str((m.get("startDate") or {}).get("year") or "")

        return {
            "ok": True,
            "source": source_name,
            "source_url": m.get("siteUrl") or "https://anilist.co",
            "title": best_title,
            "year": year,
            "synopsis": _clean_html(m.get("description")),
            "genres": m.get("genres") or [],
            "status": str(m.get("status") or "").replace("_", " ").title(),
            "episodes": m.get("episodes"),
            "chapters": m.get("chapters"),
            "creators_or_cast": creators,
            "rating": rating,
            "image": (m.get("coverImage") or {}).get("large") or "",
            "where_to_watch_or_read": watch_links,
            "links": ext_links,
        }
    except Exception as e:
        return {
            "ok": False,
            "source": source_name,
            "source_url": "https://anilist.co",
            "error": str(e),
        }


# ── 4. Jikan v4 API (MyAnimeList) ────────────────────────────────────────────

def fetch_jikan_info(
    title: str,
    media_type: str = "anime",
    timeout: float = DEFAULT_TIMEOUT,
) -> Dict[str, Any]:
    """Fetch MyAnimeList data via Jikan v4, respecting Jikan's 3 req/s rate limit."""
    source_name = "MyAnimeList (Jikan)"
    group = _normalize_media_group(media_type)
    endpoint = "manga" if group == "manga" else "anime"
    try:
        _jikan_rate_limit()
        resp = requests.get(
            f"https://api.jikan.moe/v4/{endpoint}",
            params={"q": title, "limit": 1},
            headers={"User-Agent": USER_AGENT},
            timeout=timeout,
        )
        if resp.status_code != 200:
            return {
                "ok": False,
                "source": source_name,
                "source_url": "https://myanimelist.net",
                "error": f"HTTP {resp.status_code}",
            }

        items = resp.json().get("data") or []
        if not items:
            return {
                "ok": False,
                "source": source_name,
                "source_url": "https://myanimelist.net",
                "error": "No MyAnimeList match found",
            }

        item = items[0]
        mal_url = item.get("url") or "https://myanimelist.net"
        genres = [g.get("name") for g in item.get("genres") or [] if g.get("name")]

        creators = []
        for s in item.get("studios") or []:
            if s.get("name"):
                creators.append({"name": s["name"], "role": "Studio"})
        for a in item.get("authors") or []:
            if a.get("name"):
                creators.append({"name": a["name"], "role": "Author"})

        watch_links = []
        for st in item.get("streaming") or []:
            if st.get("name") and st.get("url"):
                watch_links.append({"name": st["name"], "kind": "Streaming", "url": st["url"]})

        year = str(item.get("year") or "")
        if not year:
            aired_from = (item.get("aired") or item.get("published") or {}).get("from") or ""
            if len(aired_from) >= 4:
                year = aired_from[:4]

        score = item.get("score")
        rating = f"{score}/10" if score is not None else ""
        image_url = ((item.get("images") or {}).get("jpg") or {}).get("large_image_url") or ""

        return {
            "ok": True,
            "source": source_name,
            "source_url": mal_url,
            "title": item.get("title_english") or item.get("title") or title,
            "year": year,
            "synopsis": (item.get("synopsis") or "").strip(),
            "genres": genres,
            "status": item.get("status") or "",
            "episodes": item.get("episodes"),
            "chapters": item.get("chapters"),
            "creators_or_cast": creators,
            "rating": rating,
            "image": image_url,
            "where_to_watch_or_read": watch_links,
        }
    except Exception as e:
        return {
            "ok": False,
            "source": source_name,
            "source_url": "https://myanimelist.net",
            "error": str(e),
        }


# ── 5. TMDB v3 API (Movies & TV) ─────────────────────────────────────────────

def fetch_tmdb_info(
    title: str,
    media_type: str = "movie",
    api_key: Optional[str] = None,
    timeout: float = DEFAULT_TIMEOUT,
) -> Dict[str, Any]:
    """Fetch movie/TV overview, cast, genres, runtime, rating, and watch providers from TMDB."""
    source_name = "TMDB"
    key = (api_key or os.getenv("TMDB_API_KEY", "")).strip()
    if not key or key == "your_tmdb_api_key_here":
        return {
            "ok": False,
            "source": source_name,
            "source_url": "https://www.themoviedb.org",
            "error": "TMDB_API_KEY not configured in .env",
        }

    group = _normalize_media_group(media_type)
    kind = "tv" if group == "tv" else "movie"
    try:
        s_resp = requests.get(
            f"https://api.themoviedb.org/3/search/{kind}",
            params={"api_key": key, "query": title},
            timeout=timeout,
        )
        if s_resp.status_code != 200:
            return {
                "ok": False,
                "source": source_name,
                "source_url": "https://www.themoviedb.org",
                "error": f"HTTP {s_resp.status_code}",
            }

        results = s_resp.json().get("results") or []
        if not results:
            return {
                "ok": False,
                "source": source_name,
                "source_url": "https://www.themoviedb.org",
                "error": "No TMDB match found",
            }

        tmdb_id = results[0]["id"]
        d_resp = requests.get(
            f"https://api.themoviedb.org/3/{kind}/{tmdb_id}",
            params={"api_key": key, "append_to_response": "credits,watch/providers"},
            timeout=timeout,
        )
        if d_resp.status_code != 200:
            return {
                "ok": False,
                "source": source_name,
                "source_url": f"https://www.themoviedb.org/{kind}/{tmdb_id}",
                "error": f"Details HTTP {d_resp.status_code}",
            }

        d = d_resp.json()
        tmdb_url = f"https://www.themoviedb.org/{kind}/{tmdb_id}"
        date_str = d.get("release_date") or d.get("first_air_date") or ""
        year = date_str[:4] if len(date_str) >= 4 else ""
        genres = [g.get("name") for g in d.get("genres") or [] if g.get("name")]

        creators_or_cast = []
        for c in d.get("created_by") or []:
            if c.get("name"):
                creators_or_cast.append({"name": c["name"], "role": "Creator"})
        credits_obj = d.get("credits") or {}
        for crew in credits_obj.get("crew") or []:
            if crew.get("job") == "Director" and crew.get("name"):
                creators_or_cast.append({"name": crew["name"], "role": "Director"})
        for actor in (credits_obj.get("cast") or [])[:6]:
            if actor.get("name"):
                creators_or_cast.append({"name": actor["name"], "role": "Cast"})

        runtime_val = d.get("runtime")
        if runtime_val is None and d.get("episode_run_time"):
            runtime_val = d["episode_run_time"][0]
        runtime_str = f"{runtime_val} min" if runtime_val else ""

        vote = d.get("vote_average")
        rating = f"{vote:.1f}/10" if vote else ""
        poster_path = d.get("poster_path")
        image_url = f"https://image.tmdb.org/t/p/w500{poster_path}" if poster_path else ""

        # Watch providers (prefer US or IN, fallback to first available region)
        wp_results = (d.get("watch/providers") or {}).get("results") or {}
        region_data = wp_results.get("US") or wp_results.get("IN")
        if not region_data and wp_results:
            region_data = next(iter(wp_results.values()))

        watch_links = []
        if isinstance(region_data, dict):
            region_link = region_data.get("link") or tmdb_url
            for bucket, label in [("flatrate", "Stream"), ("rent", "Rent"), ("buy", "Buy")]:
                for prov in region_data.get(bucket) or []:
                    if prov.get("provider_name"):
                        watch_links.append(
                            {
                                "name": prov["provider_name"],
                                "kind": label,
                                "url": region_link,
                            }
                        )

        return {
            "ok": True,
            "source": source_name,
            "source_url": tmdb_url,
            "title": d.get("title") or d.get("name") or title,
            "year": year,
            "synopsis": (d.get("overview") or "").strip(),
            "genres": genres,
            "status": d.get("status") or "",
            "runtime": runtime_str,
            "creators_or_cast": creators_or_cast,
            "rating": rating,
            "image": image_url,
            "where_to_watch_or_read": watch_links,
            "attribution": TMDB_ATTRIBUTION_TEXT,
        }
    except Exception as e:
        return {
            "ok": False,
            "source": source_name,
            "source_url": "https://www.themoviedb.org",
            "error": str(e),
        }


# ── 6. Open Library API (Books) ──────────────────────────────────────────────

def fetch_openlibrary_info(
    title: str,
    timeout: float = DEFAULT_TIMEOUT,
) -> Dict[str, Any]:
    """Fetch author, first publish year, subjects, description, and edition links from Open Library."""
    source_name = "Open Library"
    headers = {"User-Agent": USER_AGENT}
    try:
        resp = requests.get(
            "https://openlibrary.org/search.json",
            params={"q": title, "limit": 1},
            headers=headers,
            timeout=timeout,
        )
        if resp.status_code != 200:
            return {
                "ok": False,
                "source": source_name,
                "source_url": "https://openlibrary.org",
                "error": f"HTTP {resp.status_code}",
            }

        docs = resp.json().get("docs") or []
        if not docs:
            return {
                "ok": False,
                "source": source_name,
                "source_url": "https://openlibrary.org",
                "error": "No Open Library match found",
            }

        doc = docs[0]
        work_key = doc.get("key") or ""
        ol_url = f"https://openlibrary.org{work_key}" if work_key else "https://openlibrary.org"
        authors = [{"name": a, "role": "Author"} for a in (doc.get("author_name") or [])[:4]]
        year = str(doc.get("first_publish_year") or "")
        subjects = (doc.get("subject") or [])[:6]
        cover_id = doc.get("cover_i")
        image_url = f"https://covers.openlibrary.org/b/id/{cover_id}-L.jpg" if cover_id else ""

        description = ""
        if work_key:
            w_resp = requests.get(
                f"https://openlibrary.org{work_key}.json",
                headers=headers,
                timeout=timeout,
            )
            if w_resp.status_code == 200:
                w_data = w_resp.json()
                raw_desc = w_data.get("description")
                if isinstance(raw_desc, dict):
                    description = str(raw_desc.get("value") or "").strip()
                elif isinstance(raw_desc, str):
                    description = raw_desc.strip()
                if not subjects and w_data.get("subjects"):
                    subjects = w_data["subjects"][:6]

        read_links = []
        edition_keys = doc.get("edition_key") or []
        if edition_keys:
            read_links.append(
                {
                    "name": "Open Library Edition",
                    "kind": "Book Page",
                    "url": f"https://openlibrary.org/books/{edition_keys[0]}",
                }
            )

        return {
            "ok": True,
            "source": source_name,
            "source_url": ol_url,
            "title": doc.get("title") or title,
            "year": year,
            "synopsis": description,
            "genres": subjects,
            "creators_or_cast": authors,
            "image": image_url,
            "where_to_watch_or_read": read_links,
        }
    except Exception as e:
        return {
            "ok": False,
            "source": source_name,
            "source_url": "https://openlibrary.org",
            "error": str(e),
        }


# ── 7. Google Books API (Books) ──────────────────────────────────────────────

def fetch_google_books_info(
    title: str,
    timeout: float = DEFAULT_TIMEOUT,
) -> Dict[str, Any]:
    """Fetch book metadata, description, categories, and preview link from Google Books."""
    source_name = "Google Books"
    try:
        resp = requests.get(
            "https://www.googleapis.com/books/v1/volumes",
            params={"q": title, "maxResults": 1},
            timeout=timeout,
        )
        if resp.status_code == 429:
            return {
                "ok": False,
                "source": source_name,
                "source_url": "https://books.google.com",
                "error": "Rate-limited (HTTP 429)",
            }
        if resp.status_code != 200:
            return {
                "ok": False,
                "source": source_name,
                "source_url": "https://books.google.com",
                "error": f"HTTP {resp.status_code}",
            }

        items = resp.json().get("items") or []
        if not items:
            return {
                "ok": False,
                "source": source_name,
                "source_url": "https://books.google.com",
                "error": "No Google Books match found",
            }

        info = items[0].get("volumeInfo") or {}
        pub_date = info.get("publishedDate") or ""
        year = pub_date[:4] if len(pub_date) >= 4 else ""
        authors = [{"name": a, "role": "Author"} for a in (info.get("authors") or [])[:4]]
        avg = info.get("averageRating")
        rating = f"{avg}/5" if avg is not None else ""
        info_link = info.get("infoLink") or info.get("canonicalVolumeLink") or "https://books.google.com"
        preview_link = info.get("previewLink") or ""

        read_links = []
        if preview_link:
            read_links.append({"name": "Google Books Preview", "kind": "Preview", "url": preview_link})

        return {
            "ok": True,
            "source": source_name,
            "source_url": info_link,
            "title": info.get("title") or title,
            "year": year,
            "synopsis": _clean_html(info.get("description")),
            "genres": info.get("categories") or [],
            "creators_or_cast": authors,
            "rating": rating,
            "image": (info.get("imageLinks") or {}).get("thumbnail") or "",
            "where_to_watch_or_read": read_links,
        }
    except Exception as e:
        return {
            "ok": False,
            "source": source_name,
            "source_url": "https://books.google.com",
            "error": str(e),
        }


# ── 8. Plain Search Links (no scraping) ──────────────────────────────────────

def build_plain_search_links(title: str, media_type: str = "") -> List[Dict[str, str]]:
    """Build plain search links (no scraping or unofficial APIs)."""
    q = urllib.parse.quote_plus(title)
    group = _normalize_media_group(media_type)
    links = [
        {"label": "Search on Google", "url": f"https://www.google.com/search?q={q}"},
    ]
    if group in ("anime", "manga", "other"):
        links.insert(
            0,
            {
                "label": "Search on Crunchyroll",
                "url": f"https://www.crunchyroll.com/search?q={q}",
            },
        )
    if group in ("movie", "tv"):
        links.append({"label": "Search on IMDb", "url": f"https://www.imdb.com/find/?q={q}"})
    if group == "book":
        links.append(
            {"label": "Search on Goodreads", "url": f"https://www.goodreads.com/search?q={q}"}
        )
    return links


# ── 9. AI Summary (Gemini or non-LLM fallback) ───────────────────────────────

def summarize_title_info(
    info: Dict[str, Any],
    api_key: Optional[str] = None,
    model_name: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Generate a short summary written ONLY from collected source data, with a source
    tag after each sentence. Falls back to the best synopsis + source list if no key.
    """
    ok_sources = [s["name"] for s in info.get("sources", []) if s.get("status") == "ok"]
    synopses = info.get("synopses") or []
    best_synopsis = synopses[0]["text"] if synopses else info.get("synopsis", "not found")
    best_source = synopses[0]["source"] if synopses else ""

    valid_key = get_gemini_api_key(api_key)
    if valid_key and ok_sources:
        try:
            from google import genai
            from google.genai import types

            compact_facts = {
                "title": info.get("title"),
                "type": info.get("type"),
                "year": info.get("year"),
                "status": info.get("status"),
                "genres": [g["name"] for g in info.get("genres", [])[:8]],
                "creators_or_cast": info.get("creators_or_cast", [])[:8],
                "ratings": info.get("ratings", []),
                "synopses": [{"source": s["source"], "text": s["text"][:450]} for s in synopses[:3]],
            }
            prompt = (
                "Write a 3 to 4 sentence summary of this title using ONLY the JSON facts below. "
                "Do NOT invent any fact. Put a source tag in square brackets at the end of every sentence, "
                "like [Wikipedia] or [AniList].\n\n"
                f"FACTS:\n{json.dumps(compact_facts, ensure_ascii=False)}"
            )
            client = genai.Client(api_key=valid_key)
            resp = client.models.generate_content(
                model=model_name or GEMINI_MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(temperature=0.1),
            )
            text = (resp.text or "").strip()
            if text:
                return {
                    "text": text,
                    "mode": "gemini",
                    "sources_used": ok_sources,
                }
        except Exception:
            pass

    fallback_text = (
        f"{best_synopsis} [{best_source}]"
        if best_synopsis and best_synopsis != "not found" and best_source
        else best_synopsis or "not found"
    )
    return {
        "text": fallback_text,
        "mode": "fallback",
        "sources_used": ok_sources,
    }


# ── 10. Unified Aggregator ───────────────────────────────────────────────────

def gather_title_info(
    title: str,
    media_type: str = "",
    force_refresh: bool = False,
    cache_path: Optional[Path] = None,
    gemini_api_key: Optional[str] = None,
    tmdb_api_key: Optional[str] = None,
    timeout: float = DEFAULT_TIMEOUT,
) -> Dict[str, Any]:
    """
    Query relevant official public APIs for a title, normalize into one common structure,
    preserve source attribution and disagreements, cache in data/cache/, and summarize.
    """
    clean_title = (title or "").strip()
    if not clean_title:
        return {
            "title": "not found",
            "type": media_type or "not found",
            "year": "not found",
            "synopsis": "not found",
            "synopses": [],
            "genres": [],
            "creators_or_cast": [],
            "ratings": [],
            "status": "not found",
            "details": {},
            "where_to_watch_or_read": [],
            "search_links": [],
            "links": [],
            "images": [],
            "sources": [],
            "disagreements": [],
            "tmdb_attribution": "",
            "ai_summary": {"text": "not found", "mode": "fallback", "sources_used": []},
            "cached": False,
        }

    group = _normalize_media_group(media_type)
    cache_key = f"{group}:{clean_title.lower()}"
    cache = _load_info_cache(cache_path)
    if not force_refresh and cache_key in cache:
        cached_entry = dict(cache[cache_key])
        cached_entry["cached"] = True
        return cached_entry

    # 1. Always query Wikipedia + Wikidata
    wiki_res = fetch_wikipedia_info(clean_title, media_type=media_type, timeout=timeout)
    wikibase_id = wiki_res.get("wikibase_item") if wiki_res.get("ok") else None
    wd_res = fetch_wikidata_info(clean_title, wikibase_id=wikibase_id, timeout=timeout)

    raw_results: List[Dict[str, Any]] = [wiki_res, wd_res]

    # 2. Type-specific official APIs
    if group in ("anime", "manga"):
        raw_results.append(fetch_anilist_info(clean_title, media_type=media_type, timeout=timeout))
        raw_results.append(fetch_jikan_info(clean_title, media_type=media_type, timeout=timeout))
    elif group in ("movie", "tv"):
        raw_results.append(
            fetch_tmdb_info(clean_title, media_type=media_type, api_key=tmdb_api_key, timeout=timeout)
        )
    elif group == "book":
        raw_results.append(fetch_openlibrary_info(clean_title, timeout=timeout))
        raw_results.append(fetch_google_books_info(clean_title, timeout=timeout))

    # 3. Merge into unified structure while keeping source + URL on every fact
    synopses: List[Dict[str, str]] = []
    genres: List[Dict[str, str]] = []
    seen_genres = set()
    creators_or_cast: List[Dict[str, str]] = []
    seen_people = set()
    ratings: List[Dict[str, str]] = []
    where_to: List[Dict[str, str]] = []
    seen_watch = set()
    links: List[Dict[str, str]] = []
    images: List[Dict[str, str]] = []
    sources_status: List[Dict[str, str]] = []
    years_by_source: Dict[str, str] = {}
    statuses_by_source: Dict[str, str] = {}
    episodes_by_source: Dict[str, Any] = {}
    chapters_by_source: Dict[str, Any] = {}
    runtime_val = "not found"
    official_website = "not found"
    external_ids: Dict[str, str] = {}
    tmdb_attribution = ""

    for res in raw_results:
        src = res.get("source", "Unknown")
        src_url = res.get("source_url", "")
        if not res.get("ok"):
            sources_status.append(
                {
                    "name": src,
                    "url": src_url,
                    "status": "error",
                    "note": res.get("error") or "Unavailable",
                }
            )
            continue

        sources_status.append(
            {"name": src, "url": src_url, "status": "ok", "note": "Loaded"}
        )
        links.append({"label": src, "url": src_url, "source": src})

        if res.get("synopsis"):
            synopses.append({"text": res["synopsis"], "source": src, "url": src_url})

        if res.get("year"):
            years_by_source[src] = str(res["year"])

        if res.get("status"):
            statuses_by_source[src] = str(res["status"])

        for g in res.get("genres") or []:
            key = g.strip().lower()
            if key and key not in seen_genres:
                seen_genres.add(key)
                genres.append({"name": g, "source": src, "url": src_url})

        for p in res.get("creators_or_cast") or []:
            pname = (p.get("name") or "").strip()
            prole = (p.get("role") or "Creator").strip()
            pkey = (pname.lower(), prole.lower())
            if pname and pkey not in seen_people:
                seen_people.add(pkey)
                creators_or_cast.append(
                    {"name": pname, "role": prole, "source": src, "url": src_url}
                )

        if res.get("rating"):
            ratings.append({"score": res["rating"], "source": src, "url": src_url})

        for w in res.get("where_to_watch_or_read") or []:
            wkey = (w.get("name", "").lower(), w.get("kind", "").lower())
            if w.get("name") and wkey not in seen_watch:
                seen_watch.add(wkey)
                where_to.append(
                    {
                        "name": w["name"],
                        "kind": w.get("kind", "Link"),
                        "source": src,
                        "url": w.get("url") or src_url,
                    }
                )

        for extra_link in res.get("links") or []:
            if extra_link.get("url"):
                links.append(
                    {
                        "label": extra_link.get("label") or src,
                        "url": extra_link["url"],
                        "source": src,
                    }
                )

        if res.get("image"):
            images.append({"url": res["image"], "source": src})

        if res.get("episodes") is not None:
            episodes_by_source[src] = res["episodes"]
        if res.get("chapters") is not None:
            chapters_by_source[src] = res["chapters"]
        if res.get("runtime") and runtime_val == "not found":
            runtime_val = f"{res['runtime']} ({src})"
        if res.get("official_website") and official_website == "not found":
            official_website = res["official_website"]
        if res.get("external_ids"):
            external_ids.update(res["external_ids"])
        if res.get("attribution"):
            tmdb_attribution = res["attribution"]

    # Detect disagreements (e.g., different years or statuses across sources)
    disagreements: List[str] = []
    if len(set(years_by_source.values())) > 1:
        parts = ", ".join(f"{s}: {y}" for s, y in years_by_source.items())
        disagreements.append(f"Release year differs by source ({parts})")
    if len(set(v.lower() for v in statuses_by_source.values())) > 1:
        parts = ", ".join(f"{s}: {st}" for s, st in statuses_by_source.items())
        disagreements.append(f"Status differs by source ({parts})")

    primary_year = next(iter(years_by_source.values()), "not found")
    primary_status = next(iter(statuses_by_source.values()), "not found")
    primary_synopsis = synopses[0]["text"] if synopses else "not found"

    result: Dict[str, Any] = {
        "title": clean_title,
        "type": media_type or group,
        "year": primary_year,
        "years_by_source": years_by_source,
        "synopsis": primary_synopsis,
        "synopses": synopses,
        "genres": genres,
        "creators_or_cast": creators_or_cast,
        "ratings": ratings,
        "status": primary_status,
        "statuses_by_source": statuses_by_source,
        "details": {
            "episodes": episodes_by_source if episodes_by_source else "not found",
            "chapters": chapters_by_source if chapters_by_source else "not found",
            "runtime": runtime_val,
            "official_website": official_website,
            "external_ids": external_ids if external_ids else "not found",
        },
        "where_to_watch_or_read": where_to,
        "search_links": build_plain_search_links(clean_title, media_type),
        "links": links,
        "images": images,
        "sources": sources_status,
        "disagreements": disagreements,
        "tmdb_attribution": tmdb_attribution,
        "cached": False,
    }
    result["ai_summary"] = summarize_title_info(result, api_key=gemini_api_key)

    cache[cache_key] = result
    _save_info_cache(cache, cache_path)
    return result
