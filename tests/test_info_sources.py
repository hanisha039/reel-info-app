"""
tests/test_info_sources.py
Mocked unit tests for Task B (src/info_sources.py and pipeline.get_title_info):
- One anime (Wikipedia + Wikidata + AniList + Jikan)
- One movie (Wikipedia + Wikidata + TMDB with attribution)
- One book (Wikipedia + Wikidata + Open Library + Google Books, with disagreement)
- One source failing (timeout / 429) without crashing
- Cache hit/miss and AI summary fallback
"""

from pathlib import Path
from unittest.mock import MagicMock, patch
import requests

from src.info_sources import (
    TMDB_ATTRIBUTION_TEXT,
    build_plain_search_links,
    gather_title_info,
    summarize_title_info,
)
from src.pipeline import get_title_info


def _mock_response(status_code=200, json_data=None):
    resp = MagicMock()
    resp.status_code = status_code
    resp.json.return_value = json_data or {}
    return resp


def test_anime_gather_info_mocked(tmp_path: Path):
    """Anime query combines Wikipedia, Wikidata, AniList, and Jikan with plain Crunchyroll link."""
    cache_file = tmp_path / "info_cache.json"

    def fake_get(url, params=None, headers=None, timeout=5.0):
        if "en.wikipedia.org/w/api.php" in url:
            return _mock_response(200, {"query": {"search": [{"title": "Attack on Titan"}]}})
        if "en.wikipedia.org/api/rest_v1/page/summary" in url:
            return _mock_response(200, {
                "title": "Attack on Titan",
                "extract": "Humanity fights Titans behind giant walls.",
                "wikibase_item": "Q382269",
                "content_urls": {"desktop": {"page": "https://en.wikipedia.org/wiki/Attack_on_Titan"}},
                "thumbnail": {"source": "https://upload.wikimedia.org/aot.jpg"},
            })
        if "wikidata.org/w/api.php" in url:
            if params.get("props") == "claims|labels":
                return _mock_response(200, {
                    "entities": {
                        "Q382269": {
                            "labels": {"en": {"value": "Attack on Titan"}},
                            "claims": {
                                "P577": [{"mainsnak": {"datavalue": {"value": {"time": "+2013-04-07T00:00:00Z"}}}}],
                                "P136": [{"mainsnak": {"datavalue": {"value": {"id": "Q1"}}}}],
                                "P4086": [{"mainsnak": {"datavalue": {"value": "16498"}}}],
                            },
                        }
                    }
                })
            return _mock_response(200, {"entities": {"Q1": {"labels": {"en": {"value": "Dark fantasy"}}}}})
        if "api.jikan.moe/v4/anime" in url:
            return _mock_response(200, {
                "data": [{
                    "title_english": "Attack on Titan",
                    "url": "https://myanimelist.net/anime/16498",
                    "synopsis": "MAL synopsis.",
                    "genres": [{"name": "Action"}],
                    "status": "Finished Airing",
                    "episodes": 25,
                    "year": 2013,
                    "score": 8.55,
                    "studios": [{"name": "Wit Studio"}],
                    "streaming": [{"name": "Crunchyroll", "url": "https://www.crunchyroll.com/aot"}],
                    "images": {"jpg": {"large_image_url": "https://cdn.myanimelist.net/aot.jpg"}},
                }]
            })
        raise AssertionError(f"Unexpected GET {url}")

    def fake_post(url, json=None, headers=None, timeout=5.0):
        return _mock_response(200, {
            "data": {
                "Media": {
                    "title": {"english": "Attack on Titan"},
                    "description": "AniList synopsis.",
                    "genres": ["Action", "Drama"],
                    "status": "FINISHED",
                    "episodes": 25,
                    "startDate": {"year": 2013},
                    "averageScore": 84,
                    "siteUrl": "https://anilist.co/anime/16498",
                    "coverImage": {"large": "https://s4.anilist.co/aot.jpg"},
                    "studios": {"nodes": [{"name": "Wit Studio"}]},
                    "staff": {"edges": []},
                    "externalLinks": [{"site": "Crunchyroll", "url": "https://www.crunchyroll.com/aot", "type": "STREAMING"}],
                    "streamingEpisodes": [],
                }
            }
        })

    with patch("src.info_sources.requests.get", side_effect=fake_get), \
         patch("src.info_sources.requests.post", side_effect=fake_post), \
         patch("src.info_sources.get_gemini_api_key", return_value=None):
        info = gather_title_info("Attack on Titan", media_type="anime", cache_path=cache_file)

    assert info["title"] == "Attack on Titan"
    assert info["year"] == "2013"
    assert len(info["ratings"]) == 2
    assert any(r["source"] == "AniList" and r["score"] == "84/100" for r in info["ratings"])
    assert any(r["source"] == "MyAnimeList (Jikan)" and r["score"] == "8.55/10" for r in info["ratings"])
    assert any(w["name"] == "Crunchyroll" for w in info["where_to_watch_or_read"])
    assert any(sl["label"] == "Search on Crunchyroll" for sl in info["search_links"])
    assert info["cached"] is False

    # Second call should hit cache without making network requests
    cached = gather_title_info("Attack on Titan", media_type="anime", cache_path=cache_file)
    assert cached["cached"] is True


def test_movie_gather_info_mocked(tmp_path: Path):
    """Movie query includes TMDB overview, cast, runtime, watch providers, and TMDB attribution."""
    cache_file = tmp_path / "info_cache.json"

    def fake_get(url, params=None, headers=None, timeout=5.0):
        if "en.wikipedia.org/w/api.php" in url:
            return _mock_response(200, {"query": {"search": [{"title": "Inception"}]}})
        if "en.wikipedia.org/api/rest_v1/page/summary" in url:
            return _mock_response(200, {
                "title": "Inception",
                "extract": "A thief steals secrets via dream-sharing.",
                "wikibase_item": "Q25188",
                "content_urls": {"desktop": {"page": "https://en.wikipedia.org/wiki/Inception"}},
            })
        if "wikidata.org/w/api.php" in url:
            if params.get("props") == "claims|labels":
                return _mock_response(200, {
                    "entities": {
                        "Q25188": {
                            "labels": {"en": {"value": "Inception"}},
                            "claims": {
                                "P57": [{"mainsnak": {"datavalue": {"value": {"id": "Q24902"}}}}],
                                "P577": [{"mainsnak": {"datavalue": {"value": {"time": "+2010-07-16T00:00:00Z"}}}}],
                            },
                        }
                    }
                })
            return _mock_response(200, {"entities": {"Q24902": {"labels": {"en": {"value": "Christopher Nolan"}}}}})
        if "api.themoviedb.org/3/search/movie" in url:
            return _mock_response(200, {"results": [{"id": 27205}]})
        if "api.themoviedb.org/3/movie/27205" in url:
            return _mock_response(200, {
                "title": "Inception",
                "release_date": "2010-07-16",
                "overview": "TMDB overview of Inception.",
                "genres": [{"name": "Action"}, {"name": "Science Fiction"}],
                "status": "Released",
                "runtime": 148,
                "vote_average": 8.4,
                "poster_path": "/inception.jpg",
                "credits": {
                    "crew": [{"job": "Director", "name": "Christopher Nolan"}],
                    "cast": [{"name": "Leonardo DiCaprio"}],
                },
                "watch/providers": {
                    "results": {
                        "US": {
                            "link": "https://www.themoviedb.org/movie/27205/watch",
                            "flatrate": [{"provider_name": "Max"}],
                        }
                    }
                },
            })
        raise AssertionError(f"Unexpected GET {url}")

    with patch("src.info_sources.requests.get", side_effect=fake_get), \
         patch("src.info_sources.get_gemini_api_key", return_value=None):
        info = gather_title_info(
            "Inception",
            media_type="movie",
            cache_path=cache_file,
            tmdb_api_key="fake_tmdb_key",
        )

    assert info["tmdb_attribution"] == TMDB_ATTRIBUTION_TEXT
    assert "148 min" in info["details"]["runtime"]
    assert any(p["name"] == "Leonardo DiCaprio" and p["role"] == "Cast" for p in info["creators_or_cast"])
    assert any(w["name"] == "Max" and w["kind"] == "Stream" for w in info["where_to_watch_or_read"])
    assert info["details"]["episodes"] == "not found"


def test_book_gather_info_and_source_failure_mocked(tmp_path: Path):
    """Book query handles Google Books 429 failure gracefully while Open Library + Wikipedia succeed."""
    cache_file = tmp_path / "info_cache.json"

    def fake_get(url, params=None, headers=None, timeout=5.0):
        if "en.wikipedia.org/w/api.php" in url:
            return _mock_response(200, {"query": {"search": [{"title": "Atomic Habits"}]}})
        if "en.wikipedia.org/api/rest_v1/page/summary" in url:
            return _mock_response(200, {
                "title": "Atomic Habits",
                "extract": "A book about habit formation by James Clear.",
                "wikibase_item": "Q100",
                "content_urls": {"desktop": {"page": "https://en.wikipedia.org/wiki/Atomic_Habits"}},
            })
        if "wikidata.org/w/api.php" in url:
            if params.get("props") == "claims|labels":
                return _mock_response(200, {
                    "entities": {
                        "Q100": {
                            "labels": {"en": {"value": "Atomic Habits"}},
                            "claims": {
                                "P577": [{"mainsnak": {"datavalue": {"value": {"time": "+2018-10-16T00:00:00Z"}}}}],
                            },
                        }
                    }
                })
            return _mock_response(200, {"entities": {}})
        if "openlibrary.org/search.json" in url:
            return _mock_response(200, {
                "docs": [{
                    "key": "/works/OL17930368W",
                    "title": "Atomic Habits",
                    "author_name": ["James Clear"],
                    "first_publish_year": 2016,
                    "subject": ["Habit", "Self-actualization"],
                    "cover_i": 12539702,
                    "edition_key": ["OL27928969M"],
                }]
            })
        if "openlibrary.org/works/OL17930368W.json" in url:
            return _mock_response(200, {"description": "Tiny changes, remarkable results."})
        if "googleapis.com/books/v1/volumes" in url:
            return _mock_response(429, {"error": {"code": 429}})
        raise AssertionError(f"Unexpected GET {url}")

    with patch("src.info_sources.requests.get", side_effect=fake_get), \
         patch("src.info_sources.get_gemini_api_key", return_value=None):
        info = gather_title_info("Atomic Habits", media_type="book", cache_path=cache_file)

    # Disagreement between Wikidata (2018) and Open Library (2016) is preserved
    assert info["disagreements"]
    assert "2018" in info["disagreements"][0] and "2016" in info["disagreements"][0]

    # Google Books 429 recorded cleanly without crashing
    gb_src = [s for s in info["sources"] if s["name"] == "Google Books"][0]
    assert gb_src["status"] == "error"
    assert "429" in gb_src["note"]

    # Open Library succeeded
    ol_src = [s for s in info["sources"] if s["name"] == "Open Library"][0]
    assert ol_src["status"] == "ok"
    assert info["ai_summary"]["mode"] == "fallback"
    assert "Open Library" in info["ai_summary"]["sources_used"]


def test_source_exception_never_crashes(tmp_path: Path):
    """Network timeouts across all sources return a valid structure with error notes."""
    cache_file = tmp_path / "info_cache.json"

    with patch("src.info_sources.requests.get", side_effect=requests.Timeout("timed out")), \
         patch("src.info_sources.requests.post", side_effect=requests.Timeout("timed out")), \
         patch("src.info_sources.get_gemini_api_key", return_value=None):
        info = gather_title_info("Unknown Title", media_type="anime", cache_path=cache_file)

    assert info["synopsis"] == "not found"
    assert info["year"] == "not found"
    assert info["status"] == "not found"
    assert all(s["status"] == "error" for s in info["sources"])
    assert len(build_plain_search_links("Unknown Title", "anime")) >= 2


def test_pipeline_get_title_info_wrapper(tmp_path: Path):
    """pipeline.get_title_info delegates cleanly to gather_title_info."""
    with patch("src.info_sources.gather_title_info", return_value={"title": "Demo", "cached": False}) as m:
        res = get_title_info("Demo", media_type="movie")
    assert res["title"] == "Demo"
    m.assert_called_once()
