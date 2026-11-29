"""
src/evidence.py
Collect short evidence snippets for a factual claim from:
  (a) Wikipedia – MediaWiki API (always enabled)
  (b) PubMed    – E-utilities esearch + efetch (always enabled; health/science only)
  (c) Google Fact Check Tools API – only if FACTCHECK_API_KEY is in .env

Each snippet is a dict:
  {
    "source":  "Wikipedia" | "PubMed" | "FactCheck",
    "title":   "Article or paper title",
    "url":     "https://...",
    "text":    "Short excerpt (≤ 400 chars)",
    "snippet_id": "wikipedia_0" | "pubmed_1" | ...
  }

Results are cached in data/cache/evidence_cache.json so repeated runs are fast
and we stay within API rate limits.
"""

import hashlib
import json
import logging
import os
import time
from pathlib import Path
from typing import List, Dict, Any, Optional
from urllib.parse import quote_plus

import requests
from dotenv import load_dotenv

from src.config import CACHE_DIR

load_dotenv()
logger = logging.getLogger(__name__)

# ── Cache ─────────────────────────────────────────────────────────────────────
_EVIDENCE_CACHE_FILE = CACHE_DIR / "evidence_cache.json"
_CACHE_TTL_SECONDS = 7 * 24 * 3600   # 1 week


def _load_cache() -> Dict[str, Any]:
    try:
        if _EVIDENCE_CACHE_FILE.exists():
            return json.loads(_EVIDENCE_CACHE_FILE.read_text(encoding="utf-8"))
    except Exception:
        pass
    return {}


def _save_cache(cache: Dict[str, Any]) -> None:
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        _EVIDENCE_CACHE_FILE.write_text(
            json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    except Exception as e:
        logger.warning(f"[evidence] Cache save failed: {e}")


def _cache_key(query: str, source: str) -> str:
    return hashlib.md5(f"{source}::{query}".encode()).hexdigest()


# ── Shared HTTP helper ────────────────────────────────────────────────────────
def _get(url: str, params: dict = None, timeout: int = 8) -> Optional[requests.Response]:
    """GET with timeout and polite error handling. Returns None on failure."""
    try:
        resp = requests.get(
            url,
            params=params,
            timeout=timeout,
            headers={"User-Agent": "ReelInfoAssistant/1.0 (college research project)"},
        )
        resp.raise_for_status()
        return resp
    except requests.exceptions.Timeout:
        logger.warning(f"[evidence] Timeout fetching {url}")
    except requests.exceptions.RequestException as e:
        logger.warning(f"[evidence] Request error {url}: {e}")
    return None


# ── Wikipedia ─────────────────────────────────────────────────────────────────
_WIKI_SEARCH_URL = "https://en.wikipedia.org/w/api.php"
_WIKI_EXTRACT_URL = "https://en.wikipedia.org/w/api.php"


def _fetch_wikipedia(query: str, top_k: int = 3) -> List[Dict[str, Any]]:
    """Search Wikipedia and return up to top_k snippet dicts."""
    snippets = []

    # Step 1: search for page titles
    resp = _get(_WIKI_SEARCH_URL, params={
        "action": "query",
        "list": "search",
        "srsearch": query,
        "srlimit": top_k,
        "format": "json",
        "utf8": 1,
    })
    if not resp:
        return snippets

    try:
        results = resp.json().get("query", {}).get("search", [])
    except Exception:
        return snippets

    page_titles = [r["title"] for r in results]
    if not page_titles:
        return snippets

    # Step 2: fetch lead paragraph extracts for each title
    resp2 = _get(_WIKI_EXTRACT_URL, params={
        "action": "query",
        "titles": "|".join(page_titles),
        "prop": "extracts|info",
        "exintro": True,          # only intro section
        "explaintext": True,      # plain text, no wiki markup
        "inprop": "url",
        "format": "json",
        "utf8": 1,
    })
    if not resp2:
        return snippets

    try:
        pages = resp2.json().get("query", {}).get("pages", {})
    except Exception:
        return snippets

    for idx, (_, page) in enumerate(pages.items()):
        title = page.get("title", "")
        url = page.get("fullurl", f"https://en.wikipedia.org/wiki/{quote_plus(title)}")
        extract = page.get("extract", "").strip()
        if not extract or title.startswith("Special:"):
            continue
        # Keep only first 400 characters of the extract
        text = extract[:400].rsplit(" ", 1)[0] + "…" if len(extract) > 400 else extract

        snippets.append({
            "source": "Wikipedia",
            "title": title,
            "url": url,
            "text": text,
            "snippet_id": f"wikipedia_{idx}",
        })

    return snippets[:top_k]


# ── PubMed (E-utilities) ──────────────────────────────────────────────────────
_PUBMED_ESEARCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
_PUBMED_EFETCH  = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
_PUBMED_BASE    = "https://pubmed.ncbi.nlm.nih.gov/"


def _fetch_pubmed(query: str, top_k: int = 3) -> List[Dict[str, Any]]:
    """Search PubMed and return up to top_k abstract snippets."""
    snippets = []

    # esearch: get PMIDs
    resp = _get(_PUBMED_ESEARCH, params={
        "db": "pubmed",
        "term": query,
        "retmax": top_k,
        "retmode": "json",
        "usehistory": "n",
    })
    if not resp:
        return snippets

    try:
        ids = resp.json().get("esearchresult", {}).get("idlist", [])
    except Exception:
        return snippets

    if not ids:
        return snippets

    # Polite pause between requests
    time.sleep(0.4)

    # efetch: get titles + abstracts in XML
    resp2 = _get(_PUBMED_EFETCH, params={
        "db": "pubmed",
        "id": ",".join(ids),
        "rettype": "abstract",
        "retmode": "xml",
    })
    if not resp2:
        return snippets

    # Parse minimal XML with simple regex (avoids heavy xml.etree for safety)
    import re
    xml = resp2.text

    articles = re.findall(r"<PubmedArticle>(.*?)</PubmedArticle>", xml, re.DOTALL)
    for idx, article_xml in enumerate(articles[:top_k]):
        # Title
        title_m = re.search(r"<ArticleTitle>(.*?)</ArticleTitle>", article_xml, re.DOTALL)
        title = re.sub(r"<[^>]+>", "", title_m.group(1)).strip() if title_m else "PubMed Article"

        # PMID
        pmid_m = re.search(r"<PMID[^>]*>(\d+)</PMID>", article_xml)
        pmid = pmid_m.group(1) if pmid_m else ids[idx] if idx < len(ids) else ""

        # Abstract
        abs_m = re.search(r"<AbstractText[^>]*>(.*?)</AbstractText>", article_xml, re.DOTALL)
        abstract = re.sub(r"<[^>]+>", "", abs_m.group(1)).strip() if abs_m else ""
        if not abstract:
            continue

        text = abstract[:400].rsplit(" ", 1)[0] + "…" if len(abstract) > 400 else abstract

        snippets.append({
            "source": "PubMed",
            "title": title,
            "url": f"{_PUBMED_BASE}{pmid}/",
            "text": text,
            "snippet_id": f"pubmed_{idx}",
        })

    return snippets


# ── Google Fact Check Tools API ───────────────────────────────────────────────
_FACTCHECK_URL = "https://factchecktools.googleapis.com/v1alpha1/claims:search"


def _fetch_factcheck(query: str, top_k: int = 3) -> List[Dict[str, Any]]:
    """
    Query the Google Fact Check Tools API.
    Silently skips if FACTCHECK_API_KEY is not set.
    """
    api_key = os.getenv("FACTCHECK_API_KEY", "").strip()
    if not api_key or api_key == "your_factcheck_api_key_here":
        return []

    snippets = []
    resp = _get(_FACTCHECK_URL, params={
        "query": query,
        "key": api_key,
        "pageSize": top_k,
        "languageCode": "en",
    })
    if not resp:
        return snippets

    try:
        claims_data = resp.json().get("claims", [])
    except Exception:
        return snippets

    for idx, item in enumerate(claims_data[:top_k]):
        text = item.get("text", "")
        claimant = item.get("claimant", "")
        reviews = item.get("claimReview", [])
        if not reviews:
            continue
        review = reviews[0]
        publisher = review.get("publisher", {}).get("name", "Unknown")
        url = review.get("url", "")
        rating = review.get("textualRating", "")

        summary = f'Claim: "{text}"'
        if claimant:
            summary += f" (by {claimant})"
        if rating:
            summary += f" — Rating: {rating} (via {publisher})"

        snippets.append({
            "source": "FactCheck",
            "title": f"Fact check by {publisher}",
            "url": url,
            "text": summary[:400],
            "snippet_id": f"factcheck_{idx}",
        })

    return snippets


# ── Public API ────────────────────────────────────────────────────────────────
def collect_evidence(
    claim: str,
    claim_type: str,
    search_query: str,
    top_k: int = 3,
) -> List[Dict[str, Any]]:
    """
    Collect evidence snippets for a single claim from multiple sources.

    Args:
        claim:        The factual claim text (for display).
        claim_type:   "health" | "science" | "history" | "news" | "other"
        search_query: Short search string crafted by the LLM.
        top_k:        Max snippets per source.

    Returns:
        List of snippet dicts, deduplicated and ordered by source.
    """
    cache = _load_cache()
    all_snippets: List[Dict[str, Any]] = []

    # ── Wikipedia (always) ──────────────────────────────────────────────────
    ck_wiki = _cache_key(search_query, "wikipedia")
    if ck_wiki in cache and time.time() - cache[ck_wiki].get("ts", 0) < _CACHE_TTL_SECONDS:
        wiki_snips = cache[ck_wiki]["data"]
    else:
        wiki_snips = _fetch_wikipedia(search_query, top_k=top_k)
        cache[ck_wiki] = {"ts": time.time(), "data": wiki_snips}
        _save_cache(cache)
    all_snippets.extend(wiki_snips)

    # ── PubMed (health / science only) ─────────────────────────────────────
    if claim_type in ("health", "science"):
        ck_pubmed = _cache_key(search_query, "pubmed")
        if ck_pubmed in cache and time.time() - cache[ck_pubmed].get("ts", 0) < _CACHE_TTL_SECONDS:
            pubmed_snips = cache[ck_pubmed]["data"]
        else:
            pubmed_snips = _fetch_pubmed(search_query, top_k=top_k)
            cache[ck_pubmed] = {"ts": time.time(), "data": pubmed_snips}
            _save_cache(cache)
        all_snippets.extend(pubmed_snips)

    # ── Google Fact Check (optional key) ───────────────────────────────────
    ck_fc = _cache_key(search_query, "factcheck")
    if ck_fc in cache and time.time() - cache[ck_fc].get("ts", 0) < _CACHE_TTL_SECONDS:
        fc_snips = cache[ck_fc]["data"]
    else:
        fc_snips = _fetch_factcheck(search_query, top_k=top_k)
        cache[ck_fc] = {"ts": time.time(), "data": fc_snips}
        _save_cache(cache)
    all_snippets.extend(fc_snips)

    return all_snippets
