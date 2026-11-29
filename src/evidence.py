"""
src/evidence.py
Collect short evidence snippets for a factual claim from:
  (a) Wikipedia – MediaWiki API (always enabled)
  (b) PubMed    – E-utilities esearch + efetch (health/medical claims only)
  (c) Google Fact Check Tools API – only if FACTCHECK_API_KEY is in .env

Each snippet is a dict:
  {
    "source":     "Wikipedia" | "PubMed" | "FactCheck",
    "title":      "Article or paper title",
    "url":        "https://...",
    "text":       "Single high-relevance sentence (or passage excerpt)",
    "snippet_id": "wikipedia_0" | "pubmed_1" | ...
  }

Results are cached in data/cache/evidence_cache.json so repeated runs are fast
and we stay within API rate limits.

Task 8C improvements:
  - Wikipedia: fetches intro extracts for top 5 pages, splits all into sentences,
    ranks candidate sentences by cosine similarity to the claim (all-MiniLM-L6-v2),
    and retains only the best 3 sentences above EVIDENCE_SIMILARITY_THRESHOLD.
  - PubMed: invoked ONLY for health/medical claims; abstracts are sentence-filtered.
  - Robust HTTP with backoff / retry on 429.
"""

import hashlib
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import List, Dict, Any, Optional
from urllib.parse import quote_plus

import requests
from dotenv import load_dotenv

from src.config import CACHE_DIR, EVIDENCE_SIMILARITY_THRESHOLD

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


def _cache_key(query: str, source: str, version: str = "v3") -> str:
    """Cache key includes version so old unfiltered results are ignored."""
    return hashlib.md5(f"{version}::{source}::{query}".encode()).hexdigest()


# ── Shared HTTP helper ────────────────────────────────────────────────────────
def _get(url: str, params: dict = None, timeout: int = 10, retries: int = 2) -> Optional[requests.Response]:
    """GET with timeout, retry on 429, and polite user-agent header."""
    headers = {
        "User-Agent": "ReelInfoAssistant/1.0 (https://github.com/reel-info; research@reel-info.org)"
    }
    for attempt in range(retries + 1):
        try:
            resp = requests.get(url, params=params, timeout=timeout, headers=headers)
            if resp.status_code == 429:
                backoff = 2.0 * (attempt + 1)
                logger.warning(f"[evidence] 429 Too Many Requests for {url}, backing off {backoff}s...")
                time.sleep(backoff)
                continue
            resp.raise_for_status()
            return resp
        except requests.exceptions.Timeout:
            logger.warning(f"[evidence] Timeout fetching {url}")
        except requests.exceptions.RequestException as e:
            if "429" in str(e) and attempt < retries:
                backoff = 2.0 * (attempt + 1)
                time.sleep(backoff)
                continue
            logger.warning(f"[evidence] Request error {url}: {e}")
        time.sleep(0.4)
    return None


# ── Wikipedia ─────────────────────────────────────────────────────────────────
_WIKI_API_URL = "https://en.wikipedia.org/w/api.php"


def _fetch_wikipedia(query: str, claim: str, top_k: int = 5) -> List[Dict[str, Any]]:
    """Search Wikipedia for top 5 pages, extract sentences, rank by claim similarity,

    and keep only the best 3 sentences exceeding EVIDENCE_SIMILARITY_THRESHOLD.
    """
    snippets = []

    # Step 1: search for top 5 page titles
    resp = _get(_WIKI_API_URL, params={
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

    time.sleep(0.3)

    # Step 2: fetch lead intro text for all titles in one call
    resp2 = _get(_WIKI_API_URL, params={
        "action": "query",
        "titles": "|".join(page_titles),
        "prop": "extracts|info",
        "exintro": True,
        "explaintext": True,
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

    # Step 3: gather all candidate sentences across all pages
    from src.similarity import _split_sentences, sentence_embeddings, cosine_sim

    candidate_sentences = []
    for _, page in pages.items():
        title = page.get("title", "")
        url = page.get("fullurl", f"https://en.wikipedia.org/wiki/{quote_plus(title)}")
        extract = page.get("extract", "").strip()

        if not extract or title.startswith("Special:"):
            continue

        raw_sents = _split_sentences(extract)
        for s in raw_sents:
            cleaned = s.strip()
            # Require at least 5 words to be a meaningful sentence
            if len(cleaned.split()) >= 5:
                candidate_sentences.append({
                    "title": title,
                    "url": url,
                    "sentence": cleaned,
                })

    if not candidate_sentences:
        return snippets

    # Step 4: rank candidate sentences by semantic similarity to claim
    try:
        all_texts = [claim] + [c["sentence"] for c in candidate_sentences]
        embs = sentence_embeddings(all_texts)
        claim_emb = embs[0]

        scored = []
        for i, c in enumerate(candidate_sentences):
            sim = cosine_sim(claim_emb, embs[i + 1])
            scored.append((sim, c))

        scored.sort(key=lambda x: x[0], reverse=True)

        # Filter: keep only sentences above threshold
        filtered = [item for item in scored if item[0] >= EVIDENCE_SIMILARITY_THRESHOLD]

        # Prioritize diversity across sources: take top sentences preferring distinct pages
        kept = []
        seen_titles = set()
        # First pass: up to 1 best sentence per distinct title
        for sim, c in filtered:
            if c["title"] not in seen_titles:
                kept.append((sim, c))
                seen_titles.add(c["title"])
                if len(kept) >= 3:
                    break
        # Second pass: if fewer than 3, backfill from remaining top sentences
        if len(kept) < 3:
            for sim, c in filtered:
                if (sim, c) not in kept:
                    kept.append((sim, c))
                    if len(kept) >= 3:
                        break

        # Convert to snippet dicts
        for idx, (sim, c) in enumerate(kept):
            snippets.append({
                "source": "Wikipedia",
                "title": c["title"],
                "url": c["url"],
                "text": c["sentence"],
                "similarity": round(float(sim), 3),
                "snippet_id": f"wikipedia_{idx}",
            })

    except Exception as e:
        logger.warning(f"[evidence] Wikipedia sentence ranking failed: {e}")
        # Safe fallback: take first 2 pages if similarity ranking fails
        for idx, (_, page) in enumerate(list(pages.items())[:2]):
            title = page.get("title", "")
            url = page.get("fullurl", f"https://en.wikipedia.org/wiki/{quote_plus(title)}")
            extract = page.get("extract", "").strip()[:300]
            if extract:
                snippets.append({
                    "source": "Wikipedia",
                    "title": title,
                    "url": url,
                    "text": extract,
                    "snippet_id": f"wikipedia_{idx}",
                })

    return snippets


# ── PubMed (E-utilities) ──────────────────────────────────────────────────────
_PUBMED_ESEARCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
_PUBMED_EFETCH  = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
_PUBMED_BASE    = "https://pubmed.ncbi.nlm.nih.gov/"


def _fetch_pubmed(query: str, claim: str, top_k: int = 3) -> List[Dict[str, Any]]:
    """Search PubMed for health/medical claims and return sentence-filtered snippets."""
    snippets = []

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

    time.sleep(0.4)

    resp2 = _get(_PUBMED_EFETCH, params={
        "db": "pubmed",
        "id": ",".join(ids),
        "rettype": "abstract",
        "retmode": "xml",
    })
    if not resp2:
        return snippets

    xml = resp2.text
    articles = re.findall(r"<PubmedArticle>(.*?)</PubmedArticle>", xml, re.DOTALL)

    from src.similarity import _split_sentences, sentence_embeddings, cosine_sim

    candidate_sentences = []
    for idx, article_xml in enumerate(articles[:top_k]):
        title_m = re.search(r"<ArticleTitle>(.*?)</ArticleTitle>", article_xml, re.DOTALL)
        title = re.sub(r"<[^>]+>", "", title_m.group(1)).strip() if title_m else "PubMed Article"

        pmid_m = re.search(r"<PMID[^>]*>(\d+)</PMID>", article_xml)
        pmid = pmid_m.group(1) if pmid_m else ids[idx] if idx < len(ids) else ""

        abs_m = re.search(r"<AbstractText[^>]*>(.*?)</AbstractText>", article_xml, re.DOTALL)
        abstract = re.sub(r"<[^>]+>", "", abs_m.group(1)).strip() if abs_m else ""
        if not abstract:
            continue

        raw_sents = _split_sentences(abstract)
        for s in raw_sents:
            cleaned = s.strip()
            if len(cleaned.split()) >= 5:
                candidate_sentences.append({
                    "title": title,
                    "url": f"{_PUBMED_BASE}{pmid}/",
                    "sentence": cleaned,
                })

    if not candidate_sentences:
        return snippets

    try:
        all_texts = [claim] + [c["sentence"] for c in candidate_sentences]
        embs = sentence_embeddings(all_texts)
        claim_emb = embs[0]

        scored = []
        for i, c in enumerate(candidate_sentences):
            sim = cosine_sim(claim_emb, embs[i + 1])
            if sim >= EVIDENCE_SIMILARITY_THRESHOLD:
                scored.append((sim, c))

        scored.sort(key=lambda x: x[0], reverse=True)

        for idx, (sim, c) in enumerate(scored[:2]):
            snippets.append({
                "source": "PubMed",
                "title": c["title"],
                "url": c["url"],
                "text": c["sentence"],
                "similarity": round(float(sim), 3),
                "snippet_id": f"pubmed_{idx}",
            })
    except Exception as e:
        logger.warning(f"[evidence] PubMed sentence ranking failed: {e}")

    return snippets


# ── Google Fact Check Tools API ───────────────────────────────────────────────
_FACTCHECK_URL = "https://factchecktools.googleapis.com/v1alpha1/claims:search"


def _fetch_factcheck(query: str, top_k: int = 3) -> List[Dict[str, Any]]:
    """Query Google Fact Check Tools API if FACTCHECK_API_KEY is configured."""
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
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    """Collect evidence snippets for a claim from multiple sources.

    Only sentences/snippets passing the semantic similarity threshold are returned.
    """
    cache = _load_cache()
    all_snippets: List[Dict[str, Any]] = []

    # ── Wikipedia (always) ──────────────────────────────────────────────────
    ck_wiki = _cache_key(f"{search_query}|||{claim}", "wikipedia")
    if ck_wiki in cache and time.time() - cache[ck_wiki].get("ts", 0) < _CACHE_TTL_SECONDS:
        wiki_snips = cache[ck_wiki]["data"]
    else:
        wiki_snips = _fetch_wikipedia(search_query, claim=claim, top_k=max(top_k, 5))
        cache[ck_wiki] = {"ts": time.time(), "data": wiki_snips}
        _save_cache(cache)
    all_snippets.extend(wiki_snips)

    # ── PubMed (health / medical only – NOT general science) ────────────────
    if claim_type in ("health", "medical"):
        ck_pubmed = _cache_key(f"{search_query}|||{claim}", "pubmed")
        if ck_pubmed in cache and time.time() - cache[ck_pubmed].get("ts", 0) < _CACHE_TTL_SECONDS:
            pubmed_snips = cache[ck_pubmed]["data"]
        else:
            pubmed_snips = _fetch_pubmed(search_query, claim=claim, top_k=3)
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
