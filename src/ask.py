"""
src/ask.py
'Ask' chat assistant for Reel Info Assistant (Task C).

Builds source-tagged context passages from:
  1. Current video analysis (transcript, OCR, content type, chosen title, info panel, claims)
  2. Official public APIs via src/info_sources.py when needed (no scraping)
Uses Gemini (text-only) when GEMINI_API_KEY is available, or a local
all-MiniLM-L6-v2 passage-ranking fallback when no key is configured.
"""

import re
from typing import Any, Dict, List, Optional

from src.config import GEMINI_MODEL
from src.info_sources import (
    fetch_anilist_info,
    fetch_google_books_info,
    fetch_openlibrary_info,
    fetch_tmdb_info,
    fetch_wikidata_info,
    fetch_wikipedia_info,
)
from src.llm import get_gemini_api_key
from src.similarity import cosine_sim, sentence_embeddings

MEDICAL_OR_LEGAL_KEYWORDS = (
    "health", "medical", "medicine", "doctor", "cure", "symptom", "disease",
    "treatment", "vaccine", "diagnosis", "dosage", "prescription", "therapy",
    "legal", "law", "lawsuit", "attorney", "lawyer", "illegal", "crime", "court",
)

ADVICE_DISCLAIMER = "This is not medical or legal advice."
NOT_FOUND_MSG = "I could not find that in the available sources."


def needs_medical_or_legal_disclaimer(question: str) -> bool:
    """Return True if the question touches health, medical, or legal topics."""
    q = (question or "").lower()
    return any(re.search(r"\b" + re.escape(kw) + r"\b", q) for kw in MEDICAL_KEYWORDS_OR_LEGAL())


def MEDICAL_KEYWORDS_OR_LEGAL():
    return MEDICAL_OR_LEGAL_KEYWORDS


def _add_passage(
    passages: List[Dict[str, str]],
    text: str,
    source: str,
    url: str = "",
) -> None:
    """Append a non-empty, source-tagged passage."""
    clean = re.sub(r"\s+", " ", (text or "")).strip()
    if clean and clean.lower() != "not found":
        passages.append({"text": clean, "source": source, "url": url})


def build_ask_passages(
    result_data: Optional[Dict[str, Any]] = None,
    info_panel_data: Optional[Dict[str, Any]] = None,
    selected_title: str = "",
) -> List[Dict[str, str]]:
    """Build ordered, source-tagged passages from the current video's analysis."""
    passages: List[Dict[str, str]] = []
    if not result_data:
        return passages

    # 1. Speech transcript
    speech = result_data.get("speech") or {}
    if speech.get("text"):
        _add_passage(passages, f"Transcript: {speech['text'][:1200]}", "Video Transcript")

    # 2. On-screen OCR text
    ocr = result_data.get("ocr") or {}
    ocr_lines = ocr.get("lines") or []
    if ocr_lines:
        _add_passage(passages, f"On-screen text: {', '.join(ocr_lines[:20])}", "On-Screen Text (OCR)")

    # 3. Detected content type
    ident = result_data.get("identification") or {}
    ct = ident.get("content_type") or {}
    if ct.get("type"):
        _add_passage(
            passages,
            f"Detected content type: {ct['type']} (confidence {ct.get('confidence', 0):.0%}). {ct.get('why', '')}",
            "Content-Type Classifier",
        )

    # 4. Chosen or top candidate title
    top_cand = ident.get("top_candidate") or {}
    title_label = selected_title or top_cand.get("title") or ""
    if title_label:
        cand_url = top_cand.get("url") or top_cand.get("wikipedia_url") or ""
        _add_passage(
            passages,
            f"Identified title: {title_label} ({top_cand.get('type', '')}, {top_cand.get('year', '')}). {top_cand.get('why', '')}",
            "Identified Title",
            cand_url,
        )

    # 5. Info panel data (Task B)
    if info_panel_data:
        for syn in info_panel_data.get("synopses") or []:
            _add_passage(passages, syn.get("text", "")[:700], syn.get("source", "Info Panel"), syn.get("url", ""))
        if info_panel_data.get("creators_or_cast"):
            people = ", ".join(
                f"{p['name']} ({p['role']})" for p in info_panel_data["creators_or_cast"][:10]
            )
            first_src = info_panel_data["creators_or_cast"][0]
            _add_passage(passages, f"Creators and cast: {people}", first_src.get("source", "Info Panel"), first_src.get("url", ""))
        if info_panel_data.get("genres"):
            g_names = ", ".join(g["name"] for g in info_panel_data["genres"][:10])
            first_g = info_panel_data["genres"][0]
            _add_passage(passages, f"Genres: {g_names}", first_g.get("source", "Info Panel"), first_g.get("url", ""))
        for r in info_panel_data.get("ratings") or []:
            _add_passage(passages, f"Rating: {r['score']} on {r['source']}", r["source"], r.get("url", ""))
        for w in info_panel_data.get("where_to_watch_or_read") or []:
            _add_passage(
                passages,
                f"Available to {w.get('kind', 'watch/read')} on {w['name']} (via {w['source']})",
                w["source"],
                w.get("url", ""),
            )
        if info_panel_data.get("status") and info_panel_data["status"] != "not found":
            _add_passage(passages, f"Release year: {info_panel_data.get('year', 'not found')}; Status: {info_panel_data['status']}", "Info Panel")

    # 6. Claims & evidence (Tab 3)
    for entry in result_data.get("claims_verification") or []:
        claim_obj = entry.get("claim") or {}
        ver = entry.get("verification") or {}
        c_text = claim_obj.get("claim") or ""
        verdict = ver.get("verdict") or "not enough info"
        expl = ver.get("explanation") or ""
        ev_list = ver.get("evidence") or entry.get("evidence") or []
        first_ev_url = ev_list[0].get("url", "") if ev_list else ""
        if c_text:
            _add_passage(
                passages,
                f"Claim: '{c_text}' -> Verdict: {verdict}. {expl}",
                "Fact-Check Evidence",
                first_ev_url,
            )
        for ev in ev_list[:3]:
            if ev.get("snippet"):
                _add_passage(
                    passages,
                    ev["snippet"],
                    ev.get("source") or ev.get("title") or "Evidence Source",
                    ev.get("url", ""),
                )

    return passages


def _extract_search_query(question: str, fallback_title: str = "") -> str:
    """Extract a concise search topic from a natural-language question."""
    q = (question or "").strip()
    if fallback_title and any(w in q.lower() for w in ("this video", "this reel", "made it", "watch it", "read it")):
        return fallback_title
    cleaned = re.sub(
        r"^(what is|who made|who wrote|who directed|where can i watch|where can i read|tell me about|explain|is)\s+",
        "",
        q,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"[?!.]+$", "", cleaned).strip()
    return cleaned[:80] or fallback_title or q[:80]


def retrieve_public_passages(
    question: str,
    media_type: str = "",
    fallback_title: str = "",
    timeout: float = 4.0,
) -> List[Dict[str, str]]:
    """Query existing public-API helpers (no scraping) for questions outside video context."""
    topic = _extract_search_query(question, fallback_title=fallback_title)
    if not topic:
        return []

    extra: List[Dict[str, str]] = []
    wiki = fetch_wikipedia_info(topic, media_type=media_type, timeout=timeout)
    if wiki.get("ok"):
        _add_passage(extra, wiki.get("synopsis", ""), wiki["source"], wiki.get("source_url", ""))
        wd = fetch_wikidata_info(topic, wikibase_id=wiki.get("wikibase_item"), timeout=timeout)
    else:
        wd = fetch_wikidata_info(topic, timeout=timeout)

    if wd.get("ok"):
        parts = []
        if wd.get("year"):
            parts.append(f"Year: {wd['year']}")
        if wd.get("genres"):
            parts.append(f"Genres: {', '.join(wd['genres'])}")
        if wd.get("creators_or_cast"):
            parts.append("Creators/Cast: " + ", ".join(f"{p['name']} ({p['role']})" for p in wd["creators_or_cast"][:6]))
        if parts:
            _add_passage(extra, "; ".join(parts), wd["source"], wd.get("source_url", ""))

    t_low = (media_type or "").lower()
    if t_low in ("anime", "manga", "manhwa", "webtoon", "manhwa_manga_webtoon"):
        ani = fetch_anilist_info(topic, media_type=t_low, timeout=timeout)
        if ani.get("ok"):
            _add_passage(extra, ani.get("synopsis", "")[:600], ani["source"], ani.get("source_url", ""))
            for w in ani.get("where_to_watch_or_read") or []:
                _add_passage(extra, f"Stream on {w['name']}", ani["source"], w.get("url", ""))
    elif t_low in ("movie", "tv", "tv_show", "series"):
        tmdb = fetch_tmdb_info(topic, media_type=t_low, timeout=timeout)
        if tmdb.get("ok"):
            _add_passage(extra, tmdb.get("synopsis", "")[:600], tmdb["source"], tmdb.get("source_url", ""))
            for w in tmdb.get("where_to_watch_or_read") or []:
                _add_passage(extra, f"{w['kind']} on {w['name']}", tmdb["source"], w.get("url", ""))
    elif t_low in ("book", "novel"):
        ol = fetch_openlibrary_info(topic, timeout=timeout)
        if ol.get("ok"):
            _add_passage(extra, ol.get("synopsis", "")[:600], ol["source"], ol.get("source_url", ""))
        gb = fetch_google_books_info(topic, timeout=timeout)
        if gb.get("ok"):
            _add_passage(extra, gb.get("synopsis", "")[:600], gb["source"], gb.get("source_url", ""))

    return extra


def rank_passages(
    question: str,
    passages: List[Dict[str, str]],
    top_k: int = 5,
) -> List[tuple[float, Dict[str, str]]]:
    """Rank passages by semantic similarity using all-MiniLM-L6-v2, with keyword fallback."""
    if not passages or not question.strip():
        return []

    try:
        texts = [question] + [p["text"] for p in passages]
        embs = sentence_embeddings(texts)
        q_emb = embs[0]
        scored = [(cosine_sim(q_emb, embs[i + 1]), passages[i]) for i in range(len(passages))]
        scored.sort(key=lambda x: x[0], reverse=True)
        return scored[:top_k]
    except Exception:
        # Keyword-overlap fallback if embedding model cannot be loaded
        q_words = set(re.findall(r"\w+", question.lower()))
        scored = []
        for p in passages:
            p_words = set(re.findall(r"\w+", p["text"].lower()))
            overlap = len(q_words & p_words) / max(1, len(q_words))
            scored.append((overlap, p))
        scored.sort(key=lambda x: x[0], reverse=True)
        return scored[:top_k]


def _dedupe_sources(items: List[Dict[str, str]]) -> List[Dict[str, str]]:
    """Deduplicate source dicts by (name, url)."""
    seen = set()
    out = []
    for p in items:
        name = p.get("source") or p.get("name") or "Source"
        url = p.get("url") or ""
        key = (name, url)
        if key not in seen:
            seen.add(key)
            out.append({"name": name, "url": url})
    return out


def answer_question(
    question: str,
    result_data: Optional[Dict[str, Any]] = None,
    info_panel_data: Optional[Dict[str, Any]] = None,
    selected_title: str = "",
    chat_history: Optional[List[Dict[str, Any]]] = None,
    enable_google_search_grounding: bool = False,
    api_key: Optional[str] = None,
    model_name: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Answer a user question using video context + optional public APIs.
    Uses Gemini (text-only) when GEMINI_API_KEY exists, or local all-MiniLM-L6-v2 fallback.
    """
    q = (question or "").strip()
    if not q:
        return {"answer": "Please enter a question.", "sources_used": [], "mode": "fallback", "disclaimer": ""}

    disclaimer = ADVICE_DISCLAIMER if needs_medical_or_legal_disclaimer(q) else ""
    passages = build_ask_passages(result_data, info_panel_data, selected_title=selected_title)

    # Determine media type hint from current video if available
    ident = (result_data or {}).get("identification") or {}
    media_type = ((ident.get("content_type") or {}).get("type") or "")
    top_title = selected_title or (ident.get("top_candidate") or {}).get("title") or ""

    ranked_initial = rank_passages(q, passages, top_k=5) if passages else []
    top_score = ranked_initial[0][0] if ranked_initial else 0.0

    # If no video uploaded or question isn't well covered, fetch from official public APIs
    if not passages or top_score < 0.35:
        extra = retrieve_public_passages(q, media_type=media_type, fallback_title=top_title)
        if extra:
            passages.extend(extra)
            ranked_initial = rank_passages(q, passages, top_k=5)

    top_passages = [p for _, p in ranked_initial[:5]]
    sources_used = _dedupe_sources(top_passages)

    valid_key = get_gemini_api_key(api_key)
    if valid_key:
        try:
            from google import genai
            from google.genai import types

            context_lines = [
                f"[{p['source']}] {p['text']}" for p in top_passages
            ]
            context_block = "\n".join(context_lines) if context_lines else "(No context available)"

            # Keep only last 4 turns of chat history
            recent_turns = (chat_history or [])[-4:]
            history_block = "\n".join(
                f"{t.get('role', 'user').upper()}: {t.get('content', '')[:300]}"
                for t in recent_turns
                if t.get("content")
            )

            prompt = (
                "You are a helpful assistant inside Reel Info Assistant. "
                "Answer the user's question using ONLY the Context below (and Google Search grounding if enabled). "
                f"If the answer is not in the provided sources, say exactly: '{NOT_FOUND_MSG}' "
                "Never invent facts, titles, links, or episode details. "
                "Put a source tag in square brackets like [Video Transcript] or [Wikipedia] after each statement.\n\n"
                f"CONTEXT:\n{context_block}\n\n"
                + (f"RECENT CHAT:\n{history_block}\n\n" if history_block else "")
                + f"QUESTION: {q}"
            )

            tools = [types.Tool(google_search=types.GoogleSearch())] if enable_google_search_grounding else None
            cfg = types.GenerateContentConfig(temperature=0.1, tools=tools)

            client = genai.Client(api_key=valid_key)
            resp = client.models.generate_content(
                model=model_name or GEMINI_MODEL,
                contents=prompt,
                config=cfg,
            )
            answer_text = (resp.text or "").strip() or NOT_FOUND_MSG

            # Extract Google Search grounding URLs if present
            mode = "gemini_grounded" if enable_google_search_grounding else "gemini"
            if enable_google_search_grounding:
                try:
                    cands = getattr(resp, "candidates", None) or []
                    if cands:
                        gm = getattr(cands[0], "grounding_metadata", None)
                        for ch in getattr(gm, "grounding_chunks", None) or []:
                            web = getattr(ch, "web", None)
                            if web and getattr(web, "uri", None):
                                sources_used.append(
                                    {"name": getattr(web, "title", None) or "Google Search", "url": web.uri}
                                )
                        sources_used = _dedupe_sources(sources_used)
                except Exception:
                    pass

            if disclaimer and disclaimer not in answer_text:
                answer_text = f"{answer_text}\n\n_{disclaimer}_"

            return {
                "answer": answer_text,
                "sources_used": sources_used,
                "mode": mode,
                "disclaimer": disclaimer,
            }
        except Exception as e:
            err_msg = str(e)
            friendly = (
                "Gemini API rate limit reached (HTTP 429). Please wait a moment and try again."
                if "429" in err_msg or "quota" in err_msg.lower()
                else f"Could not reach Gemini right now ({err_msg[:120]})."
            )
            return {
                "answer": friendly,
                "sources_used": sources_used,
                "mode": "error",
                "disclaimer": disclaimer,
            }

    # No GEMINI_API_KEY fallback: top 3 passages ranked by all-MiniLM-L6-v2
    best_3 = [p for _, p in ranked_initial[:3]]
    if not best_3:
        fallback_text = (
            f"{NOT_FOUND_MSG}\n\n"
            "_Note: Adding a `GEMINI_API_KEY` in `.env` enables full written AI answers._"
        )
    else:
        bullets = "\n".join(f"- **[{p['source']}]** {p['text']}" for p in best_3)
        fallback_text = (
            "Here are the top matching passages from the available sources:\n\n"
            f"{bullets}\n\n"
            "_Note: Adding a `GEMINI_API_KEY` in `.env` enables full written AI answers._"
        )
    if disclaimer:
        fallback_text = f"{fallback_text}\n\n_{disclaimer}_"

    return {
        "answer": fallback_text,
        "sources_used": _dedupe_sources(best_3),
        "mode": "fallback",
        "disclaimer": disclaimer,
    }
