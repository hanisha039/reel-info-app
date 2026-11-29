"""
src/verify.py
Verify a factual claim against evidence snippets using either Gemini or a local NLI model.

The local verifier uses the HuggingFace cross-encoder model
`cross-encoder/nli-deberta-v3-small` (Apache-2.0 licence). It scores each snippet
(premise) against the claim (hypothesis) and decides based on thresholds defined
in `src/config.py`.

Task 8C changes:
  - Model loading: try local cache first → download with message → friendly error
  - Multi-source agreement: 'supported'/'contradicted' requires >= MIN_AGREEING_SOURCES
    snippets from DIFFERENT pages/sources; if only 1 qualifies → 'not enough info'
  - If snippets both strongly entail AND contradict → 'not enough info' (conflict)
  - Returns 'nli_score' key alongside 'confidence' for UI use
"""

import json
import logging
import re
from functools import lru_cache
from typing import List, Dict, Any, Optional

from src.llm import get_gemini_api_key
from src.config import (
    GEMINI_MODEL,
    LOCAL_NLI_ENTAILMENT_THRESHOLD,
    LOCAL_NLI_CONTRADICTION_THRESHOLD,
    MIN_AGREEING_SOURCES,
    NLI_MODEL_NAME,
)

logger = logging.getLogger(__name__)

_EVIDENCE_PROMPT = """\
You are a fact-checking assistant. Given a factual claim from a short video and a list of evidence snippets, decide whether the evidence supports, contradicts, or does not provide enough information to evaluate the claim.

CLAIM:
{claim}\n\nEVIDENCE SNIPPETS (each starts with \"---\"):
{snippets}\n\nINSTRUCTIONS:
1. Use ONLY the provided snippets – do NOT invent any external knowledge.
2. If at least one snippet directly supports the claim and none contradict, answer \"supported\".
3. If at least one snippet directly contradicts the claim and none support, answer \"contradicted\".
4. If the snippets are irrelevant, mixed, or insufficient, answer \"not enough info\".
5. Provide a confidence score (0.0-1.0) reflecting how strong the evidence is.
6. Provide a brief rationale (max two sentences). Cite snippet IDs in the rationale if helpful.
7. Return strictly valid JSON matching this schema (no extra keys, no markdown):
{{
  "verdict": "supported" | "contradicted" | "not enough info",
  "confidence": <float>,
  "rationale": "...",
  "evidence_ids": ["snippet_id", ...]
}}
"""


# ---------------------------------------------------------------------------
# Local NLI model loading
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _load_nli_model():
    """Load cross-encoder/nli-deberta-v3-small.

    Strategy:
    1. Try local HF cache (fast, offline-safe)
    2. If not cached, download with a log message
    3. If that fails too, raise a friendly RuntimeError
    """
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    model_name = NLI_MODEL_NAME
    try:
        logger.debug(f"[verify] Loading NLI model from local cache: {model_name}")
        tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name, local_files_only=True
        )
        logger.info(f"[verify] NLI model loaded from local cache.")
    except Exception:
        logger.info(
            f"[verify] NLI model '{model_name}' not in local cache. "
            "Downloading (this may take a moment on first run)…"
        )
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            model = AutoModelForSequenceClassification.from_pretrained(model_name)
        except Exception as e:
            raise RuntimeError(
                f"Cannot load NLI model '{model_name}': {e}. "
                "Check your internet connection or pre-download the model."
            )

    model.eval()
    return model, tokenizer


# ---------------------------------------------------------------------------
# NLI scoring
# ---------------------------------------------------------------------------

def _nli_score(premise: str, hypothesis: str) -> Dict[str, float]:
    """Return label→probability mapping for a premise/hypothesis pair.

    Uses model.config.id2label to map label indices dynamically.
    """
    import torch

    model, tokenizer = _load_nli_model()
    encoded = tokenizer(
        premise,
        hypothesis,
        return_tensors="pt",
        truncation=True,
        max_length=256,
    )
    with torch.no_grad():
        logits = model(**encoded).logits.squeeze(0)
    probs = torch.nn.functional.softmax(logits, dim=0).tolist()
    id2label = getattr(model.config, "id2label", {})
    if id2label:
        return {id2label[i].lower(): probs[i] for i in range(len(probs))}
    # Fallback order if id2label not available
    return {"contradiction": probs[0], "entailment": probs[1], "neutral": probs[2]}


# ---------------------------------------------------------------------------
# Local NLI verification with multi-source agreement
# ---------------------------------------------------------------------------

def verify_claim_local(claim: str, evidence: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Local verification using the NLI cross-encoder with multi-source agreement.

    Rules:
    - Score every snippet with NLI.
    - Collect snippets that strongly ENTAIL the claim (score >= threshold).
    - Collect snippets that strongly CONTRADICT the claim (score >= threshold).
    - 'supported'    requires >= MIN_AGREEING_SOURCES entailing snippets from
                     different pages/sources AND zero strong contradictions.
    - 'contradicted' requires >= MIN_AGREEING_SOURCES contradicting snippets from
                     different pages/sources AND zero strong entailments.
    - Conflict (strong entailment AND strong contradiction) → 'not enough info'.
    - Only 1 qualifying snippet → 'not enough info'.
    - No qualifying snippet → 'not enough info'.

    Returns the same JSON schema as the Gemini version, plus 'nli_score'.
    """
    if not evidence:
        return {
            "verdict": "not enough info",
            "confidence": 0.0,
            "nli_score": 0.0,
            "rationale": "No evidence snippets available.",
            "evidence_ids": [],
        }

    # Collect per-snippet scores
    scored = []
    for snip in evidence:
        premise = snip.get("text", "")
        if not premise:
            continue
        sid = snip.get("snippet_id", "")
        # Use page title as the "source identity" for distinct-source counting
        source_key = snip.get("title", snip.get("source", sid))
        scores = _nli_score(premise, claim)
        scored.append({
            "sid": sid,
            "source_key": source_key,
            "entailment": scores.get("entailment", 0.0),
            "contradiction": scores.get("contradiction", 0.0),
            "neutral": scores.get("neutral", 0.0),
        })

    # Group strongly-agreeing snippets by distinct source
    entail_sources: Dict[str, float] = {}   # source_key → best entailment score
    contra_sources: Dict[str, float] = {}   # source_key → best contradiction score
    entail_ids: List[str] = []
    contra_ids: List[str] = []
    best_entail = 0.0
    best_contra = 0.0

    for s in scored:
        if s["entailment"] >= LOCAL_NLI_ENTAILMENT_THRESHOLD:
            sk = s["source_key"]
            if sk not in entail_sources or s["entailment"] > entail_sources[sk]:
                entail_sources[sk] = s["entailment"]
            entail_ids.append(s["sid"])
        if s["contradiction"] >= LOCAL_NLI_CONTRADICTION_THRESHOLD:
            sk = s["source_key"]
            if sk not in contra_sources or s["contradiction"] > contra_sources[sk]:
                contra_sources[sk] = s["contradiction"]
            contra_ids.append(s["sid"])
        best_entail = max(best_entail, s["entailment"])
        best_contra = max(best_contra, s["contradiction"])

    n_entail_sources = len(entail_sources)
    n_contra_sources = len(contra_sources)

    # Conflict: strong evidence on both sides → not enough info
    if n_entail_sources >= 1 and n_contra_sources >= 1:
        return {
            "verdict": "not enough info",
            "confidence": max(best_entail, best_contra),
            "nli_score": max(best_entail, best_contra),
            "rationale": (
                f"Conflicting evidence: {n_entail_sources} source(s) entail and "
                f"{n_contra_sources} source(s) contradict the claim."
            ),
            "evidence_ids": list(set(entail_ids + contra_ids)),
        }

    if n_entail_sources >= MIN_AGREEING_SOURCES:
        avg_score = sum(entail_sources.values()) / len(entail_sources)
        return {
            "verdict": "supported",
            "confidence": round(avg_score, 3),
            "nli_score": round(avg_score, 3),
            "rationale": (
                f"{n_entail_sources} independent source(s) entail the claim "
                f"(avg NLI score {avg_score:.3f})."
            ),
            "evidence_ids": entail_ids,
        }

    if n_contra_sources >= MIN_AGREEING_SOURCES:
        avg_score = sum(contra_sources.values()) / len(contra_sources)
        return {
            "verdict": "contradicted",
            "confidence": round(avg_score, 3),
            "nli_score": round(avg_score, 3),
            "rationale": (
                f"{n_contra_sources} independent source(s) contradict the claim "
                f"(avg NLI score {avg_score:.3f})."
            ),
            "evidence_ids": contra_ids,
        }

    # Only 1 qualifying source or none
    best_score = max(best_entail, best_contra)
    if n_entail_sources == 1:
        source_note = f"Only 1 source entails (needs {MIN_AGREEING_SOURCES}+)."
    elif n_contra_sources == 1:
        source_note = f"Only 1 source contradicts (needs {MIN_AGREEING_SOURCES}+)."
    else:
        source_note = "No snippet provides strong entailment or contradiction."

    return {
        "verdict": "not enough info",
        "confidence": round(best_score, 3),
        "nli_score": round(best_score, 3),
        "rationale": source_note,
        "evidence_ids": [],
    }


# ---------------------------------------------------------------------------
# Gemini-based verification
# ---------------------------------------------------------------------------

def verify_claim(
    claim: str,
    evidence: List[Dict[str, Any]],
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Verify a claim using Gemini online.
    If no key is configured, returns a clear notice without crashing or faking.
    """
    valid_key = get_gemini_api_key(api_key)
    if not valid_key:
        return {
            "verdict": "not enough info",
            "confidence": 0.0,
            "nli_score": 0.0,
            "rationale": (
                "Gemini API key is not configured in .env. "
                "Add a key to enable online claim verification."
            ),
            "evidence_ids": [],
            "error": "No GEMINI_API_KEY configured",
        }

    snippets_text = "\n".join(
        f"---\nSource: {s.get('source', '')}\nTitle: {s.get('title', '')}\n"
        f"URL: {s.get('url', '')}\nText: {s.get('text', '')}\n"
        f"Snippet-ID: {s.get('snippet_id', '')}\n"
        for s in evidence
    )
    prompt = _EVIDENCE_PROMPT.format(claim=claim, snippets=snippets_text)
    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=valid_key)
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.0,
                max_output_tokens=256,
            ),
        )
        raw = (response.text or "").strip()
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
        result = json.loads(raw)
        for k in ("verdict", "confidence", "rationale", "evidence_ids"):
            if k not in result:
                raise KeyError(f"Missing {k}")
        result["confidence"] = max(0.0, min(1.0, float(result["confidence"])))
        result["nli_score"] = result["confidence"]
        result["evidence_ids"] = [str(i) for i in result.get("evidence_ids", [])]
        return result
    except Exception as e:
        logger.warning(f"[verify] Gemini verification failed: {e}")
        return {
            "verdict": "not enough info",
            "confidence": 0.0,
            "nli_score": 0.0,
            "rationale": f"Gemini verification error: {e}",
            "evidence_ids": [],
            "error": str(e),
        }
