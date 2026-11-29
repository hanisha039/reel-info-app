"""
src/verify.py
Verify a factual claim against evidence snippets using either Gemini or a local NLI model.

The local verifier uses the HuggingFace cross‑encoder model
`cross-encoder/nli-deberta-v3-small` (Apache‑2.0 licence). It scores each snippet
(premise) against the claim (hypothesis) and decides based on thresholds defined
in `src/config.py`.
"""

import json
import logging
import re
from typing import List, Dict, Any, Optional

from src.llm import get_gemini_api_key
from src.config import GEMINI_MODEL, LOCAL_NLI_ENTAILMENT_THRESHOLD, LOCAL_NLI_CONTRADICTION_THRESHOLD

logger = logging.getLogger(__name__)

_EVIDENCE_PROMPT = """\
You are a fact‑checking assistant. Given a factual claim from a short video and a list of evidence snippets, decide whether the evidence supports, contradicts, or does not provide enough information to evaluate the claim.

CLAIM:
{claim}\n\nEVIDENCE SNIPPETS (each starts with \"---\"):
{snippets}\n\nINSTRUCTIONS:
1. Use ONLY the provided snippets – do NOT invent any external knowledge.
2. If at least one snippet directly supports the claim and none contradict, answer \"supported\".
3. If at least one snippet directly contradicts the claim and none support, answer \"contradicted\".
4. If the snippets are irrelevant, mixed, or insufficient, answer \"not enough info\".
5. Provide a confidence score (0.0‑1.0) reflecting how strong the evidence is.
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
# Local NLI verifier – cross‑encoder model from HuggingFace.
# Model: cross-encoder/nli-deberta-v3-small (Apache‑2.0 licence).
# ---------------------------------------------------------------------------
from functools import lru_cache

@lru_cache(maxsize=1)
def _load_nli_model():
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    model_name = "cross-encoder/nli-deberta-v3-small"
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(model_name, local_files_only=True)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(model_name)
    model.eval()
    return model, tokenizer

def _nli_score(premise: str, hypothesis: str) -> Dict[str, float]:
    """Return probabilities for contradiction / neutral / entailment.
    Maps probabilities according to model.config.id2label.
    """
    import torch
    model, tokenizer = _load_nli_model()
    encoded = tokenizer(premise, hypothesis, return_tensors="pt", truncation=True, max_length=256)
    with torch.no_grad():
        logits = model(**encoded).logits.squeeze(0)
    probs = torch.nn.functional.softmax(logits, dim=0).tolist()
    id2label = getattr(model.config, "id2label", {})
    if id2label:
        return {id2label[i].lower(): probs[i] for i in range(len(probs))}
    return {"contradiction": probs[0], "entailment": probs[1], "neutral": probs[2]}

def verify_claim_local(claim: str, evidence: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Local verification using the NLI cross‑encoder.
    - Scores each snippet against the claim.
    - If the best entailment score ≥ threshold → supported.
    - Else if best contradiction score ≥ threshold → contradicted.
    - Otherwise → not enough info.
    Returns the same JSON schema as the Gemini version.
    """
    if not evidence:
        return {
            "verdict": "not enough info",
            "confidence": 0.0,
            "rationale": "No evidence snippets available.",
            "evidence_ids": [],
        }

    best_entail = -1.0
    best_contra = -1.0
    best_entail_id = None
    best_contra_id = None

    for snip in evidence:
        premise = snip.get("text", "")
        sid = snip.get("snippet_id", "")
        scores = _nli_score(premise, claim)
        if scores["entailment"] > best_entail:
            best_entail = scores["entailment"]
            best_entail_id = sid
        if scores["contradiction"] > best_contra:
            best_contra = scores["contradiction"]
            best_contra_id = sid

    if best_entail >= LOCAL_NLI_ENTAILMENT_THRESHOLD:
        return {
            "verdict": "supported",
            "confidence": round(best_entail, 3),
            "rationale": f"Snippet {best_entail_id} strongly entails the claim.",
            "evidence_ids": [best_entail_id] if best_entail_id else [],
        }
    if best_contra >= LOCAL_NLI_CONTRADICTION_THRESHOLD:
        return {
            "verdict": "contradicted",
            "confidence": round(best_contra, 3),
            "rationale": f"Snippet {best_contra_id} directly contradicts the claim.",
            "evidence_ids": [best_contra_id] if best_contra_id else [],
        }
    return {
        "verdict": "not enough info",
        "confidence": max(best_entail, best_contra),
        "rationale": "No snippet provides strong entailment or contradiction.",
        "evidence_ids": [],
    }

# ---------------------------------------------------------------------------
# Gemini‑based verification (fallback when a key is present).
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
            "rationale": "Gemini API key is not configured in .env. Add a key to enable online claim verification.",
            "evidence_ids": [],
            "error": "No GEMINI_API_KEY configured",
        }

    snippets_text = "\n".join(
        f"---\nSource: {s.get('source', '')}\nTitle: {s.get('title', '')}\nURL: {s.get('url', '')}\nText: {s.get('text', '')}\nSnippet-ID: {s.get('snippet_id', '')}\n"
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
        # Validate keys
        for k in ("verdict", "confidence", "rationale", "evidence_ids"):
            if k not in result:
                raise KeyError(f"Missing {k}")
        result["confidence"] = max(0.0, min(1.0, float(result["confidence"])) )
        result["evidence_ids"] = [str(i) for i in result.get("evidence_ids", [])]
        return result
    except Exception as e:
        logger.warning(f"[verify] Gemini verification failed: {e}")
        return {
            "verdict": "not enough info",
            "confidence": 0.0,
            "rationale": f"Gemini verification error: {e}",
            "evidence_ids": [],
            "error": str(e),
        }
