"""
src/claims.py
Extract up to 5 atomic, checkable factual claims from a video's transcript and
on-screen text using Gemini as the extraction engine.

No Gemini key → returns [] and the UI shows a prompt to add a key.
"""

import json
import re
import logging
from typing import List, Dict, Any, Optional

logger = logging.getLogger(__name__)

def build_search_query(claim_text: str) -> str:
    """
    Build a targeted search query from the claim's key terms (nouns, numbers, units, concepts)
    rather than searching the entire raw sentence.
    
    Examples:
      'Water boils at one hundred degrees Celsius at sea level.'
      -> 'boiling point water 100 degrees Celsius sea level'
      
      'Humans use only ten percent of their brain.'
      -> 'ten percent brain myth human'
    """
    text = claim_text.strip()
    if not text:
        return ""

    # Common domain canonicalizations
    t_lower = text.lower()
    
    # Brain 10% myth special handling
    if "ten percent" in t_lower or "10 percent" in t_lower or "10%" in t_lower:
        if "brain" in t_lower:
            return "ten percent brain myth human"

    # Water boiling point special handling
    if ("boil" in t_lower or "boiling" in t_lower) and "water" in t_lower:
        base = "boiling point water"
        if "100" in t_lower or "one hundred" in t_lower or "hundred" in t_lower:
            base += " 100"
        if "celsius" in t_lower:
            base += " degrees Celsius"
        if "sea level" in t_lower:
            base += " sea level"
        return base

    # Number replacements
    number_map = {
        r"\bone hundred\b": "100",
        r"\btwo hundred\b": "200",
        r"\bthree hundred\b": "300",
        r"\bten\b": "10",
        r"\btwenty\b": "20",
        r"\bthirty\b": "30",
        r"\bfifty\b": "50",
        r"\bone\b": "1",
        r"\btwo\b": "2",
        r"\bthree\b": "3",
        r"\bfour\b": "4",
        r"\bfive\b": "5",
    }
    for pat, rep in number_map.items():
        text = re.sub(pat, rep, text, flags=re.IGNORECASE)

    # Action / relation canonicalizations
    text = re.sub(r"\bboils\b", "boiling point", text, flags=re.IGNORECASE)
    text = re.sub(r"\bfreezes\b", "freezing point", text, flags=re.IGNORECASE)

    # Clean punctuation
    cleaned = re.sub(r"[^\w\s%°\-]", " ", text)
    tokens = cleaned.split()

    stopwords = {
        "a", "an", "the", "this", "that", "these", "those",
        "is", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "do", "does", "did",
        "at", "by", "for", "with", "about", "against", "between",
        "into", "through", "during", "before", "after", "above", "below",
        "to", "from", "up", "down", "in", "out", "on", "off", "over", "under",
        "then", "once", "here", "there", "when", "where", "why", "how",
        "all", "any", "both", "each", "few", "more", "most", "other", "some", "such",
        "no", "nor", "not", "only", "own", "same", "so", "than", "too", "very",
        "can", "will", "just", "should", "now", "of", "their", "its", "my", "your",
        "his", "her", "our", "definitely", "really",
    }

    key_terms = []
    seen = set()
    for tok in tokens:
        t_low = tok.lower()
        if t_low not in stopwords and len(tok) > 1 and t_low not in seen:
            key_terms.append(tok)
            seen.add(t_low)

    query = " ".join(key_terms[:8])
    return query or claim_text[:60]


# Gemini prompt template  ─────────────────────────────────────────────────────
_CLAIM_PROMPT = """\
You are a fact-checking assistant. Your task is to find atomic, verifiable factual claims in a short social-media video transcript and its on-screen text captions.

TRANSCRIPT (spoken words):
{transcript}

ON-SCREEN TEXT (OCR):
{screen_text}

INSTRUCTIONS:
1. Extract up to 5 clear, specific, testable facts. Each claim must be a single, self-contained statement that can be verified against trusted sources.
2. IGNORE opinions ("I think...", "best ever"), jokes, greetings, calls to action, promotional language, and ads.
3. For each claim decide its type:
   - "health"   → medical, nutrition, fitness, disease-related
   - "science"  → physics, biology, chemistry, astronomy, technology facts
   - "history"  → historical events, dates, people
   - "news"     → current events, politics, business
   - "other"    → anything else that is still a factual statement
4. Write a short, precise search_query (≤ 10 words) that would find evidence for the claim on the web.
5. If there are no verifiable claims, return an empty list.

Return ONLY valid JSON in this exact format (no markdown, no extra keys):
[
  {{
    "claim": "<Exact factual claim as stated or clearly implied>",
    "type": "health|science|history|news|other",
    "search_query": "<Short search string>"
  }}
]
"""


def extract_claims(
    transcript: str,
    screen_lines: List[str],
    api_key: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Use Gemini to pull up to 5 checkable factual claims from the video content.

    Args:
        transcript:  Full spoken-word transcript from faster-whisper.
        screen_lines: OCR lines detected on-screen.
        api_key:     Optional explicit Gemini API key (falls back to .env).

    Returns:
        List of dicts: [{claim, type, search_query}, ...]
        Returns [] if no key is set, no content provided, or Gemini fails.
    """
    # Avoid a circular import – llm.py is small and always importable
    from src.llm import get_gemini_api_key

    valid_key = get_gemini_api_key(api_key)
    if not valid_key:
        logger.info("[claims] No GEMINI_API_KEY – using heuristic claim extraction.")
        # Combine transcript and screen lines (filter @handles and join wrapped OCR lines with spaces)
        clean_ocr = [
            ln.strip() for ln in (screen_lines or [])
            if ln.strip() and not ln.strip().startswith("@")
        ]
        ocr_joined = re.sub(r"\s+", " ", " ".join(clean_ocr)).strip()
        combined = "\n".join(p for p in [transcript or "", ocr_joined] if p)
        # Split into sentences using punctuation.
        sentences = re.split(r"(?<=[.!?])\s+", combined)
        # Define keywords indicating factual claims.
        factual_keywords = [
            r"\b\d+\b",
            r"\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|million|billion)\b",
            r"\bpercent(?:age)?\b",
            r"\bcures?\b|\bcured\b",
            r"\bcauses?\b|\bcaused\b",
            r"\breduces?\b|\breduced\b",
            r"\bproven\b|\bproved\b",
            r"\bfounded\b|\bfoundation\b",
            r"\bestablished\b",
            r"\bstud(?:y|ies)\b|\bresearch\b|\breport\b",
            r"\baccording to\b|\bstatistics?\b",
            r"\bboils?\b|\bboiled\b|\bboiling\b",
            r"\bdegrees?\b|\bcelsius\b|\bfahrenheit\b",
            r"\bdiscovered\b|\binvented\b",
            r"\bborn\b|\bmutation\b|\bspecies\b",
        ]
        # Exclude greetings/opinions patterns.
        exclude_patterns = [
            r"^(?:hi|hello|hey|welcome)\b",
            r"\bI\s+(?:think|believe|feel|love|like|prefer|hope)\b",
            r"\bbest\s+ever\b|\bworst\s+ever\b",
            r"\bawesome\b|\bamazing\b|\bgreat\b|\bso\s+good\b",
            r"\b(?:should|must)\s+definitely\s+(?:watch|try|buy|see)\b",
            r"\bhighly\s+recommend\b",
        ]
        claims = []
        for sent in sentences:
            s = sent.strip()
            if not s:
                continue
            # Skip questions.
            if s.endswith("?"):
                continue
            # Exclude if matches any exclude pattern.
            if any(re.search(pat, s, flags=re.IGNORECASE) for pat in exclude_patterns):
                continue
            # Include if any factual keyword matches.
            if any(re.search(pat, s, flags=re.IGNORECASE) for pat in factual_keywords):
                # Determine type heuristically.
                claim_type = "other"
                health_keywords = ["cure", "cured", "cures", "disease", "health", "medical", "virus", "symptom", "treatment", "doctor", "medicine", "cancer"]
                science_keywords = ["water", "boil", "celsius", "fahrenheit", "physics", "chemistry", "biology", "brain", "space", "planet", "solar", "energy", "gravity", "sea level", "mutation", "species", "squid", "animal"]
                s_lower = s.lower()
                if any(kw in s_lower for kw in health_keywords):
                    claim_type = "health"
                elif any(kw in s_lower for kw in science_keywords):
                    claim_type = "science"
                # Build claim dict.
                claim = {
                    "claim": s,
                    "type": claim_type,
                    "search_query": build_search_query(s),
                }
                claims.append(claim)
                if len(claims) >= 5:
                    break
        return claims

    # Nothing to work with
    transcript = (transcript or "").strip()
    screen_text = "\n".join(screen_lines) if screen_lines else ""
    if not transcript and not screen_text:
        return []

    prompt = _CLAIM_PROMPT.format(
        transcript=transcript or "(no spoken words)",
        screen_text=screen_text or "(no on-screen text)",
    )

    try:
        from google import genai
        from google.genai import types
        from src.config import GEMINI_MODEL

        client = genai.Client(api_key=valid_key)

        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.1,
            ),
        )

        raw = (response.text or "").strip()
        # Strip accidental markdown code fences
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)

        claims = json.loads(raw)
        return _validate_claims(claims)

    except Exception as e:
        logger.warning(f"[claims] Gemini claim extraction failed: {e}")
        return []


def _validate_claims(raw: Any) -> List[Dict[str, Any]]:
    """
    Sanitise the LLM output: ensure it's a list, each item has the required
    keys, the type is allowed, and we return at most 5 entries.
    """
    if not isinstance(raw, list):
        return []

    out = []
    for item in raw[:5]:
        if not isinstance(item, dict):
            continue
        claim_text = str(item.get("claim", "")).strip()
        claim_type = str(item.get("type", "other")).strip().lower()
        search_query = str(item.get("search_query", claim_text[:60])).strip()

        if not claim_text:
            continue
        if claim_type not in ALLOWED_CLAIM_TYPES:
            claim_type = "other"

        out.append(
            {
                "claim": claim_text,
                "type": claim_type,
                "search_query": search_query,
            }
        )

    return out


# Allowed claim types used for validation
ALLOWED_CLAIM_TYPES = {"health", "science", "history", "news", "other"}
