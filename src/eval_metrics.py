"""
src/eval_metrics.py
Pure metric computation helpers for evaluating the Reel Info Assistant pipeline.
All functions operate on plain lists of dicts and return JSON-friendly dicts.
"""

import re
from typing import Dict, List, Any
from rapidfuzz import fuzz


CLAIM_CLASSES = ["supported", "contradicted", "not enough info", "none"]


def normalize_title(title: str) -> str:
    """Normalize a title for fair comparison (lowercase, strip punctuation and year suffix)."""
    if not title:
        return ""
    text = title.strip().lower()
    # Normalize curly apostrophes/quotes
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    # Strip trailing parenthetical year like "(2010)"
    text = re.sub(r"\(\d{4}\)$", "", text).strip()
    # Keep alphanumeric and spaces only
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def is_title_match(pred_title: str, true_title: str) -> bool:
    """Return True if predicted title matches ground-truth title."""
    norm_pred = normalize_title(pred_title)
    norm_true = normalize_title(true_title)
    if not norm_pred or not norm_true:
        return False
    if norm_pred == norm_true:
        return True
    return fuzz.ratio(norm_pred, norm_true) >= 90.0


def normalize_claim_label(label: str) -> str:
    """Map raw claim labels/verdicts into one of the 4 canonical classes."""
    val = (label or "").strip().lower()
    if val in ("supported", "true"):
        return "supported"
    if val in ("contradicted", "false"):
        return "contradicted"
    if val in ("not enough info", "unclear", "nei"):
        return "not enough info"
    return "none"


def compute_identification_metrics(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Compute Top-1 and Top-3 identification accuracy for combined, visual-only,
    and text-only candidate lists.
    Expects each row to have:
      - true_title: str
      - true_type: str
      - combined_titles: list[str] (top-3)
      - visual_titles: list[str] (top-3)
      - text_titles: list[str] (top-3)
    """
    labeled = [
        r for r in rows
        if normalize_title(r.get("true_title", "")) not in ("", "none")
        and (r.get("true_type", "").strip().lower() != "none")
    ]
    total = len(labeled)

    def _score_mode(key: str) -> Dict[str, Any]:
        if total == 0:
            return {"total": 0, "top1_hits": 0, "top3_hits": 0, "top1_acc": 0.0, "top3_acc": 0.0}
        top1_hits = 0
        top3_hits = 0
        for r in labeled:
            true_t = r.get("true_title", "")
            preds = r.get(key, [])[:3]
            if preds and is_title_match(preds[0], true_t):
                top1_hits += 1
            if any(is_title_match(p, true_t) for p in preds):
                top3_hits += 1
        return {
            "total": total,
            "top1_hits": top1_hits,
            "top3_hits": top3_hits,
            "top1_acc": round(top1_hits / total, 4),
            "top3_acc": round(top3_hits / total, 4),
        }

    return {
        "total": total,
        "combined": _score_mode("combined_titles"),
        "visual": _score_mode("visual_titles"),
        "text": _score_mode("text_titles"),
    }


def compute_claim_metrics(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Compute claim verdict agreement and confusion matrix against ground-truth labels.
    Expects each row to have:
      - claim_label: str
      - pred_verdict: str
    """
    cm = {t: {p: 0 for p in CLAIM_CLASSES} for t in CLAIM_CLASSES}
    total = 0
    correct = 0

    for r in rows:
        raw_true = (r.get("claim_label") or "").strip()
        if not raw_true:
            continue
        t_lbl = normalize_claim_label(raw_true)
        p_lbl = normalize_claim_label(r.get("pred_verdict", "none"))
        cm[t_lbl][p_lbl] += 1
        total += 1
        if t_lbl == p_lbl:
            correct += 1

    return {
        "total": total,
        "correct": correct,
        "accuracy": round(correct / total, 4) if total > 0 else 0.0,
        "classes": list(CLAIM_CLASSES),
        "confusion_matrix": cm,
    }


def compute_runtime_stats(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute average, min, and max runtime in seconds across evaluated videos."""
    times = [float(r["runtime_seconds"]) for r in rows if r.get("runtime_seconds") is not None]
    if not times:
        return {"count": 0, "avg_seconds": 0.0, "max_seconds": 0.0, "min_seconds": 0.0}
    return {
        "count": len(times),
        "avg_seconds": round(sum(times) / len(times), 3),
        "max_seconds": round(max(times), 3),
        "min_seconds": round(min(times), 3),
    }


def collect_failures(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Collect videos where identification missed Top-1, claim verdict disagreed, or errors occurred."""
    failures = []
    for r in rows:
        reasons = []
        true_t = r.get("true_title", "")
        true_type = (r.get("true_type") or "").strip().lower()
        if normalize_title(true_t) not in ("", "none") and true_type != "none":
            preds = r.get("combined_titles", [])
            top1 = preds[0] if preds else ""
            if not is_title_match(top1, true_t):
                reasons.append(f"Identification miss (expected '{true_t}', got '{top1 or 'none'}')")

        raw_claim_lbl = (r.get("claim_label") or "").strip()
        if raw_claim_lbl:
            t_lbl = normalize_claim_label(raw_claim_lbl)
            p_lbl = normalize_claim_label(r.get("pred_verdict", "none"))
            if t_lbl != p_lbl:
                reasons.append(f"Claim mismatch (expected '{t_lbl}', got '{p_lbl}')")

        err = (r.get("errors") or "").strip()
        if err:
            reasons.append(f"Pipeline error: {err}")

        if reasons:
            failures.append({
                "file": r.get("file", ""),
                "reasons": reasons,
            })
    return failures


def compute_all_metrics(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute all evaluation metrics in a single plain dictionary."""
    return {
        "evaluated_count": len(rows),
        "identification": compute_identification_metrics(rows),
        "claims": compute_claim_metrics(rows),
        "runtime": compute_runtime_stats(rows),
        "failures": collect_failures(rows),
    }
