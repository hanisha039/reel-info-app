"""
tests/test_eval.py
Unit tests for evaluation metric functions using synthetic/fake results.
"""

from src.eval_metrics import (
    normalize_title,
    is_title_match,
    compute_identification_metrics,
    compute_claim_metrics,
    compute_runtime_stats,
    collect_failures,
    compute_all_metrics,
)


def _sample_fake_rows():
    return [
        {
            "file": "v1.mp4",
            "true_title": "Inception",
            "true_type": "movie",
            "claim_label": "none",
            "pred_verdict": "none",
            "combined_titles": ["Inception", "Interstellar", "Tenet"],
            "visual_titles": ["Interstellar", "Inception", "Tenet"],
            "text_titles": ["Inception"],
            "runtime_seconds": 4.0,
            "errors": "",
        },
        {
            "file": "v2.mp4",
            "true_title": "Attack on Titan",
            "true_type": "anime",
            "claim_label": "none",
            "pred_verdict": "none",
            "combined_titles": ["Solo Leveling", "Attack on Titan", "Bleach"],
            "visual_titles": ["Solo Leveling", "Bleach", "Naruto"],
            "text_titles": ["Attack on Titan"],
            "runtime_seconds": 6.0,
            "errors": "",
        },
        {
            "file": "v3.mp4",
            "true_title": "none",
            "true_type": "none",
            "claim_label": "supported",
            "pred_verdict": "supported",
            "combined_titles": [],
            "visual_titles": [],
            "text_titles": [],
            "runtime_seconds": 5.0,
            "errors": "",
        },
        {
            "file": "v4.mp4",
            "true_title": "none",
            "true_type": "none",
            "claim_label": "contradicted",
            "pred_verdict": "not enough info",
            "combined_titles": [],
            "visual_titles": [],
            "text_titles": [],
            "runtime_seconds": 10.0,
            "errors": "ocr: timeout",
        },
    ]


def test_normalize_and_title_match():
    assert normalize_title("Inception (2010)") == "inception"
    assert normalize_title("The Extra’s Academy Survival Guide") == "the extra s academy survival guide"
    assert is_title_match("Inception (2010)", "Inception") is True
    assert is_title_match("Attack on Titan", "Solo Leveling") is False


def test_compute_identification_metrics_and_ablation():
    rows = _sample_fake_rows()
    ident = compute_identification_metrics(rows)

    # Only v1 and v2 have a true_title
    assert ident["total"] == 2
    # Combined: v1 is top-1, v2 is top-2 -> top1=1/2 (0.5), top3=2/2 (1.0)
    assert ident["combined"]["top1_hits"] == 1
    assert ident["combined"]["top3_hits"] == 2
    assert ident["combined"]["top1_acc"] == 0.5
    assert ident["combined"]["top3_acc"] == 1.0

    # Visual: v1 is top-2, v2 missed -> top1=0, top3=1
    assert ident["visual"]["top1_hits"] == 0
    assert ident["visual"]["top3_hits"] == 1

    # Text: both top-1 -> 2/2
    assert ident["text"]["top1_hits"] == 2
    assert ident["text"]["top3_hits"] == 2


def test_compute_claim_metrics_and_confusion_matrix():
    rows = _sample_fake_rows()
    claims = compute_claim_metrics(rows)

    assert claims["total"] == 4
    # v1 (none==none), v2 (none==none), v3 (supported==supported) -> 3/4 = 0.75
    assert claims["correct"] == 3
    assert claims["accuracy"] == 0.75
    cm = claims["confusion_matrix"]
    assert cm["supported"]["supported"] == 1
    assert cm["contradicted"]["not enough info"] == 1
    assert cm["none"]["none"] == 2


def test_compute_runtime_stats_and_failures():
    rows = _sample_fake_rows()
    rt = compute_runtime_stats(rows)
    assert rt["count"] == 4
    assert rt["avg_seconds"] == 6.25
    assert rt["max_seconds"] == 10.0

    failures = collect_failures(rows)
    # v2 missed top-1 identification; v4 had claim mismatch + pipeline error
    failed_files = [f["file"] for f in failures]
    assert "v1.mp4" not in failed_files
    assert "v2.mp4" in failed_files
    assert "v4.mp4" in failed_files

    all_m = compute_all_metrics(rows)
    assert all_m["evaluated_count"] == 4
