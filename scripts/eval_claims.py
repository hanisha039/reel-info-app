"""
scripts/eval_claims.py
Evaluate the Local NLI verification pipeline on 15 labeled claims.

Split:
  - Rows 0-4  (first 5):  calibration set – used to inspect / tune thresholds
  - Rows 5-14 (last 10):  test set – reported accuracy and confusion matrix

Verdict mapping:
  "supported"       -> predicted label "true"
  "contradicted"    -> predicted label "false"
  "not enough info" -> predicted label "unclear"

Usage:
  .venv\\Scripts\\python.exe scripts/eval_claims.py
"""

import os
import sys
import json
import csv
import time
from pathlib import Path

# Ensure unbuffered output
sys.stdout.reconfigure(line_buffering=True)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

CACHE_FILE = ROOT / "data" / "cache" / "evidence_cache.json"

if os.getenv("SKIP_CACHE_CLEAR", "0") != "1":
    if CACHE_FILE.exists():
        CACHE_FILE.unlink()
        print("[eval] Evidence cache cleared.", flush=True)

from src.claims import build_search_query
from src.evidence import collect_evidence
from src.verify import verify_claim_local


def run_claim(claim_text: str, claim_type: str) -> dict:
    search_query = build_search_query(claim_text)
    evidence = collect_evidence(
        claim=claim_text,
        claim_type=claim_type,
        search_query=search_query,
        top_k=5,
    )
    result = verify_claim_local(claim_text, evidence)
    result["search_query"] = search_query
    result["evidence_count"] = len(evidence)
    result["evidence_snippets"] = [
        {"source": e.get("source", ""), "title": e.get("title", ""), "text": e.get("text", "")[:120]}
        for e in evidence
    ]
    return result


def verdict_to_label(verdict: str) -> str:
    mapping = {
        "supported": "true",
        "contradicted": "false",
        "not enough info": "unclear",
    }
    return mapping.get(verdict, "unclear")


def print_case(idx: int, claim: str, true_label: str, result: dict, split: str):
    predicted = verdict_to_label(result["verdict"])
    correct = "PASS" if predicted == true_label else "FAIL"
    score = result.get("nli_score", result.get("confidence", 0.0))
    print(f"\n[{split} #{idx}] [{correct}] {claim}", flush=True)
    print(f"  True={true_label} | Predicted={predicted} | Verdict={result['verdict']} | NLI score={score:.3f}", flush=True)
    print(f"  Search query: '{result['search_query']}'", flush=True)
    print(f"  Rationale: {result['rationale']}", flush=True)
    if result["evidence_snippets"]:
        print(f"  Evidence ({result['evidence_count']} snippet(s) passed filter):", flush=True)
        for e in result["evidence_snippets"][:3]:
            print(f"    - [{e['source']}: {e['title']}] {e['text']}", flush=True)
    else:
        print("  Evidence: none passed the similarity filter", flush=True)


def confusion_matrix(true_labels, pred_labels, classes):
    cm = {c: {c2: 0 for c2 in classes} for c in classes}
    for t, p in zip(true_labels, pred_labels):
        if t in cm and p in cm:
            cm[t][p] += 1
    return cm


def print_confusion_matrix(cm, classes):
    col_w = 12
    header = " " * col_w + "".join(f"{c:>{col_w}}" for c in classes)
    print(header, flush=True)
    print("-" * len(header), flush=True)
    for t in classes:
        row = f"{t:<{col_w}}" + "".join(f"{cm[t][p]:>{col_w}}" for p in classes)
        print(row, flush=True)


def main():
    csv_path = ROOT / "eval" / "claims_labeled.csv"
    if not csv_path.exists():
        print(f"ERROR: {csv_path} not found.", flush=True)
        sys.exit(1)

    rows = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    calibration = rows[:5]
    test = rows[5:]

    print("=" * 70, flush=True)
    print("CALIBRATION SET (5 claims -- for inspection only, not counted in accuracy)", flush=True)
    print("=" * 70, flush=True)

    for i, row in enumerate(calibration):
        try:
            result = run_claim(row["claim"], row["type"])
            print_case(i + 1, row["claim"], row["label"], result, "CAL")
        except Exception as e:
            print(f"\n[CAL #{i+1}] ERROR: {e}", flush=True)
        time.sleep(1.0)

    print("\n", flush=True)
    print("=" * 70, flush=True)
    print("TEST SET (10 claims -- accuracy reported on these 10)", flush=True)
    print("=" * 70, flush=True)

    classes = ["true", "false", "unclear"]
    true_labels = []
    pred_labels = []
    failures = []

    for i, row in enumerate(test):
        try:
            result = run_claim(row["claim"], row["type"])
            predicted = verdict_to_label(result["verdict"])
            true_labels.append(row["label"])
            pred_labels.append(predicted)
            print_case(i + 1, row["claim"], row["label"], result, "TEST")
            if predicted != row["label"]:
                failures.append({
                    "claim": row["claim"],
                    "true_label": row["label"],
                    "predicted": predicted,
                    "verdict": result["verdict"],
                    "nli_score": result.get("nli_score", result.get("confidence", 0)),
                    "rationale": result["rationale"],
                })
        except Exception as e:
            print(f"\n[TEST #{i+1}] ERROR running '{row['claim']}': {e}", flush=True)
            failures.append({"claim": row["claim"], "error": str(e)})
        time.sleep(1.0)

    print("\n", flush=True)
    print("=" * 70, flush=True)
    print("RESULTS SUMMARY (TEST SET: 10 CLAIMS)", flush=True)
    print("=" * 70, flush=True)

    n = len(true_labels)
    correct = sum(t == p for t, p in zip(true_labels, pred_labels))
    accuracy = correct / n if n > 0 else 0.0
    print(f"\nTest Set Accuracy: {correct}/{n} = {accuracy:.1%}\n", flush=True)

    print("Confusion Matrix (rows = true label, columns = predicted):", flush=True)
    cm = confusion_matrix(true_labels, pred_labels, classes)
    print_confusion_matrix(cm, classes)

    print(f"\nFailures ({len(failures)}):", flush=True)
    if failures:
        for f in failures:
            if "error" in f:
                print(f"  * ERROR: {f['claim']}: {f['error']}", flush=True)
            else:
                print(
                    f"  * [True: {f['true_label']} -> Pred: {f['predicted']}] \"{f['claim']}\"\n"
                    f"    NLI score: {f['nli_score']:.3f} | Rationale: {f['rationale']}",
                    flush=True
                )
    else:
        print("  None! All test claims classified correctly.", flush=True)

    print("\nDone.", flush=True)


if __name__ == "__main__":
    main()
