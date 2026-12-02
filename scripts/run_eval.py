"""
scripts/run_eval.py
Run the full Reel Info Assistant pipeline on all labeled videos in eval/labels.csv,
skip missing files, compute identification & fact-checking metrics, and output:
  - eval/results.csv
  - eval/report.md
  - eval/accuracy.png

Usage:
  .venv\\Scripts\\python.exe scripts/run_eval.py
  .venv\\Scripts\\python.exe scripts/run_eval.py --no-llm
  .venv\\Scripts\\python.exe scripts/run_eval.py --compare
"""

import argparse
import csv
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.eval_metrics import (
    compute_all_metrics,
    is_title_match,
    normalize_claim_label,
    normalize_title,
)
from src.pipeline import (
    analyze_video,
    analyze_image,
    load_identify_library,
    load_ocr_reader,
    load_whisper_model,
)


def resolve_video_path(file_entry: str, videos_dir: Path) -> Optional[Path]:
    """Return existing Path for a video entry in labels.csv, or None if missing."""
    candidate = videos_dir / file_entry
    if candidate.exists() and candidate.is_file():
        return candidate
    direct = ROOT / file_entry
    if direct.exists() and direct.is_file():
        return direct
    return None


def _extract_top3(cands: List[Dict[str, Any]], score_key: str) -> List[Dict[str, Any]]:
    out = []
    for c in (cands or [])[:3]:
        out.append({
            "title": c.get("title", ""),
            "score": round(float(c.get(score_key, 0.0) or 0.0), 4),
        })
    return out


def _pick_main_claim_result(claims_verification: List[Dict[str, Any]]) -> tuple[str, str]:
    """Pick the primary claim text and verdict from pipeline claims_verification output."""
    if not claims_verification:
        return "", "none"
    first = claims_verification[0]
    claim_text = first.get("claim", {}).get("claim", "")
    verdict = first.get("verification", {}).get("verdict", "not enough info")
    return claim_text, verdict


def evaluate_dataset(
    labels_path: Path,
    videos_dir: Path,
    use_llm: bool = True,
) -> tuple[List[Dict[str, Any]], int]:
    """
    Evaluate all existing videos listed in labels_path.
    Returns (evaluated_rows, skipped_count).
    """
    if not labels_path.exists():
        raise FileNotFoundError(f"Labels file not found: {labels_path}")

    with open(labels_path, newline="", encoding="utf-8") as f:
        label_rows = list(csv.DictReader(f))

    existing_items = []
    skipped = 0
    for row in label_rows:
        vpath = resolve_video_path(row.get("file", "").strip(), videos_dir)
        if vpath is None:
            print(f"[skip] Missing video: {row.get('file', '')}", flush=True)
            skipped += 1
        else:
            existing_items.append((row, vpath))

    if not existing_items:
        return [], skipped

    print(f"[eval] Loading models once for {len(existing_items)} video(s)...", flush=True)
    whisper_model = None
    ocr_reader = None
    identify_lib = None
    try:
        whisper_model = load_whisper_model("tiny")
    except Exception as e:
        print(f"[warn] Could not pre-load Whisper: {e}", flush=True)
    try:
        ocr_reader = load_ocr_reader(("en",))
    except Exception as e:
        print(f"[warn] Could not pre-load EasyOCR: {e}", flush=True)
    try:
        identify_lib = load_identify_library()
    except Exception as e:
        print(f"[warn] Could not pre-load Identify library: {e}", flush=True)

    mode_name = "llm" if use_llm else "no-llm"
    verifier_mode = "gemini" if use_llm else "local"
    results: List[Dict[str, Any]] = []

    for idx, (row, vpath) in enumerate(existing_items, 1):
        fname = row.get("file", "").strip()
        print(f"[{idx}/{len(existing_items)}] ({mode_name}) Evaluating {fname}...", flush=True)
        t0 = time.perf_counter()
        if vpath.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp", ".bmp"):
            out = analyze_image(
                str(vpath),
                ocr_reader=ocr_reader,
                identify_library=identify_lib,
                enable_llm_rerank=use_llm,
                verifier_mode=verifier_mode,
            )
        else:
            out = analyze_video(
                str(vpath),
                max_frames=8,
                whisper_model=whisper_model,
                ocr_reader=ocr_reader,
                identify_library=identify_lib,
                enable_llm_rerank=use_llm,
                verifier_mode=verifier_mode,
            )
        runtime = round(time.perf_counter() - t0, 3)

        data = out.get("data", {})
        ident = data.get("identification", {})
        combined = ident.get("combined_candidates", [])
        visual = ident.get("visual_candidates", [])
        text_c = ident.get("text_candidates", [])

        top3_comb = _extract_top3(combined, "final_score")
        top3_vis = _extract_top3(visual, "visual_score")
        top3_txt = _extract_top3(text_c, "text_score")

        # If LLM rerank picked a title, track it as well
        llm_rerank = ident.get("llm_rerank") or {}
        llm_title = llm_rerank.get("best_title", "") if isinstance(llm_rerank, dict) else ""

        pred_claim, pred_verdict = _pick_main_claim_result(data.get("claims_verification", []))
        errors_dict = data.get("errors", {})
        errors_str = "; ".join(f"{k}: {v}" for k, v in errors_dict.items()) if errors_dict else ""

        true_title = row.get("true_title", "").strip()
        true_type = row.get("true_type", "").strip()
        claim_label = row.get("claim_label", "").strip()

        comb_titles = [c["title"] for c in top3_comb]
        vis_titles = [c["title"] for c in top3_vis]
        txt_titles = [c["title"] for c in top3_txt]

        has_title = normalize_title(true_title) not in ("", "none") and true_type.lower() != "none"
        top1_ok = is_title_match(comb_titles[0], true_title) if (has_title and comb_titles) else ""
        top3_ok = any(is_title_match(t, true_title) for t in comb_titles) if has_title else ""
        claim_ok = (
            (normalize_claim_label(pred_verdict) == normalize_claim_label(claim_label))
            if claim_label
            else ""
        )

        results.append({
            "file": fname,
            "mode": mode_name,
            "true_title": true_title,
            "true_type": true_type,
            "main_claim": row.get("main_claim", "").strip(),
            "claim_label": claim_label,
            "top1_title": top3_comb[0]["title"] if len(top3_comb) > 0 else "",
            "top1_score": top3_comb[0]["score"] if len(top3_comb) > 0 else 0.0,
            "top2_title": top3_comb[1]["title"] if len(top3_comb) > 1 else "",
            "top2_score": top3_comb[1]["score"] if len(top3_comb) > 1 else 0.0,
            "top3_title": top3_comb[2]["title"] if len(top3_comb) > 2 else "",
            "top3_score": top3_comb[2]["score"] if len(top3_comb) > 2 else 0.0,
            "llm_rerank_title": llm_title,
            "visual_top1": top3_vis[0]["title"] if len(top3_vis) > 0 else "",
            "text_top1": top3_txt[0]["title"] if len(top3_txt) > 0 else "",
            "combined_titles": comb_titles,
            "visual_titles": vis_titles,
            "text_titles": txt_titles,
            "top1_correct": top1_ok,
            "top3_correct": top3_ok,
            "pred_claim": pred_claim,
            "pred_verdict": pred_verdict,
            "claim_correct": claim_ok,
            "runtime_seconds": runtime,
            "errors": errors_str,
        })
        gc.collect()

    return results, skipped


def write_results_csv(rows: List[Dict[str, Any]], out_path: Path) -> None:
    """Write per-video evaluation results to CSV (serializing list fields as JSON)."""
    fieldnames = [
        "file", "mode", "true_title", "true_type", "main_claim", "claim_label",
        "top1_title", "top1_score", "top2_title", "top2_score", "top3_title", "top3_score",
        "llm_rerank_title", "visual_top1", "text_top1",
        "top1_correct", "top3_correct",
        "pred_claim", "pred_verdict", "claim_correct",
        "runtime_seconds", "errors",
        "combined_titles", "visual_titles", "text_titles",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            serial = dict(r)
            for k in ("combined_titles", "visual_titles", "text_titles"):
                serial[k] = json.dumps(serial.get(k, []))
            writer.writerow(serial)


def load_results_csv(path: Path) -> List[Dict[str, Any]]:
    """Load saved results CSV back into row dicts for comparison."""
    if not path.exists():
        return []
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            for k in ("combined_titles", "visual_titles", "text_titles"):
                try:
                    r[k] = json.loads(r.get(k, "[]"))
                except Exception:
                    r[k] = []
            try:
                r["runtime_seconds"] = float(r.get("runtime_seconds", 0.0))
            except Exception:
                r["runtime_seconds"] = 0.0
            rows.append(r)
    return rows


def plot_accuracy_chart(metrics: Dict[str, Any], out_path: Path) -> None:
    """Save bar chart eval/accuracy.png comparing Visual, Text, Combined, and Claims."""
    ident = metrics["identification"]
    claims = metrics["claims"]

    labels = ["Visual\nTop-1", "Visual\nTop-3", "Text\nTop-1", "Text\nTop-3", "Combined\nTop-1", "Combined\nTop-3", "Claim\nVerdict"]
    values = [
        ident["visual"]["top1_acc"] * 100.0,
        ident["visual"]["top3_acc"] * 100.0,
        ident["text"]["top1_acc"] * 100.0,
        ident["text"]["top3_acc"] * 100.0,
        ident["combined"]["top1_acc"] * 100.0,
        ident["combined"]["top3_acc"] * 100.0,
        claims["accuracy"] * 100.0,
    ]
    colors = ["#5B8FF9", "#91B5FF", "#5AD8A6", "#96E8C6", "#5D7092", "#8C9DB8", "#F6BD16"]

    fig, ax = plt.subplots(figsize=(9, 4.8))
    bars = ax.bar(labels, values, color=colors, edgecolor="#333333", linewidth=0.6)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title(f"Reel Info Assistant Evaluation (n={metrics['evaluated_count']} videos)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 2.0,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def write_report_md(
    metrics: Dict[str, Any],
    mode_name: str,
    skipped_count: int,
    out_path: Path,
    compare_metrics: Optional[Dict[str, Any]] = None,
    compare_mode_name: Optional[str] = None,
) -> None:
    """Write eval/report.md with accuracy, ablation, confusion matrix, runtime, and failures."""
    n = metrics["evaluated_count"]
    ident = metrics["identification"]
    claims = metrics["claims"]
    rt = metrics["runtime"]
    failures = metrics["failures"]

    lines = [
        f"# Evaluation Report (`{mode_name}` mode)",
        "",
        f"- **Videos evaluated:** {n}",
        f"- **Missing videos skipped:** {skipped_count}",
        "",
    ]

    if n < 5:
        lines.extend([
            f"> **Warning:** Only {n} video(s) were evaluated (fewer than 5). "
            "Add more test reels to `eval/videos/` and label them in `eval/labels.csv` before trusting these results.",
            "",
        ])

    lines.extend([
        "## 1. Identification Accuracy & Ablation",
        "",
        f"Evaluated on **{ident['total']}** video(s) with a labeled `true_title`.",
        "",
        "| Mode | Top-1 Accuracy | Top-3 Accuracy |",
        "| --- | ---: | ---: |",
        f"| Visual only | {ident['visual']['top1_acc']*100:.1f}% ({ident['visual']['top1_hits']}/{ident['total']}) | {ident['visual']['top3_acc']*100:.1f}% ({ident['visual']['top3_hits']}/{ident['total']}) |",
        f"| Text only | {ident['text']['top1_acc']*100:.1f}% ({ident['text']['top1_hits']}/{ident['total']}) | {ident['text']['top3_acc']*100:.1f}% ({ident['text']['top3_hits']}/{ident['total']}) |",
        f"| **Combined** | **{ident['combined']['top1_acc']*100:.1f}% ({ident['combined']['top1_hits']}/{ident['total']})** | **{ident['combined']['top3_acc']*100:.1f}% ({ident['combined']['top3_hits']}/{ident['total']})** |",
        "",
        "## 2. Claim Verdict Agreement",
        "",
        f"- **Agreement:** {claims['correct']}/{claims['total']} ({claims['accuracy']*100:.1f}%)",
        "",
        "### Confusion Matrix (rows = true label, cols = predicted verdict)",
        "",
    ])

    classes = claims["classes"]
    cm = claims["confusion_matrix"]
    lines.append("| True \\ Pred | " + " | ".join(classes) + " |")
    lines.append("| --- | " + " | ".join(["---:"] * len(classes)) + " |")
    for t in classes:
        row_vals = " | ".join(str(cm[t][p]) for p in classes)
        lines.append(f"| {t} | {row_vals} |")

    lines.extend([
        "",
        "## 3. Runtime",
        "",
        f"- **Average runtime:** {rt['avg_seconds']:.2f}s",
        f"- **Max runtime:** {rt['max_seconds']:.2f}s",
        "",
        "## 4. Failures",
        "",
    ])

    if failures:
        for f_item in failures:
            joined = "; ".join(f_item["reasons"])
            lines.append(f"- `{f_item['file']}`: {joined}")
    else:
        lines.append("No failures recorded on the evaluated videos.")

    if compare_metrics and compare_mode_name:
        ci = compare_metrics["identification"]
        cc = compare_metrics["claims"]
        crt = compare_metrics["runtime"]
        lines.extend([
            "",
            f"## 5. Comparison: `{mode_name}` vs `{compare_mode_name}`",
            "",
            f"| Metric | {mode_name} | {compare_mode_name} |",
            "| --- | ---: | ---: |",
            f"| Combined Top-1 | {ident['combined']['top1_acc']*100:.1f}% | {ci['combined']['top1_acc']*100:.1f}% |",
            f"| Combined Top-3 | {ident['combined']['top3_acc']*100:.1f}% | {ci['combined']['top3_acc']*100:.1f}% |",
            f"| Claim Agreement | {claims['accuracy']*100:.1f}% | {cc['accuracy']*100:.1f}% |",
            f"| Avg Runtime | {rt['avg_seconds']:.2f}s | {crt['avg_seconds']:.2f}s |",
        ])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Reel Info Assistant pipeline.")
    parser.add_argument("--labels", type=Path, default=ROOT / "eval" / "labels.csv")
    parser.add_argument("--videos-dir", type=Path, default=ROOT / "eval" / "videos")
    parser.add_argument("--no-llm", action="store_true", help="Disable Gemini LLM rerank and verifier (local NLI only)")
    parser.add_argument("--compare", action="store_true", help="Run both with-LLM and --no-llm and compare")
    args = parser.parse_args()

    eval_dir = ROOT / "eval"
    results_csv = eval_dir / "results.csv"
    results_llm_csv = eval_dir / "results_llm.csv"
    results_no_llm_csv = eval_dir / "results_no_llm.csv"
    report_md = eval_dir / "report.md"
    accuracy_png = eval_dir / "accuracy.png"

    if args.compare:
        rows_llm, skipped = evaluate_dataset(args.labels, args.videos_dir, use_llm=True)
        write_results_csv(rows_llm, results_llm_csv)
        rows_no_llm, _ = evaluate_dataset(args.labels, args.videos_dir, use_llm=False)
        write_results_csv(rows_no_llm, results_no_llm_csv)
        write_results_csv(rows_llm, results_csv)

        m_llm = compute_all_metrics(rows_llm)
        m_no_llm = compute_all_metrics(rows_no_llm)
        write_report_md(m_llm, "llm", skipped, report_md, compare_metrics=m_no_llm, compare_mode_name="no-llm")
        plot_accuracy_chart(m_llm, accuracy_png)
        evaluated_count = m_llm["evaluated_count"]
    else:
        use_llm = not args.no_llm
        mode_name = "llm" if use_llm else "no-llm"
        rows, skipped = evaluate_dataset(args.labels, args.videos_dir, use_llm=use_llm)
        write_results_csv(rows, results_csv)
        write_results_csv(rows, results_llm_csv if use_llm else results_no_llm_csv)

        metrics = compute_all_metrics(rows)
        other_csv = results_no_llm_csv if use_llm else results_llm_csv
        other_name = "no-llm" if use_llm else "llm"
        other_metrics = compute_all_metrics(load_results_csv(other_csv)) if other_csv.exists() else None

        write_report_md(metrics, mode_name, skipped, report_md, compare_metrics=other_metrics, compare_mode_name=other_name)
        plot_accuracy_chart(metrics, accuracy_png)
        evaluated_count = metrics["evaluated_count"]

    print(f"\n[done] Wrote {results_csv}, {report_md}, and {accuracy_png}", flush=True)
    if evaluated_count < 5:
        print(
            f"[warning] Only {evaluated_count} video(s) exist/were evaluated (< 5). "
            "Please add more test reels to eval/videos/ before trusting these results.",
            flush=True,
        )


if __name__ == "__main__":
    main()
