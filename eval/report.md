# Evaluation Report (`no-llm` mode)

- **Videos evaluated:** 0
- **Missing videos skipped:** 10

> **Warning:** Only 0 video(s) were evaluated (fewer than 5). Add more test reels to `eval/videos/` and label them in `eval/labels.csv` before trusting these results.

## 1. Identification Accuracy & Ablation

Evaluated on **0** video(s) with a labeled `true_title`.

| Mode | Top-1 Accuracy | Top-3 Accuracy |
| --- | ---: | ---: |
| Visual only | 0.0% (0/0) | 0.0% (0/0) |
| Text only | 0.0% (0/0) | 0.0% (0/0) |
| **Combined** | **0.0% (0/0)** | **0.0% (0/0)** |

## 2. Claim Verdict Agreement

- **Agreement:** 0/0 (0.0%)

### Confusion Matrix (rows = true label, cols = predicted verdict)

| True \ Pred | supported | contradicted | not enough info | none |
| --- | ---: | ---: | ---: | ---: |
| supported | 0 | 0 | 0 | 0 |
| contradicted | 0 | 0 | 0 | 0 |
| not enough info | 0 | 0 | 0 | 0 |
| none | 0 | 0 | 0 | 0 |

## 3. Runtime

- **Average runtime:** 0.00s
- **Max runtime:** 0.00s

## 4. Failures

No failures recorded on the evaluated videos.

## 5. Comparison: `no-llm` vs `llm`

| Metric | no-llm | llm |
| --- | ---: | ---: |
| Combined Top-1 | 0.0% | 0.0% |
| Combined Top-3 | 0.0% | 0.0% |
| Claim Agreement | 0.0% | 0.0% |
| Avg Runtime | 0.00s | 0.00s |
