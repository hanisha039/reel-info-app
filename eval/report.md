# Evaluation Report (`llm` mode)

- **Videos evaluated:** 6
- **Missing videos skipped:** 11

## 1. Identification Accuracy & Ablation

Evaluated on **5** video(s) with a labeled `true_title`.

| Mode | Top-1 Accuracy | Top-3 Accuracy |
| --- | ---: | ---: |
| Visual only | 20.0% (1/5) | 20.0% (1/5) |
| Text only | 20.0% (1/5) | 20.0% (1/5) |
| **Combined** | **20.0% (1/5)** | **20.0% (1/5)** |

## 2. Claim Verdict Agreement

- **Agreement:** 4/6 (66.7%)

### Confusion Matrix (rows = true label, cols = predicted verdict)

| True \ Pred | supported | contradicted | not enough info | none |
| --- | ---: | ---: | ---: | ---: |
| supported | 0 | 0 | 0 | 0 |
| contradicted | 0 | 0 | 1 | 0 |
| not enough info | 0 | 0 | 0 | 0 |
| none | 0 | 0 | 1 | 4 |

## 3. Runtime

- **Average runtime:** 28.82s
- **Max runtime:** 77.46s

## 4. Failures

- `jujutsu_kaisen_1.mp4`: Identification miss (expected 'Jujutsu Kaisen', got 'The Greatest Estate Developer')
- `lord_of_the_mysteries_1.mp4`: Identification miss (expected 'Lord of the Mysteries', got 'The Sound of Magic: Annarasumanara')
- `solo_leveling_1.mp4`: Pipeline error: speech: Video has no audio track.
- `villainess_blind_date_1.jpg`: Identification miss (expected 'The Villainess's Blind Date Is Too Perfect', got 'Rurales')
- `vampire_squid_fact_1.jpg`: Claim mismatch (expected 'contradicted', got 'not enough info')
- `the_hour_after_midnight_1.mp4`: Identification miss (expected 'The Hour After Midnight', got 'The Queen of Flow'); Claim mismatch (expected 'none', got 'not enough info')

## 5. Comparison: `llm` vs `no-llm`

| Metric | llm | no-llm |
| --- | ---: | ---: |
| Combined Top-1 | 20.0% | 20.0% |
| Combined Top-3 | 20.0% | 20.0% |
| Claim Agreement | 66.7% | 66.7% |
| Avg Runtime | 28.82s | 40.91s |
