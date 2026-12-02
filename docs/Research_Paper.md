# Reel Info Assistant: A Local-First Multimodal Pipeline for Short-Video Identification, Claim Verification, and Manipulation Signal Analysis

**Author:** Hanisha (Roll No. 28240620, Group No. 51)  
**Supervisor:** Ms. Neha Sharma (Assistant Professor, Department of CSE – AI&ML)  
**Affiliation:** Panipat Institute of Engineering & Technology, Samalkha, Panipat, Haryana, India (Affiliated to Kurukshetra University, Kurukshetra)  

---

## Abstract

Short-form vertical videos shared on Instagram Reels, YouTube Shorts, and messaging platforms frequently omit source credits, strip container metadata during re-encoding, and circulate unverified factual claims. Existing consumer tools address only isolated parts of this problem: reverse image search inspects single frames, media databases require knowing a title beforehand, and manual fact-checking portals cover only major viral stories. This paper presents **Reel Info Assistant**, a modular Python 3.12 and Streamlit system that inspects short videos, photos, and public links across five stages: (1) signal extraction using OpenCV keyframe deduplication, `faster-whisper` speech recognition, and multi-script `EasyOCR`; (2) multimodal title identification combining `OpenCLIP` (`ViT-B-32`) + `FAISS` visual similarity with `rapidfuzz` text matching and zero-shot content-type classification; (3) multi-source title aggregation from seven official public APIs (Wikipedia, Wikidata, AniList, Jikan, TMDB, Open Library, and Google Books) without web scraping; (4) sentence-level evidence retrieval from Wikipedia and PubMed ranked by `all-MiniLM-L6-v2` and verified using an offline NLI cross-encoder (`cross-encoder/nli-deberta-v3-small`) with a two-source agreement rule; and (5) synthetic-media face-crop signal analysis (`dima806/deepfake_vs_real_image_detection`), PyAV/EXIF provenance inspection, and a grounded Q&A chat assistant. All core machine learning steps run locally on CPU without mandatory external LLM keys, and the codebase passes 82 automated unit and integration tests under `pytest`.

**Index Terms:** Multimodal Retrieval, OpenCLIP, FAISS, Natural Language Inference, Fact Verification, Deepfake Signal Detection, Short-Form Video Analysis.

---

## I. Introduction

Short-form video clips are easy to download, crop, re-caption, and forward across platforms. During re-encoding, platforms routinely strip camera make, model, and GPS metadata from the video container. Uploaders also replace original dialogue with music, overlay translated subtitles, or crop out watermarks. As a result, a viewer watching a 15-second clip often wants to know three things: which movie, anime, manhwa, or book the clip belongs to; whether a factual claim spoken or shown on screen is accurate; and whether there are signs that the clip was edited or AI-generated.

Single-modality tools fail on common real-world reels. Silent anime edits or manhwa panel reels contain no spoken dialogue, causing speech-only search to fail. Conversely, talking-head reels making scientific or health claims share no visual similarity with entertainment posters, making visual-only matching useless. Furthermore, sending raw video frames directly to a commercial large language model (LLM) hides intermediate reasoning, requires paid API keys, and risks hallucinating episode numbers or citations.

To address these gaps, we built **Reel Info Assistant** with three design rules:
1. **Local-first ML execution:** Keyframe extraction, ASR, OCR, visual embeddings, sentence similarity ranking, NLI verification, and synthetic-media scoring run in local Python modules (`src/`) on CPU.
2. **Official-API-only compliance:** External metadata comes strictly from documented public endpoints (Wikipedia REST, Wikidata, AniList GraphQL, Jikan v4, TMDB v3, Open Library, Google Books, and PubMed) with disk caching, timeouts, and rate limiting. Sites without public APIs (such as Crunchyroll or Google Search) are linked only via plain search URLs.
3. **Explicit uncertainty:** Missing fields return `"not found"`, factual verdicts require at least two independent agreeing sources (`MIN_AGREEING_SOURCES = 2`), and deepfake scores are framed as probabilistic signals (`possible synthetic-media signal: 0.xx`) rather than binary `TRUE` or `FAKE` labels.

---

## II. Related Work

**Contrastive Vision-Language Models:** Radford et al. [1] introduced CLIP, demonstrating that jointly training image and text encoders via contrastive learning enables zero-shot classification and cross-modal retrieval. In our system, `OpenCLIP` (`ViT-B-32` pretrained on `laion2b_s34b_b79k`) serves both for frame-to-poster `FAISS` search [2] and zero-shot content-type classification across six media categories.

**Dense Passage Retrieval and Fact Verification:** Reimers and Gurevych [3] proposed Sentence-BERT (`all-MiniLM-L6-v2`) for fast cosine-similarity ranking of text passages. Thorne et al. [4] formalized claim verification in FEVER as retrieving evidence sentences and predicting entailment, contradiction, or neutral. Combining `all-MiniLM-L6-v2` sentence filtering with `cross-encoder/nli-deberta-v3-small` [5] prevents long, irrelevant Wikipedia introductions from skewing NLI predictions.

**Speech Recognition and Media Forensics:** Radford et al. [6] showed that Whisper generalizes across 99+ languages under background noise. Using CTranslate2-quantized `faster-whisper` enables offline CPU transcription. For synthetic-media inspection, fine-tuned Vision Transformers trained on real and GAN-generated faces (such as `dima806/deepfake_vs_real_image_detection`) provide a lightweight baseline signal, though social media compression remains a known limitation.

---

## III. System Architecture and Methodology

The application separates presentation from machine learning logic: `app.py` renders the 5-tab Streamlit interface and calls only facade functions in `src/pipeline.py`, which orchestrates 14 modules inside `src/`. Every step runs inside isolated `try/except` blocks and records non-fatal errors in `data["errors"]` so partial failures never crash the UI.

### A. Signal Extraction (Tab 1)
1. **Keyframe Deduplication (`src/video_utils.py`):** Candidate frames sampled along the video are shrunk to 32x32 grayscale thumbnails and compared by mean absolute pixel difference (`min_change = 3.0`), retaining up to `max_frames` diverse frames.
2. **Multilingual ASR (`src/asr.py`):** `faster-whisper` (`tiny` / `base` / `small`) transcribes audio with VAD filtering and handles silent reels (`IndexError` on missing audio stream) gracefully.
3. **Multi-Script OCR (`src/ocr.py`, `src/translator.py`):** Because EasyOCR raises errors when incompatible scripts (e.g., Hindi and Japanese) share one reader, `MultiScriptOCRReader` groups compatible languages—each paired with English—and deduplicates overlapping text lines before optional translation.

### B. Multimodal Title Identification and Info Panel (Tab 2)
1. **Visual and Text Fusion (`src/identify.py`):** Keyframes are converted from BGR to RGB, L2-normalized with `OpenCLIP`, and queried against a local `FAISS` `IndexFlatIP` index (`data/library/images.index`). In parallel, `text_candidates()` extracts phrases from OCR and speech, filters generic noise words (e.g., `"MANHWA"`, `"FOLLOW"`), and matches against local titles (`rapidfuzz`) plus cached external APIs. `combine()` computes:
   $$S_{\text{final}} = 0.55 \, S_{\text{visual}} + 0.45 \, S_{\text{text}} + 0.10 \, \mathbb{I}[\text{both agree}]$$
   mapping scores to `High (>= 0.70)`, `Medium (>= 0.50)`, `Low (>= 0.35)`, and `Not sure (< 0.35)`.
2. **Content-Type Classification (`classify_content_type`):** Combines keyword cues (`0.35`), zero-shot OpenCLIP frame probabilities (`0.40`), and candidate types (`0.25`) across `anime`, `movie`, `tv_show`, `manhwa_manga_webtoon`, `book`, and `other_video`.
3. **Multi-Source Info Panel (`src/info_sources.py`):** When a candidate is selected or reaches `High` confidence, `gather_title_info()` queries Wikipedia and Wikidata plus type-specific APIs (AniList + Jikan for anime/manga, TMDB for movies/TV, Open Library + Google Books for books). Results are cached in `data/cache/info_panel_cache.json`, conflicting values (such as release years) are preserved side by side, and missing fields explicitly report `"not found"`.

### C. Claim Verification (Tab 3)
`src/claims.py` extracts checkable claims and normalizes spoken numbers (e.g., `"one hundred"` to `"100"`). `src/evidence.py` queries Wikipedia (and PubMed for health claims) with `HTTP 429` exponential backoff, and `src/similarity.py` retains only the top 3 sentences per article exceeding `EVIDENCE_SIMILARITY_THRESHOLD = 0.42`. `src/verify.py` scores each sentence with `cross-encoder/nli-deberta-v3-small` (or optional Gemini) and requires `MIN_AGREEING_SOURCES = 2` before returning `supported` or `contradicted`; conflicting or sparse evidence yields `not enough info`.

### D. Manipulation Signals and Grounded Q&A (Tabs 4 & 5)
In `src/manipulation.py`, OpenCV Haar cascades crop the largest detected face (with 15% margin) for `dima806/deepfake_vs_real_image_detection`, while PyAV and Pillow inspect container and EXIF metadata. In `src/ask.py`, `answer_question()` builds source-tagged passages from the current video and public APIs, ranks them with `all-MiniLM-L6-v2`, and answers via text-only Gemini (with optional `types.GoogleSearch` grounding) or a top-3 local passage fallback when `GEMINI_API_KEY` is absent. Health and legal queries automatically append `"This is not medical or legal advice."`

---

## IV. Implementation and API Compliance

All external integrations follow documented limits:
- **Jikan v4 Rate Limiting:** `_jikan_rate_limit()` uses a `threading.Lock` and `time.monotonic()` to enforce a minimum `0.35s` interval between requests (within Jikan's 3 req/s limit).
- **Attribution and No Scraping:** Wikipedia/Wikidata requests send a descriptive `User-Agent`, TMDB responses display the required TMDB non-endorsement notice, and Crunchyroll/Google are linked solely via plain `urllib.parse.quote_plus` search URLs.
- **Dependency Stability:** `requirements.txt` pins `av<19` (preventing `faster-whisper` stream breakage) and `opencv-python-headless<5` (preserving `cv2.data.haarcades` without GUI conflicts).

---

## V. Experimental Results and Verification

We verified the system using both automated unit/integration tests and live verification runs on CPU (Python 3.12.10, Windows 11).

### A. Automated Test Suite
Running `pytest` across all 14 test files in `tests/` (covering mocked APIs, `HTTP 429` / timeout handling, missing audio tracks, manipulation checks, photo/link flows, and Ask box fallbacks) resulted in **82 passed tests** (`0` failures).

### B. Live OpenCLIP Zero-Shot Frame Classification (`fps=0.5`)
Frames extracted via `imageio_ffmpeg` at `fps=0.5` were evaluated with `_score_clip_content_type()` (`ViT-B-32`):

| Sample Reel | Frames (`fps=0.5`) | Aggregated Label | Aggregated Confidence |
| --- | --- | --- | --- |
| `WhatsApp Video 2026-11-30 at 17.59.45.mp4` | 5 | `anime` | `0.6899` |
| `WhatsApp Video 2026-11-30 at 18.00.12.mp4` | 19 | `manhwa_manga_webtoon` | `0.4745` |
| `test_clip_clean2.mp4` | 10 | `anime` | `0.6493` |

### C. Live API and Fallback Observations
- **Open Library (`"Atomic Habits"`):** Returned `200 OK` (`215` hits), extracting `"Atomic Habits"` (`2016`, `James Clear`) and cover URL.
- **AniList Manga (`"Berserk"`):** Returned `200 OK`, extracting `"Berserk"` (`1989`, `manga`, `anilist.co/manga/30002`).
- **Google Books (`"Atomic Habits"`):** Returned `HTTP 429` (`Quota exceeded` on shared unauthenticated quota). `query_google_books_search()` returned `[]` without crashing, and `text_candidates()` fell back cleanly to Open Library and Wikipedia (6 candidates).
- **Task C Ask Fallback (no `GEMINI_API_KEY`):** Querying `"What is this video about?"` with Attack on Titan context returned top-3 `all-MiniLM-L6-v2` ranked passages with clickable AniList URLs; querying `"Is drinking hot water a medical cure for fever?"` appended the medical/legal disclaimer.

### D. Benchmark Dataset Status
The evaluation harness (`scripts/run_eval.py`) computes Top-1/Top-3 accuracy, visual-vs-text ablation, and claim confusion matrices from `eval/labels.csv`. Currently, `eval/report.md` records `0/0 (0.0%)` because `eval/videos/` awaits user-supplied labeled reels (`5–20` recommended).

---

## VI. Limitations and Future Work

1. **CPU Latency:** Running Whisper, EasyOCR, OpenCLIP, and ViT sequentially on CPU takes ~15–45 seconds per clip on cold runs. Adding a CUDA GPU toggle and batched frame inference will reduce latency.
2. **Public API Throttling:** Keyless Google Books and repeated Wikipedia/Wikidata bursts can trigger `HTTP 429`. Adding exponential backoff in `src/info_sources.py` (mirroring `src/evidence.py`) will improve live resilience.
3. **End-to-End Benchmark:** Populating `eval/videos/` with 20+ labeled reels across all six content types and running `scripts/run_eval.py --compare` is planned next to measure full identification and claim-verification accuracy.

---

## VII. Conclusion

Reel Info Assistant demonstrates that open-weights vision, speech, embedding, and NLI models can be combined with official public APIs in a local-first Python pipeline to inspect short-form media transparently. By separating UI from ML logic, caching external lookups, and surfacing uncertainty rather than overconfident labels, the system provides a reliable foundation for both everyday media discovery and academic evaluation.

---

## References

[1] A. Radford et al., "Learning Transferable Visual Models From Natural Language Supervision," in *Proc. ICML*, 2021.  
[2] J. Johnson, M. Douze, and H. Jégou, "Billion-scale similarity search with GPUs," *IEEE Trans. Big Data*, 2019.  
[3] N. Reimers and I. Gurevych, "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks," in *Proc. EMNLP*, 2019.  
[4] J. Thorne, A. Vlachos, C. Christodoulopoulos, and A. Mittal, "FEVER: a Large-scale Dataset for Fact Extraction and VERification," in *Proc. NAACL*, 2018.  
[5] P. He, J. Gao, and W. Chen, "DeBERTaV3: Improving DeBERTa using ELECTRA-Style Pre-Training with Gradient-Disentangled Embedding Sharing," in *Proc. ICLR*, 2021.  
[6] A. Radford et al., "Robust Speech Recognition via Large-Scale Weak Supervision," OpenAI Technical Report, 2022.  
[7] Wikipedia REST API v1, Wikidata Action API, AniList GraphQL, Jikan v4, TMDB v3, Open Library, and Google Books Official Developer Documentation.
