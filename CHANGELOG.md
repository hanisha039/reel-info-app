# Changelog

All notable changes to this project are documented here.

## [Unreleased]
- Task C: Added `src/ask.py`, `ask_assistant()` in `src/pipeline.py`, Tab `5 – Ask` chat UI (with suggested questions, Clear chat, pre-upload general Q&A, source links, medical/legal disclaimer, and optional Gemini Google Search grounding toggle in sidebar), local `all-MiniLM-L6-v2` fallback, and mocked unit tests in `tests/test_ask.py`.
- Task B: Added multi-source title info panel (`src/info_sources.py`, `get_title_info` in `src/pipeline.py`, and Tab 2 info card in `app.py`) using Wikipedia REST, Wikidata, AniList, Jikan (rate-limited), TMDB (with attribution), Open Library, Google Books, plain search links, `data/cache/info_panel_cache.json`, optional Gemini source-tagged summary, and mocked unit tests in `tests/test_info_sources.py`.
- Task A: Added `classify_content_type()` (combining text cues, zero-shot OpenCLIP prompts, and candidate types), Open Library / Google Books / AniList Manga APIs with content-type-aware routing, content-type chip in Tab 2, and mocked unit tests in `tests/test_identify.py`.
- Task 11: Final polish — updated `README.md` with Mermaid architecture diagram, real `eval/report.md` results table, and limitations/ethics; added `docs/DEMO_SCRIPT.md` and `docs/VIVA_QA.md`; verified clean `pip install -r requirements.txt` in a fresh temporary venv.
- Added Photo (`analyze_image`) and Link (`analyze_link`) input options alongside Upload a Video in `app.py` and `src/pipeline.py`, including image EXIF provenance checks (`extract_image_provenance`) and unit tests (`tests/test_photo_link.py`).
- Task 10: Evaluation harness (`scripts/run_eval.py`, `src/eval_metrics.py`, `eval/labels.csv`) measuring Top-1/Top-3 identification accuracy, visual vs text vs combined ablation, claim verdict agreement & confusion matrix, runtime stats, `--no-llm` comparison mode, and `eval/accuracy.png` bar chart, with unit tests in `tests/test_eval.py`.
- Task 9: Manipulation check baseline (`src/manipulation.py`) with three-part workflow: (A) synthetic-media detection using OpenCV Haar cascade for zero-download face detection and an open-weights Vision Transformer classifier (`dima806/deepfake_vs_real_image_detection`), reporting uncertainty signals (`possible synthetic-media signal: 0.xx`) rather than binary labels; (B) container and codec provenance inspection via PyAV highlighting missing recording device or GPS metadata, with safe fallback notice ("No provenance data found. This does not mean the video is fake."); (C) context helper with keyframe downloads and manual reverse search guidance (Google Lens, TinEye, Yandex, InVID-WeVerify) plus reliable source synthesis from Tab 3. Added top warning banner on detector reliability and unit tests with mocked classifier (`tests/test_manipulation.py`, 58/58 tests passing).
- Task 8C: Evidence filtering and verification safety overhaul: keyword-based search queries (`build_search_query`), passage sentence similarity ranking using `all-MiniLM-L6-v2`, multi-source agreement rule (requires $\ge 2$ independent agreeing sources for supported/contradicted verdicts), safe fallback conflict resolution, UI metric rename to "NLI Score" with explanatory caption, and automated benchmark evaluation (`scripts/eval_claims.py` and `eval/claims_labeled.csv`).
- Task 8B: Offline local claim verification using HuggingFace cross-encoder NLI (`cross-encoder/nli-deberta-v3-small`), heuristic factual claim extractor fallback when `GEMINI_API_KEY` is absent, and sidebar Verifier Mode selector (Gemini / Local NLI) in Tab 3 with full multi-source evidence citations and fail-safe notices. Verified with `scripts/check_task8b.py` and unit tests in `tests/test_verify.py` and `tests/test_claims.py` (47/47 tests passing).

## [0.1.0] - 2026-11-29
- **Milestone 1 (50%)**: End-to-end title identification confirmed working.
- Fixed false-positive text matches: added `_NOISE_WORDS` filter in `extract_promising_phrases()` (removes generic OCR labels like "MANHWA", "RECOMMENDATION", "FOLLOW") and raised `partial_ratio` minimum phrase length from 4 to 8 characters.
- Added `tests/test_milestone_checks.py` with two integration tests: (1) Solo Leveling reel → title in top 3 with working AniList link at High confidence; (2) generic colour-block clip → confidence Low or Not sure, score < 0.50.
- Created `scripts/make_popular_reel.py` and `sample_videos/test_clip_popular.mp4` (4-second Solo Leveling benchmark reel with on-screen text `SOLO LEVELING` and `#sololeveling`).
- Updated `README.md`: Entity Identification feature marked live (was "Upcoming").
- Full test suite: **35/35 passed** in 72.8 s.

## [0.0.9] - 2026-11-26
- Task 7: Complete multimodal identification pipeline ("What is this?"): added `text_candidates` in `src/identify.py` with rapidfuzz fuzzy matching against reference library titles/alt-titles, query phrase extraction (hashtags, handles, quotes, OCR lines), and cached external searches (Wikipedia, TMDB, Jikan/AniList) in `data/cache/external_search.json`. Implemented `combine()` with configurable visual/text weights and multimodal agreement bonus, returning confidence labels (High/Medium/Low/Not sure) and evidence 'why' strings. Created `src/llm.py` with official Google Gemini Python SDK (`google-genai`, `gemini-2.5-flash`) for optional AI re-ranking. Upgraded Streamlit Tab 2 with rich result cards, uncertain guess fallback banner, scoring expander, and sidebar Gemini toggle. Added 6 unit tests with full network and SDK mocking (33/33 total tests passing).

## [0.0.8] - 2026-11-26
- Added on-screen text and speech translation module (`src/translator.py`), supporting automatic translation of scanned video text into 27+ preferred Indian and Foreign languages, with live interactive translation controls in Streamlit Tab 1 and unit tests.

## [0.0.7] - 2026-11-26
- Task 6: Visual matching module (`src/identify.py`) with cached library loader, BGR-to-RGB OpenCLIP frame embeddings, and multi-frame FAISS similarity scoring. Integrated into `src/pipeline.py` with fail-safe error handling ("build the library first"), added top-5 candidate table to Streamlit Tab 2, created `scripts/make_clip_from_image.py` generating clean & hard benchmark reels, and added 6 unit tests with fake indices.

## [0.0.6] - 2026-11-25
- Task 5: Reference library builder (`scripts/build_library.py`) with TMDB and Jikan/AniList ingestion, image downloader with caching/resuming, OpenCLIP (`ViT-B-32`, `laion2b_s34b_b79k`) embeddings, and FAISS vector index. Added dependencies (`open_clip_torch`, `faiss-cpu`, `requests`, `tqdm`), TMDB attribution in README, and tested `--limit 20`.

## [0.0.5] - 2026-11-24
- Task 4: Checkpoint — full test suite verification (9/9 pytest passing), zero-to-hero Windows setup guide, folder map, usage instructions, known limits documentation, and multi-language support (Indian and Foreign languages for ASR and OCR).

## [0.0.4] - 2026-11-15
- Task 3: On-screen text recognition with EasyOCR (src/ocr.py), pipeline OCR integration, Hindi/English language toggle, Streamlit OCR table, and unit tests with mock reader.

## [0.0.3] - 2026-11-15
- Task 2: Speech to text with faster-whisper (src/asr.py), pipeline speech step with error recovery, sidebar model selector with st.cache_resource, and unit tests with fake model.

## [0.0.2] - 2026-11-15
- Task 1: video upload + keyframe extraction (video_utils.py, pipeline.py, app.py); test clip generator; 3 pytest tests all passing.

## [0.0.1] - 2026-11-15
- Task 0: Clean project setup — folder structure, venv (Python 3.12), .gitignore, all source stubs, requirements.txt, PROJECT_CONTEXT.md, initial git commit.
