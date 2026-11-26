# Changelog

All notable changes to this project are documented here.

## [Unreleased]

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
