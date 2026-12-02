# Reel Info Assistant

**Reel Info Assistant** is a multimodal Machine Learning pipeline and Streamlit web app for analyzing short-form reels, photos, and public links.

Upload a video, upload a photo/screenshot, or paste a public URL to get four tabs of results:
1. **1 – Signals**: Scene keyframes (`OpenCV`), speech transcript with timestamps (`faster-whisper`), and on-screen text (`EasyOCR`) with optional instant translation.
2. **2 – What is this?**: Identifies the movie, TV show, anime, manhwa, or book by fusing `OpenCLIP` (`ViT-B-32`) + `FAISS` visual search with `rapidfuzz` text matching, external fallbacks (TMDB, Wikipedia, Jikan/AniList), and optional Gemini re-ranking.
3. **3 – Is it accurate?**: Extracts checkable factual claims, retrieves passage-level evidence (Wikipedia, PubMed for health claims) ranked by `all-MiniLM-L6-v2`, and verifies each claim using either Gemini or an offline Local NLI cross-encoder (`cross-encoder/nli-deberta-v3-small`).
4. **4 – Manipulation check**: Runs a face-crop / full-frame synthetic-media signal check (`dima806/deepfake_vs_real_image_detection`), inspects container/EXIF provenance metadata, and provides keyframe downloads for manual reverse image search.

---

## Architecture

```mermaid
flowchart LR
    A["Upload Video / Photo / Link"] --> B["Keyframes (OpenCV)"]
    A --> C["Speech ASR (faster-whisper)"]
    A --> D["On-Screen Text (EasyOCR)"]
    B --> E["Identify (OpenCLIP + FAISS + Text Fusion)"]
    C --> E
    D --> E
    C --> F["Claims & Evidence (MiniLM + Local NLI / Gemini)"]
    D --> F
    B --> G["Manipulation Signals (Haar + ViT + Provenance)"]
    E --> H["Streamlit 4-Tab UI"]
    F --> H
    G --> H
```

---

## Windows Setup from Zero

1. **Install Prerequisites**:
   - Windows 10 or 11 (64-bit)
   - [Python 3.12](https://www.python.org/downloads/) (check **"Add python.exe to PATH"**)
   - [Git for Windows](https://git-scm.com/)
2. **Open PowerShell in the project folder**:
   ```powershell
   cd c:\reel-info-app
   ```
3. **Create and activate a virtual environment**:
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```
4. **Install dependencies**:
   ```powershell
   .venv\Scripts\python -m pip install --upgrade pip
   .venv\Scripts\python -m pip install -r requirements.txt
   ```
   > `requirements.txt` pins `av<19` for `faster-whisper` compatibility and uses `opencv-python-headless<5` for Haar cascade support without GUI conflicts.
5. **Configure API keys (`.env`)**:
   ```powershell
   copy .env.example .env
   ```
   Edit `.env` and add your keys (both are optional; offline fallbacks work without them):
   - `GEMINI_API_KEY`: Get a free key from [Google AI Studio](https://aistudio.google.com/) for online Gemini claim extraction, verification, and candidate re-ranking.
   - `TMDB_API_KEY`: Get a free key from [TMDB](https://www.themoviedb.org/settings/api) for movie/TV metadata and posters.
   - **Never commit `.env` to git.**

---

## How to Run

**Option A (One-click Windows launcher):** Double-click `Launch_Reel_Info_Assistant.bat` (or the **Reel Info Assistant** Desktop shortcut).

**Option B (Terminal):** Start the Streamlit web app:
```powershell
.venv\Scripts\python.exe -m streamlit run app.py
```
*(Or run `.venv\Scripts\python.exe app.py`, which automatically launches Streamlit.)*

Then open **http://localhost:8501** in your browser:
- Choose **Upload a Video**, **Upload a Photo**, or **Paste a Link**.
- Adjust sidebar settings (keyframe count, Whisper model size, OCR languages, translation language, Verifier Mode, and optional Gemini re-ranking).
- Click **Analyze** and inspect Tabs 1–4.

To run the unit test suite:
```powershell
.venv\Scripts\python.exe -m pytest tests/test_imports.py tests/test_photo_link.py tests/test_eval.py tests/test_manipulation.py tests/test_claims.py tests/test_translator.py tests/test_verify.py tests/test_video_utils.py tests/test_library.py -v
```

---

## How to Evaluate

1. Place your labeled test reels (`.mp4`, `.mov`, etc.) inside `eval/videos/` (around 20 reels recommended for reliable metrics).
2. Add or update rows in `eval/labels.csv` (`file,true_title,true_type,main_claim,claim_label,source_url`).
3. Run the evaluation script:
   ```powershell
   # Standard run (Gemini if key is set)
   .venv\Scripts\python.exe scripts/run_eval.py

   # Offline / no-LLM run (Local NLI only, no Gemini rerank)
   .venv\Scripts\python.exe scripts/run_eval.py --no-llm

   # Run both modes and write a side-by-side comparison
   .venv\Scripts\python.exe scripts/run_eval.py --compare
   ```
4. Inspect `eval/results.csv`, `eval/report.md`, and `eval/accuracy.png`.

### Current Evaluation Results (`eval/report.md`)

| Metric | Measured Result (`no-llm`) | Notes |
| --- | --- | --- |
| Videos / images evaluated | **6** (`11` missing skipped) | Real user-provided clips & images in `eval/videos/` |
| Visual only (Top-1 / Top-3) | `20.0% (1/5)` / `20.0% (1/5)` | `Solo Leveling` matched; others outside 450-title library |
| Text only (Top-1 / Top-3) | `20.0% (1/5)` / `20.0% (1/5)` | Sound-effect OCR (`RUFFLE`) & long merged lines hurt text matching |
| Combined (Top-1 / Top-3) | `20.0% (1/5)` / `20.0% (1/5)` | From `eval/report.md` |
| Claim verdict agreement | `66.7% (4/6)` | 1 fake-science image conservatively flagged `not enough info` |
| Average / Max runtime | `40.91s` / `74.77s` | Sequential CPU inference (`whisper tiny` + EasyOCR + OpenCLIP + ViT) |

---

## Manipulation Check Model

- **Model**: [`dima806/deepfake_vs_real_image_detection`](https://huggingface.co/dima806/deepfake_vs_real_image_detection) (`ViTForImageClassification`, fine-tuned from `google/vit-base-patch16-224-in21k`)
- **License**: Apache-2.0
- **Training Data**: *140k Real and Fake Faces* (Flickr-Faces-HQ / CelebA real faces + StyleGAN / deepfake faces).
- **Framing**: Always displayed as `possible synthetic-media signal: 0.xx`, never as a bare `FAKE` label.

---

## Limitations & Ethics

- **Evidence assistant, not a truth machine**: The app never displays bare `TRUE`, `FALSE`, or `FAKE` stamps. Claim verdicts (`supported`, `contradicted`, `not enough info`) and `NLI Score` values are assistive signals paired with source snippets and links so you can verify yourself.
- **Detectors are unreliable on re-uploaded reels**: Heavy social-media compression, re-encoding, cropping, and filters degrade deepfake detectors and strip camera/GPS provenance metadata. Missing provenance does **not** mean a video is fake.
- **No scraping of Instagram, TikTok, or YouTube**: Users upload their own local video/photo files (or paste direct/public web links). The app does not bypass login walls or scrape social platforms.
- **TMDB Attribution**: *This product uses the TMDB API but is not endorsed or certified by TMDB.*
- **Local Reference Library**: Reference poster/still images downloaded by `scripts/build_library.py` are stored locally for vector similarity search only and are never committed or redistributed.
