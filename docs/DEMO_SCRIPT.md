# 5-Minute Live Demo Script

**Goal:** Walk a reviewer through the full Reel Info Assistant pipeline (Video, Photo, Link + all 4 tabs) cleanly in 5 minutes without stalling on downloads.

---

## Before You Start (30 seconds prep)
1. Open PowerShell in `c:\reel-info-app` and start the app:
   ```powershell
   .venv\Scripts\python.exe -m streamlit run app.py
   ```
2. Open **http://localhost:8501** in Chrome.
3. Have two files ready:
   - `sample_videos/test_clip_popular.mp4` (Solo Leveling benchmark reel)
   - `sample_videos/a.mp4` (or `sample_videos/test_clip.mp4`)

---

## Minute 0:00 – 0:45 | Introduction & Architecture
- **What to show:** Point to the title and the sidebar controls (`Keyframes`, `Speech Recognition`, `On-Screen Text`, `Instant Translation`, `AI Entity Re-Ranking`, and `Verifier Mode`).
- **What to say:**
  > "This is Reel Info Assistant, a local-first multimodal ML pipeline built with Python, Streamlit, OpenCLIP, FAISS, Whisper, EasyOCR, and Hugging Face Transformers. Users upload their own video, photo, or public link—we never scrape Instagram—and get four tabs of evidence-backed analysis."

---

## Minute 0:45 – 2:00 | Upload a Reel & Tab 1 (Signals)
- **What to click:**
  1. Select **Upload a Video** and upload `sample_videos/test_clip_popular.mp4`.
  2. Keep **Verifier Mode** on `Local NLI (offline)` (fast, no API key needed) and click **Analyze**.
  3. Stay on **Tab 1 – Signals**.
- **What to say:**
  > "Tab 1 extracts three raw signals: scene-change keyframes via OpenCV, speech-to-text via `faster-whisper`, and multi-script on-screen text via `EasyOCR`, with optional translation into 27+ languages."

---

## Minute 2:00 – 3:00 | Tab 2 (What is this?)
- **What to click:** Click **Tab 2 – What is this?**
- **What to say:**
  > "Tab 2 fuses two signals: OpenCLIP `ViT-B-32` embeddings searched against a local FAISS index of 450 titles, combined with `rapidfuzz` matching on OCR and speech text. Even if the title isn't spoken aloud, multimodal fusion surfaces **Solo Leveling** in the top candidates with a confidence tier, explanation (`why`), and direct links."

---

## Minute 3:00 – 4:00 | Tab 3 (Is it accurate?)
- **What to click:** Click **Tab 3 – Is it accurate?** (Also mention `scripts/check_task8b.py` or switch to a speech clip like `sample_videos/a.mp4` if time permits.)
- **What to say:**
  > "Tab 3 extracts checkable factual claims, builds keyword queries, fetches Wikipedia and PubMed passages, and filters them with `all-MiniLM-L6-v2` sentence similarity. To avoid false confidence, a `supported` or `contradicted` verdict requires at least two independent agreeing sources; otherwise it safely returns `not enough info`. We display an `NLI Score` with a disclaimer—never a bare TRUE/FALSE stamp."

---

## Minute 4:00 – 5:00 | Tab 4 (Manipulation Check) & Wrap-Up
- **What to click:** Click **Tab 4 – Manipulation check** and scroll through Parts A, B, and C.
- **What to say:**
  > "Tab 4 starts with an honesty banner warning that detectors are unreliable on compressed social-media reels. Part A detects faces with OpenCV Haar cascades and scores them with an Apache-2.0 Vision Transformer (`possible synthetic-media signal: 0.xx`, never `FAKE`). Part B inspects container/EXIF metadata via PyAV/Pillow and explicitly notes that missing provenance is normal for re-uploads. Part C lets users download keyframes for manual reverse search in Google Lens, TinEye, or InVID-WeVerify."
