# Reel Info Assistant

**Reel Info Assistant** is an end-to-end multimodal Machine Learning pipeline and Streamlit web application designed for analyzing short-form videos (Instagram Reels, YouTube Shorts, TikToks). 

It automatically extracts, decodes, and summarizes the core signals present in video content:
1. **Visual Keyframes**: Identifies major scene transitions and extracts representative snapshot frames.
2. **Speech-to-Text (ASR)**: Transcribes spoken dialogue with timestamps using `faster-whisper`.
3. **On-Screen Text (OCR)**: Detects, reads, and deduplicates captions, titles, and text overlays across frames using `EasyOCR`.
4. **Entity Identification ("What is this?")**: Fuses OpenCLIP (`ViT-B-32`) visual matching against a local FAISS vector index (450 titles, 1,450 reference stills) with OCR on-screen text and speech transcript fuzzy matching (`rapidfuzz`). Supports external search fallbacks (TMDB, Wikipedia, Jikan/AniList) and optional Google Gemini 2.5 Flash AI re-ranking.
5. **Manipulation Check ("Is it manipulated?")**: First, honest baseline detecting synthetic-media signals (ViT-based deepfake classifier on face crops), video container/stream provenance metadata, and a context helper with keyframe downloads for manual reverse image search.

---

## Manipulation Check & Deepfake Detection Model

For Task 9, the application integrates an open-source image classification model for synthetic-media signal detection:
- **Model**: [`dima806/deepfake_vs_real_image_detection`](https://huggingface.co/dima806/deepfake_vs_real_image_detection)
- **Architecture**: Vision Transformer (`google/vit-base-patch16-224-in21k` fine-tuned)
- **License**: **Apache-2.0** (permissive, open source)
- **Training Dataset**: Fine-tuned on the *140k Real and Fake Faces* dataset (70,000 real faces from Flickr-Faces-HQ / CelebA and 70,000 synthetic faces generated via StyleGAN and deepfake algorithms).
- **Inference Strategy**: OpenCV's built-in frontal face Haar Cascade detects faces in keyframes. If a face is found, the cropped face region is classified; otherwise, the full keyframe is evaluated.
- **Uncertainty Framing**: In accordance with project honesty rules, results are reported as uncertainty metrics (e.g. `possible synthetic-media signal: 0.xx`) and never stamped as a definitive `FAKE` label. A prominent notice warns users that compressed social media codecs degrade detector accuracy.

---

## Windows Setup from Zero (Step-by-Step)

This guide takes you from a clean Windows machine with Python 3.12 installed to running the app.

### 1. Prerequisites
- **OS**: Windows 10 or Windows 11 (64-bit).
- **Python**: [Python 3.12](https://www.python.org/downloads/) (ensure **"Add python.exe to PATH"** was checked during installation).
- **Git**: [Git for Windows](https://git-scm.com/) (optional, if cloning the repo).

### 2. Clone or Open the Project
Open **PowerShell** or **Command Prompt** and navigate to your project folder:
```powershell
cd c:\reel-info-app
```

### 3. Create a Virtual Environment
Isolate project dependencies by creating a Python 3.12 virtual environment named `.venv`:
```powershell
python -m venv .venv
```

### 4. Activate the Virtual Environment
- **PowerShell**:
  ```powershell
  .venv\Scripts\Activate.ps1
  ```
  *(If PowerShell displays an `Execution_Policies` restriction, run `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned` first).*
- **Command Prompt (cmd)**:
  ```cmd
  .venv\Scripts\activate.bat
  ```

### 5. Install Dependencies
Upgrade `pip` and install all required packages:
```powershell
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install -r requirements.txt
```
> [!NOTE]
> `requirements.txt` pins `av<19` (specifically `av==18.1.0`) to maintain full compatibility with `faster-whisper`, and uses `opencv-python-headless` to prevent GUI library conflicts on headless servers.

### 6. Configure Environment Variables
Copy the example environment file to `.env`:
```powershell
copy .env.example .env
```
*(No external API keys are required for the initial multimodal signals stage; models run locally).*

### 7. Run Unit Tests
Verify that all unit tests pass:
```powershell
.venv\Scripts\python -m pytest tests/ -v
```

### 8. Start the Streamlit Application
Launch the web interface:
```powershell
.venv\Scripts\python -m streamlit run app.py
```
Or simply run:
```powershell
.venv\Scripts\python app.py
```
*(The app includes a built-in launcher that automatically redirects to `streamlit run` if invoked with bare Python).*

Open your browser to: **`http://localhost:8501`**

---

## How to Use the App

1. **Adjust Pipeline Settings (Sidebar)**:
   - **Speech Recognition (ASR)**: Choose a Whisper model size (`tiny` for fastest CPU execution, `base` for balanced quality) and select the spoken language (Auto-detect, Indian languages, or Foreign languages).
   - **Text Recognition (OCR)**: Select the script/language family for on-screen text overlays (English, Indian scripts, or Foreign scripts).
   - **Visual Keyframes**: Adjust the slider for the maximum number of keyframes extracted (default: 4).
2. **Upload a Reel**:
   - Click **"Browse files"** or drag-and-drop a vertical video (`.mp4`, `.mov`, `.avi`, or `.mkv`).
   - A synthetic sample video is provided at `sample_videos/test_clip.mp4` for immediate testing.
3. **Inspect Video Info**:
   - The app displays an embedded video player alongside resolution, frame rate, duration, and file size.
4. **Click "Analyze Reel"**:
   - The pipeline processes visual scenes, extracts audio speech, and reads text overlays.
5. **View Extracted Signals**:
   - **Keyframes Tab**: Shows visual scene changes with timestamp tags.
   - **Speech Transcript Tab**: Full spoken text, detected language, and segmented timestamp timeline.
   - **On-Screen Text Tab**: Unique text phrases recognized across video frames with confidence scores.

---

## Folder Map

```text
reel-info-app/
├── app.py                      # Streamlit user interface and interactive dashboard
├── requirements.txt            # Python dependencies (pinned av<19, opencv-headless)
├── .env.example                # Template for environment variables and future API keys
├── .gitignore                  # Git ignore rules (ignores .venv/, data/, models/, caches)
├── PROJECT_CONTEXT.md          # Architectural constraints and project guidelines
├── README.md                   # Project documentation and setup guide
├── CHANGELOG.md                # Tracked changes and release history
├── src/                        # Core backend ML processing modules
│   ├── __init__.py
│   ├── config.py               # Shared constants, paths, and language definitions
│   ├── video_utils.py          # Video decoding, metadata inspection, and keyframe extraction
│   ├── asr.py                  # Whisper audio transcription and timeline segmenting
│   ├── ocr.py                  # EasyOCR text detection, recognition, and deduplication
│   └── pipeline.py             # Master orchestrator integrating all signal extractors
├── scripts/                    # Utility and helper scripts
│   └── make_test_video.py      # Generates sample_videos/test_clip.mp4 synthetically
├── sample_videos/              # Sample vertical videos for testing
│   └── test_clip.mp4           # 360x640 H.264 benchmark test reel
├── tests/                      # Automated unit test suite (pytest)
│   ├── __init__.py
│   ├── test_video_utils.py     # Tests for video decoding and keyframe extraction
│   ├── test_asr.py             # Tests for speech-to-text and audio missing handlers
│   └── test_ocr.py             # Tests for OCR extraction and pipeline fault tolerance
└── data/                       # Local data storage (created automatically, gitignored)
    └── models/                 # Local directory for cached model weights
        ├── whisper/            # Cached faster-whisper model weights
        └── easyocr/            # Cached EasyOCR CRAFT and recognition model weights
```

---

## How to evaluate

1. Place your labeled test reels (`.mp4`, `.mov`, etc.) inside `eval/videos/` (around 20 reels recommended for reliable numbers).
2. Add one row per reel to `eval/labels.csv` with columns:
   - `file`: filename inside `eval/videos/`
   - `true_title`: exact title (or `none` if the clip is not about a movie/TV/anime/manhwa/book)
   - `true_type`: `movie`, `tv`, `anime`, `manhwa`, `book`, or `none`
   - `main_claim`: primary factual claim spoken or shown (or `none`)
   - `claim_label`: `supported`, `contradicted`, `not enough info`, or `none`
3. Run the evaluation script:
   ```powershell
   # Standard run (with Gemini LLM rerank & online verifier if GEMINI_API_KEY is set)
   .venv\Scripts\python.exe scripts/run_eval.py

   # Offline / no-LLM run (uses local NLI & disables Gemini rerank)
   .venv\Scripts\python.exe scripts/run_eval.py --no-llm

   # Run both modes back-to-back and generate a side-by-side comparison
   .venv\Scripts\python.exe scripts/run_eval.py --compare
   ```
4. Inspect the generated outputs:
   - `eval/results.csv`: per-video top-3 predictions, scores, claim verdict, runtime, and errors.
   - `eval/report.md`: Top-1 / Top-3 accuracy, visual vs text vs combined ablation table, claim agreement & confusion matrix, runtime stats, failures list, and LLM vs `--no-llm` comparison.
   - `eval/accuracy.png`: bar chart of identification and claim accuracy.

---

## Known Limits

- **First-run model downloads**: On the very first run, weights for `faster-whisper` and `EasyOCR` detection/recognition networks are downloaded from HuggingFace and PyTorch Hub into `data/models/`. First-run execution will take a couple of minutes depending on network bandwidth; subsequent runs load instantly from local disk.
- **Short videos work best**: The pipeline is optimized for short-form content (under 60 to 90 seconds). Longer videos consume proportionally higher CPU memory and take longer to analyze.
- **Local file uploads (No Instagram Scraping)**: Users upload video files directly. The application intentionally does not scrape Instagram, TikTok, or YouTube URLs directly to prevent IP rate-limiting, avoid brittle web scrapers, and comply with platform Terms of Service.
- **CPU inference speed**: By default, the application runs in `int8` CPU mode so it operates on any standard laptop without requiring an NVIDIA GPU. Larger models (e.g., Whisper `medium` or `large`) will run significantly slower on CPU; `tiny` or `base` is recommended for interactive use.

---

## Attributions & Data Notice

- **TMDB**: This product uses the TMDB API but is not endorsed or certified by TMDB.
- **Reference Library**: Library images downloaded by `scripts/build_library.py` are strictly stored locally for vector similarity search and entity recognition, and are never committed to version control.

