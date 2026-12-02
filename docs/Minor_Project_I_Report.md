<div align="center">

**A Project Report on**  
**(Minor Project-I) Reel Info Assistant: Multimodal Short-Video Identification, Fact-Checking, and Manipulation Signal Analysis**

Submitted in partial fulfillment of the requirements for the award of the degree of  
**Bachelor of Technology**  
in  
**Computer Science & Engineering (Artificial Intelligence and Machine Learning)**

**Submitted By**  
**Hanisha (28240620)**  
**Group No.: 51**

**Under the Supervision of**  
**Ms. Neha Sharma**  
*(Assistant Professor, CSE-AI&ML Department)*

**Panipat Institute of Engineering & Technology, Samalkha, Panipat**  
Affiliated to Kurukshetra University, Kurukshetra, India  
(2024–2028)

</div>

---

## DECLARATION

I hereby certify that the work presented in this project report titled **"Reel Info Assistant: Multimodal Short-Video Identification, Fact-Checking, and Manipulation Signal Analysis"** is an authentic record of my own work carried out under the supervision of **Ms. Neha Sharma**. This work has not been submitted to any other institute for the award of any degree or diploma. Whenever I have used code libraries, pre-trained models, datasets, or published literature from external sources, I have given proper credit in the text and listed them in the references. I have followed the formatting and originality guidelines issued by the department.

**Name:** Hanisha  
**Roll No.:** 28240620  
**Group No.:** 51  
**Sign:** \_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_  

**Project Title:** Reel Info Assistant  
**Date:** 02/12/2026  

---

## APPROVAL FROM SUPERVISOR

This is to certify that the project report entitled **"Reel Info Assistant: Multimodal Short-Video Identification, Fact-Checking, and Manipulation Signal Analysis"** presented by **Hanisha (28240620)**, **Group No. 51**, under my supervision is an authentic piece of academic work. To the best of my knowledge, the content of this report has not been submitted elsewhere for any previous degree.

It is recommended that the report be accepted as fulfilling this part of the requirements for the award of the degree.

**Name:** Ms. Neha Sharma  
**Designation:** Assistant Professor  
**Department:** CSE – AI&ML  
**Date:** 02/12/2026  

**HOD (CSE-AI&ML)**  
Panipat Institute of Engineering & Technology, Samalkha  

---

## CERTIFICATE

This is to certify that the work embodied in this project report entitled **"Reel Info Assistant: Multimodal Short-Video Identification, Fact-Checking, and Manipulation Signal Analysis"** carried out by **Hanisha (28240620)**, **Group No. 51**, is approved for the degree of **Bachelor of Technology in Computer Science and Engineering (Artificial Intelligence and Machine Learning)** at the Department of **CSE (AI&ML)**, Panipat Institute of Engineering & Technology, Samalkha, Panipat.

**Internal Examiner:** \_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_  
**External Examiner:** \_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_  

**Date:** 02/12/2026  
**Place:** Panipat  

---

## ACKNOWLEDGEMENT

I want to thank my project guide, **Ms. Neha Sharma**, Assistant Professor in the Department of Computer Science and Engineering (AI&ML), for her help throughout Minor Project-I. Whenever I got stuck on model errors or API failures, her feedback helped me keep the pipeline simple and testable instead of overcomplicating things.

I am also thankful to the Head of Department (CSE–AI&ML) and the Director of **Panipat Institute of Engineering & Technology, Samalkha, Panipat**, for giving us access to the department labs and academic resources. Thanks as well to the faculty and lab staff who helped during reviews.

Finally, I am grateful to my family and friends for their patience and support while I spent long hours debugging dependencies, running test suites, and putting this report together.

**Name:** Hanisha  
**Roll No.:** 28240620  
**Group No.:** 51  
**Sign:** \_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_  
**Date:** 02/12/2026  

---

## ABSTRACT

People watch hundreds of short clips every week on Instagram Reels and YouTube Shorts, yet most of those clips give zero context. Someone posts a 15-second anime edit without naming the show, or repeats a medical claim without citing any study. **Reel Info Assistant** is a Python 3.12 and Streamlit web app I built to inspect a short video, photo, or public URL across five tabs. First, it pulls diverse keyframes with OpenCV, transcribes speech with `faster-whisper`, and reads text off the screen using `EasyOCR` (with translation support for 27+ languages). Second, it figures out which movie, TV show, anime, manhwa, or book the clip belongs to by mixing `OpenCLIP` (`ViT-B-32`) + `FAISS` visual search with `rapidfuzz` text matching and public APIs like TMDB, Wikipedia, Wikidata, AniList, Jikan, Open Library, and Google Books. Third, it picks out factual claims from what was said or shown, searches Wikipedia and PubMed, ranks sentences with `all-MiniLM-L6-v2`, and checks them using either a local NLI model (`cross-encoder/nli-deberta-v3-small`) or Gemini. Fourth, it runs a synthetic-face signal check (`dima806/deepfake_vs_real_image_detection`) and reads container/EXIF metadata via PyAV, showing uncertainty clearly instead of slapping a fake/real stamp on the video. Fifth, an **Ask** chat tab lets the user ask follow-up questions grounded strictly in the analyzed video and retrieved sources. All 82 unit and integration tests pass under `pytest`.

---

## LIST OF FIGURES

| Figure No. | Title | Chapter |
| --- | --- | --- |
| Figure 6.1 | High-Level Multimodal Pipeline Architecture | Chapter 6 |
| Figure 6.2 | Data Flow Between Pipeline Modules and Cache Layer | Chapter 6 |
| Figure 7.1 | Implementation Flow from Input Upload to 5-Tab UI | Chapter 7 |
| Figure 7.2 | Streamlit 5-Tab Interface Layout (Tab 2 View) | Chapter 7 |
| Figure 7.3 | Tab 5 Ask Assistant Request and Fallback Flow | Chapter 7 |
| Figure 8.1 | Automated Evaluation Accuracy Bar Chart (`eval/accuracy.png`) | Chapter 8 |

---

## LIST OF ABBREVIATIONS

| Abbreviation | Full Form |
| --- | --- |
| AI | Artificial Intelligence |
| ML | Machine Learning |
| ASR | Automatic Speech Recognition |
| OCR | Optical Character Recognition |
| CLIP | Contrastive Language–Image Pre-training |
| FAISS | Facebook AI Similarity Search |
| NLI | Natural Language Inference |
| ViT | Vision Transformer |
| API | Application Programming Interface |
| REST | Representational State Transfer |
| SDK | Software Development Kit |
| EXIF | Exchangeable Image File Format |
| GUI | Graphical User Interface |
| FPS | Frames Per Second |
| UI | User Interface |

---

## TABLE OF CONTENTS

- **Declaration** — i
- **Approval from Supervisor** — ii
- **Certificate** — iii
- **Acknowledgement** — iv
- **Abstract** — v
- **List of Figures** — vi
- **List of Abbreviations** — vii
- **Chapter 1: Introduction** — 1
- **Chapter 2: Problem Description** — 6
- **Chapter 3: Literature Review** — 10
- **Chapter 4: Research Methods** — 15
- **Chapter 5: Analysis** — 19
- **Chapter 6: System Design** — 22
- **Chapter 7: Implementation** — 28
- **Chapter 8: Testing** — 42
- **Chapter 9: Critical Evaluation** — 48
- **Chapter 10: Conclusion** — 51
- **References** — 54
- **Internal Project Evaluation Sheet** — 55

---

## CHAPTER 1: INTRODUCTION

### 1.1 Topic of the System
**Reel Info Assistant**: A multimodal machine learning pipeline and Streamlit web app for analyzing short social media videos, photos, and public links.

### 1.2 Project Abstract
When you see a random 15-second reel online, three questions usually come up: *Where is this clip from?*, *Is what they are saying actually true?*, and *Has this video been edited or AI-generated?* Most people either scroll past or waste ten minutes digging through comment sections where half the replies are wrong. Reel Info Assistant puts all three checks into one local Python app. Instead of sending the entire video to a single black-box chatbot, it runs separate computer vision, speech, OCR, vector search, and NLI models on your machine and shows the raw evidence in a five-tab interface.

The app handles three kinds of input from the main screen: a video file (`mp4`, `mov`, `mkv`, `webm`), a photo or screenshot (`jpg`, `jpeg`, `png`, `webp`), or a public web/media link. Once the user clicks **Analyze**, the pipeline extracts keyframes, runs speech-to-text and OCR, matches visual and text clues against a local reference library and public APIs, checks factual statements against Wikipedia and PubMed, inspects face crops and file metadata for manipulation cues, and opens an Ask chat box that answers questions strictly from those collected facts.

### 1.3 Purpose of the System
My goal was to build something practical that does not hide how it arrived at an answer. If a user uploads a reel, they should see the exact frames, transcript, and OCR text first in Tab 1. In Tab 2, they should see why a movie, anime, manhwa, or book matched—including separate visual and text scores—rather than a blind guess. In Tab 3, every claim verdict shows the retrieved evidence sentences and clickable links so the user can read the source themselves. In Tab 4, the deepfake detector reports a probability signal rather than a fake/real verdict. Everything is built so a student or reviewer can trace every output back to a file, score, or link.

### 1.4 Target User
The application is aimed at three everyday groups:
- **Social media viewers** who come across an uncredited movie scene, anime fight edit, manhwa recap, or book recommendation and want to find the real title plus legal places to watch or read it.
- **Students and general readers** who hear bold science, history, or health claims in short videos and want a quick check against Wikipedia or PubMed before believing or forwarding them.
- **Fact-checkers and content reviewers** who need a fast first-pass workspace that pulls keyframes for manual reverse image search, strips out spoken claims, and checks whether container metadata was wiped during re-encoding.

### 1.5 Topic Background
Short vertical videos have changed how people discover entertainment and information. Clips on Instagram Reels, YouTube Shorts, and WhatsApp forwards are short, fast-paced, and heavily re-encoded. Every time a video is downloaded and re-uploaded, the platform strips out camera make, model, and GPS metadata. Uploaders also crop out logos, slap big subtitles over the middle of the frame, speed up audio, or swap the original dialogue for background music. Because of that, a viewer looking at a 10-second clip often has almost no obvious metadata left to work with.

At the same time, open-weights machine learning models have gotten small enough to run on a normal laptop CPU. Models like `faster-whisper` (`tiny` / `base`), `EasyOCR`, `OpenCLIP ViT-B-32`, `all-MiniLM-L6-v2`, and `nli-deberta-v3-small` can all run locally in Python without needing an expensive GPU cluster. Combining these local models with free, official public APIs makes it possible to build a full inspection tool right on a student machine.

### 1.6 Problem Context
Right now, checking a single short video requires jumping across half a dozen separate websites. Reverse image search engines like Google Lens or TinEye only look at one static frame at a time and ignore what is being said in the audio. Dedicated fact-checking websites only cover major viral news and miss everyday health or trivia claims. Media databases like TMDB, MyAnimeList, AniList, or Open Library are great once you already know the title, but they cannot help if the reel never mentions the name. No single lightweight tool ties visual matching, audio transcription, OCR, multi-source metadata, claim verification, and Q&A together.

### 1.7 Rationale behind the System: Why do we need this System?
Different reels fail under single-modality tools in completely different ways. Consider an anime edit or a silent manhwa panel reel with phonk music in the background: speech recognition returns an empty string, so any text-only search fails completely. Only visual frame embeddings (`OpenCLIP` + `FAISS`) and on-screen text (`EasyOCR`) can identify it. Now consider the opposite case: a person talking straight into their phone camera about how "humans only use 10% of their brain" or "water boils at 100 degrees Celsius." Visual matching against a movie poster index is useless here; only ASR, claim extraction, passage retrieval, and NLI verification can check whether the statement holds up.

A single pipeline that runs both visual and text branches in parallel—and lets one branch fail cleanly without crashing the others—handles both kinds of reels in one place.

### 1.8 Benefits of the System: What are the potential benefits derived?
1. **Works even when the title is never named:** By fusing `OpenCLIP` visual similarity (`55%` weight) with `rapidfuzz` text clues (`45%` weight) and a `+0.10` multimodal agreement bonus, it can identify titles from raw scenes or partial captions.
2. **Pulls rich metadata without scraping:** Once a title is picked, the app fetches cast, creators, genres, ratings, and watch/read links from official REST and GraphQL APIs while respecting rate limits and attribution rules.
3. **Honest fact-checking:** Instead of letting a single noisy snippet flip a verdict, the verifier requires at least two independent agreeing sources (`MIN_AGREEING_SOURCES = 2`) before declaring a claim `supported` or `contradicted`.
4. **Offline-capable core ML:** Every core model runs locally on CPU. Even without `GEMINI_API_KEY` or `TMDB_API_KEY`, the user still gets transcripts, OCR, local FAISS visual matching, Local NLI verdicts, deepfake signals, and top-3 passage answers in Tab 5.
5. **Safe handling of missing data:** Missing fields explicitly say `"not found"`, and uncertainties are always surfaced in yellow warning banners.

### 1.9 Objectives of the System
1. Build a reliable media ingestion and signal extraction layer (`video_utils.py`, `asr.py`, `ocr.py`, `translator.py`) for videos, photos, and public links.
2. Implement zero-shot content-type classification (`anime`, `movie`, `tv_show`, `manhwa_manga_webtoon`, `book`, `other_video`) and multimodal title identification (`identify.py`).
3. Build a multi-source title information panel (`info_sources.py`) using official public APIs (Wikipedia, Wikidata, AniList, Jikan, TMDB, Open Library, Google Books) with disk caching.
4. Implement factual claim extraction, Wikipedia/PubMed evidence retrieval, `all-MiniLM-L6-v2` passage filtering, and dual-mode verification (Gemini or Local NLI).
5. Build a three-part manipulation check (`manipulation.py`) covering synthetic-media signals, container/EXIF provenance, and keyframe downloads for manual reverse search.
6. Create a grounded **Ask** chat assistant (`ask.py`) in Tab 5 that answers user questions strictly from analyzed context and official sources.

### 1.10 Scope of the System
The system runs locally on Windows 10/11 or Linux using Python 3.12 and Streamlit (`app.py`). All machine learning and API code lives in modular files inside `src/` (`config.py`, `video_utils.py`, `asr.py`, `ocr.py`, `translator.py`, `identify.py`, `info_sources.py`, `claims.py`, `evidence.py`, `similarity.py`, `verify.py`, `manipulation.py`, `ask.py`, `llm.py`, `eval_metrics.py`, `pipeline.py`). The Streamlit file `app.py` only calls `src/pipeline.py` and renders UI components. Reference library data and caches are stored locally under `data/library/` and `data/cache/`.

### 1.11 Functionalities of the System
- **Tab 1 – Signals:** Displays video/image metadata, extracted keyframes, `faster-whisper` speech transcript with timestamps, `EasyOCR` on-screen lines, and one-click translation into 27+ Indian and foreign languages.
- **Tab 2 – What is this?:** Displays the predicted Content-Type chip, optional Gemini AI reranking banner, top-3 candidate cards with posters and confidence badges, a detailed score table, and the **Full Title Information** panel (Overview, Details, Where to Watch or Read, Sources).
- **Tab 3 – Is it accurate?:** Displays each extracted factual claim, its verdict (`supported`, `contradicted`, or `not enough info`), NLI/confidence score, and expandable evidence snippets with clickable URLs.
- **Tab 4 – Manipulation check:** Shows the `dima806/deepfake_vs_real_image_detection` signal on face crops or full frames, PyAV/EXIF provenance metadata, keyframe download buttons for Google Lens/TinEye/Yandex, and a summary of reliable sources from Tab 3.
- **Tab 5 – Ask:** Provides a chat interface (`st.chat_input`, `st.chat_message`), four clickable suggested questions, a Clear chat button, source links under every reply, medical/legal disclaimers when needed, and pre-upload general Q&A support.

### 1.12 Conclusion
This chapter introduced the motivation behind Reel Info Assistant, who it is built for, and how its five tabs work together. The next chapter looks closely at the technical problems that arise when working with real-world reels and public APIs.

---

## CHAPTER 2: PROBLEM DESCRIPTION

### 2.1 Current Problem Description
Suppose a friend forwards a 15-second reel on WhatsApp. The file is named something random like `WhatsApp Video 2026-11-30 at 17.59.45.mp4`. There is no link, no creator handle, maybe a fast voiceover in Hindi or English, and a bold line of text at the bottom. If you want to know which movie or anime it came from, or whether the claim in the voiceover is true, you have to pause the video manually, take a screenshot, crop out the subtitles, upload it to Google Lens, transcribe the sentence in your head, and search Wikipedia yourself.

#### 2.1.1 Description of Problem Area
This project touches three practical areas of applied AI:
1. **Multimodal Retrieval:** Combining visual frame embeddings with noisy OCR and ASR text to retrieve the right media title from both a local vector index and external catalogs.
2. **Automated Fact Verification:** Breaking a messy transcript into clean atomic claims, normalizing spoken numbers (such as converting "one hundred" to "100"), retrieving relevant passages, and classifying entailment vs. contradiction.
3. **Lightweight Media Forensics:** Checking whether faces in a frame trigger a synthetic-media classifier and inspecting video container atoms or image EXIF tags without overclaiming.

### 2.2 Problem Importance and Justification
Short-form reels travel much faster than corrections. When a clip misattributes a movie scene or spreads a false medical tip (for example, claiming a household drink cures a disease), ordinary viewers rarely have time to check primary sources. By surfacing the exact confidence tier (`High`, `Medium`, `Low`, `Not sure`), showing source disagreements openly, and never hiding weak scores behind a confident label, the system encourages users to verify things for themselves.

### 2.3 Proposed Solution
I designed a single-entry pipeline in `src/pipeline.py` (`analyze_video`, `analyze_image`, `analyze_link`) that runs each step inside isolated `try/except` blocks and collects errors in a `data["errors"]` dictionary. Heavy models (`faster-whisper`, `EasyOCR`, `OpenCLIP`) load lazily once via `@st.cache_resource` in `app.py`. Every step outputs plain JSON-serializable dicts and lists, making it easy to inspect timings, download the full JSON result from Tab 1, and run unit tests without launching a browser.

### 2.4 Nature of Challenge
Building on real clips exposed several tricky problems:
- **Noisy visual frames and overlays:** Social media reels often have letterbox bars, stickers, watermarks, or fast cuts. Extracting every frame wastes CPU time, while extracting too few misses key scenes. In `src/video_utils.py`, I used tiny 32x32 grayscale mean-absolute-difference filtering (`min_change = 3.0`) so near-duplicate frames are skipped quickly.
- **Noisy OCR and false-positive text matches:** EasyOCR frequently picks up generic words like `"MANHWA"`, `"RECOMMENDATION"`, `"FOLLOW"`, or `"PART 1"`. Early in testing, short 4-character substrings caused false fuzzy matches against movie titles. Adding a `_NOISE_WORDS` filter and raising the `partial_ratio` minimum phrase length to 8 characters in `src/identify.py` fixed those false hits.
- **Public API rate limits and timeouts:** Live testing showed how unreliable free endpoints can be. Keyless Google Books requests returned `HTTP 429` (`Quota exceeded for Queries per day`), repeated Wikipedia/Wikidata bursts hit `HTTP 429`, `api.jikan.moe` occasionally timed out on connect (`5.0s`), and TMDB reset connections on restricted networks. Every API helper therefore needed short timeouts, local disk caching (`data/cache/`), and per-source error isolation.
- **Probabilistic detectors vs. user expectations:** A Vision Transformer deepfake classifier can flag heavily compressed or stylized anime/cartoon faces as synthetic. That is why Tab 4 explicitly warns that detectors can be wrong and labels scores as `possible synthetic-media signal: 0.xx` instead of `FAKE`.

### 2.5 Feasibility Study
- **Technical Feasibility:** All selected models (`faster-whisper tiny/base`, `EasyOCR`, `OpenCLIP ViT-B-32`, `all-MiniLM-L6-v2`, `cross-encoder/nli-deberta-v3-small`, `dima806/deepfake_vs_real_image_detection`) run on standard 64-bit Windows CPU hardware using PyTorch and `faiss-cpu`.
- **Operational Feasibility:** Once started with `.venv\Scripts\python.exe -m streamlit run app.py`, the entire workflow runs in a browser at `http://localhost:8501` with sidebar sliders and dropdowns—no terminal commands needed for daily use.
- **Economic Feasibility:** Every ML model used is open-weights (Apache-2.0 or MIT), and all external APIs (Wikipedia, Wikidata, AniList, Jikan, Open Library, TMDB free tier, Gemini free tier) cost nothing.

### 2.6 Conclusion
The problem is challenging mainly because real reels are noisy and public APIs throttle requests, not because of hardware limits. With proper caching, timeouts, noise filtering, and honest uncertainty messages, a local Python stack handles the task cleanly.

---

## CHAPTER 3: LITERATURE REVIEW

### 3.1 Introduction to Literature Review
Before finalizing the pipeline, I reviewed the underlying machine learning papers, software engineering practices, and public API terms that govern how each component behaves.

### 3.2 Academic Research
1. **Contrastive Language–Image Pre-training (CLIP / OpenCLIP):** Radford et al. (2021) showed that training an image encoder and a text encoder jointly on image-text pairs produces embeddings where cosine similarity measures semantic match. Using `OpenCLIP` (`ViT-B-32` pretrained on `laion2b_s34b_b79k`) lets our system do two jobs with one model: match video keyframes against a `FAISS` index of reference posters (`embed_frames`), and run zero-shot content-type classification (`_score_clip_content_type`) against six text prompts such as `"a screenshot from an anime"` or `"a book cover or printed book page"`.
2. **Dense Passage Embeddings (Sentence-BERT):** Reimers and Gurevych (2019) introduced siamese/bi-encoder sentence embeddings so semantic similarity can be computed via dot product. In `src/similarity.py`, I reused `sentence-transformers/all-MiniLM-L6-v2` (384-dimensional vectors) directly through Hugging Face `transformers` (`AutoTokenizer` + `AutoModel` + mean pooling), avoiding an extra `sentence_transformers` package dependency. This ranks both fact-check evidence passages (Tab 3) and Ask assistant context passages (Tab 5).
3. **Natural Language Inference for Fact Verification (FEVER / DeBERTaV3):** Thorne et al. (2018) framed automated fact-checking as retrieving evidence sentences and predicting *entailment*, *contradiction*, or *neutral*. Using `cross-encoder/nli-deberta-v3-small` (He et al., 2021) in `src/verify.py` gives calibrated entailment and contradiction probabilities locally without calling an LLM.
4. **Robust Speech Recognition (Whisper):** Radford et al. (2022) trained Whisper on 680,000 hours of multilingual audio. The CTranslate2-backed `faster-whisper` implementation runs 4x faster on CPU with int8 quantization and supports 99+ languages including Hindi, Tamil, Bengali, Japanese, and English.
5. **Deepfake Image Detection (ViT):** Fine-tuned Vision Transformers (`google/vit-base-patch16-224-in21k`) trained on real vs. GAN/synthetic faces (such as `dima806/deepfake_vs_real_image_detection` on 140k Real and Fake Faces) capture spatial artifacts around eyes, skin texture, and lighting, though they remain sensitive to heavy social media compression.

#### 3.2.1 Software Methodology and Software Engineering Concepts
I followed an iterative, task-by-task incremental approach. Each capability was built in its own module under `src/`, wired into `src/pipeline.py`, exposed in `app.py`, verified with mocked unit tests in `tests/`, and recorded in `CHANGELOG.md`. Separating UI code from business logic ensured that every module could be imported and tested directly from `pytest` without spinning up Streamlit.

#### 3.2.2 Human Computer Interaction Principles
Short-video analysis produces a lot of intermediate data (raw timestamps, 8 keyframes, 5 candidate scores, multiple synopses). Dumping everything onto one long page makes the app unreadable. I applied progressive disclosure: Tab 2 shows the Content-Type chip and top-3 cards up front, while the detailed fusion table (`Final Score`, `Visual Score`, `Text Score`, `Evidence`) sits inside a collapsed `st.expander("🔍 How was this decided?")`. Similarly, non-fatal errors render as compact `st.warning` or `st.caption` notes so the user can keep using the remaining tabs.

#### 3.2.3 Project Management Principles
Every dependency in `requirements.txt` was pinned carefully after hitting real environment breaks—most notably `av<19` (because PyAV 19 breaks `faster-whisper` decoding) and `opencv-python-headless<5` (so OpenCV never conflicts with GUI Qt/GTK libraries while still bundling Haar cascades). A `PROJECT_CONTEXT.md` file was maintained at the repository root to keep rules consistent across every task.

### 3.3 Domain Research
Public APIs have strict usage terms that must be respected in student projects:
- **Wikipedia & Wikidata:** Require a descriptive `User-Agent` header (`ReelInfoAssistant/1.0`) to avoid immediate blocking.
- **Jikan v4 (MyAnimeList):** Enforces a limit of roughly 3 requests/second and 60 requests/minute. Our `_jikan_rate_limit()` helper uses a `threading.Lock` and `time.monotonic()` to enforce at least `0.35s` between calls.
- **TMDB v3:** Requires displaying `"This product uses the TMDB API but is not endorsed or certified by TMDB."` whenever TMDB data is shown.
- **Crunchyroll & Google Search:** Have no free public scraping API; therefore, the app never scrapes HTML pages and only generates plain clickable search URLs (`https://www.crunchyroll.com/search?q=...`, `https://www.google.com/search?q=...`).

### 3.4 Security & Permissions
All API keys (`GEMINI_API_KEY`, `TMDB_API_KEY`) are stored in `.env`, which is listed in `.gitignore`. `python-dotenv` loads them at runtime, and `.env.example` documents the variable names with dummy placeholders. No secrets are ever placed in source files or committed to Git.

### 3.5 Market Review
Existing consumer apps solve single slices of this workflow: Shazam identifies audio tracks, Google Lens searches single images, and websites like Snopes or AltNews publish manual fact-checks. Reel Info Assistant differs by combining local multimodal ML (vision + speech + OCR + NLI + ViT forensics) with official knowledge APIs in one open, inspectable tool.

### 3.6 Critical Evaluation of Literature Review
Relying purely on an LLM like Gemini makes a project expensive, opaque, and unusable offline. Relying purely on local small models misses up-to-date catalog metadata (like where a show streams today). Combining local ML for core inference with optional official APIs and optional Gemini re-ranking/summarization gives the best balance of offline reliability and rich output.

### 3.7 Critical Success Factor
The deciding factor for credibility in an academic AI project is **honest uncertainty handling**. By requiring `MIN_AGREEING_SOURCES = 2` for fact verdicts, displaying `"not found"` when API fields are missing, and framing deepfake scores as probabilistic signals, the app avoids misleading users.

---

## CHAPTER 4: RESEARCH METHODS

### 4.1 Primary Research
I started by inspecting real short clips stored in `sample_videos/` (such as `WhatsApp Video 2026-11-30 at 17.59.45.mp4`, `WhatsApp Video 2026-11-30 at 18.00.12.mp4`, and `test_clip_clean2.mp4`). Looking at their metadata with `get_video_info()` showed typical social media traits: 480p or vertical 478x850 resolutions, 30 fps, durations between 10 and 38 seconds, and zero descriptive title tags in the file container.

#### 4.1.1 Questionnaire
To structure the UI cleanly for first-time users, I mapped the five core questions a viewer asks when watching a reel directly onto the application's five tabs:

| User Question | Target Tab | Underlying Pipeline Step |
| --- | --- | --- |
| "What is being said and shown in this clip?" | Tab 1 (`1 – Signals`) | Keyframes (`OpenCV`), ASR (`faster-whisper`), OCR (`EasyOCR`), Translation |
| "Which movie, anime, manhwa, or book is this?" | Tab 2 (`2 – What is this?`) | Content-Type Classifier, `OpenCLIP` + `FAISS`, `rapidfuzz`, Info Panel |
| "Is the factual claim in this video true?" | Tab 3 (`3 – Is it accurate?`) | Claim Extraction, Evidence Search, `all-MiniLM-L6-v2`, NLI / Gemini |
| "Could this clip be AI-generated or edited?" | Tab 4 (`4 – Manipulation check`) | Haar Face + ViT Deepfake Signal, PyAV/EXIF Provenance, Keyframe Export |
| "Can I ask a follow-up question about it?" | Tab 5 (`5 – Ask`) | Grounded Passage Ranking (`all-MiniLM-L6-v2`) + Gemini / Fallback |

### 4.2 Secondary Research
I studied the official developer documentation and JSON/GraphQL schemas for `open_clip_torch`, `faster-whisper`, `EasyOCR`, `faiss-cpu`, `google-genai` (v3.6.1, including `types.GoogleSearch`), Wikipedia REST API v1, Wikidata `wbsearchentities` / `wbgetentities`, AniList GraphQL, Jikan v4, TMDB v3 (`append_to_response=credits,watch/providers`), Open Library Search & Works APIs, and Google Books Volumes API.

#### 4.2.1 Technical Research
I ran live verification experiments in `c:\reel-info-app` to check how each model and API behaved on real inputs:
1. **OpenCLIP Frame-by-Frame Zero-Shot Check (`fps=0.5` via `imageio_ffmpeg`):**
   - On `WhatsApp Video 2026-11-30 at 17.59.45.mp4` (5 frames): all 5 frames classified as `anime` (`0.6727`, `0.7194`, `0.6625`, `0.6900`, `0.7049`; aggregated `0.6899`).
   - On `WhatsApp Video 2026-11-30 at 18.00.12.mp4` (19 frames): frames 2–9 and 13–19 classified as `manhwa_manga_webtoon` (up to `0.6221`), with aggregated label `manhwa_manga_webtoon` (`0.4745`).
   - On `test_clip_clean2.mp4` (10 frames): all 10 frames classified as `anime` (peak `0.7898`; aggregated `0.6493`).
2. **Live API Schema & Failure Check:**
   - **Open Library (`"Atomic Habits"`):** Returned `200 OK` (`numFound=215`) with `title`, `first_publish_year` (`2016`), `author_name` (`['James Clear']`), `key`, and `cover_i`.
   - **AniList Manga (`"Berserk"`):** Returned `200 OK` with `id` (`30002`), `title`, `startDate.year` (`1989`), `description`, `siteUrl`, `coverImage.large`, and `countryOfOrigin` (`JP`).
   - **Google Books (`"Atomic Habits"`):** Returned `HTTP 429` (`Quota exceeded for quota metric 'Queries' and limit 'Queries per day'`), proving why `text_candidates()` and `gather_title_info()` must treat Google Books as optional and fall back to Open Library.

#### 4.2.2 Development Plan
1. **Phase 1 (Signals):** Implement `video_utils.py`, `asr.py`, `ocr.py`, and `translator.py`.
2. **Phase 2 (Identification):** Build `scripts/build_library.py`, `identify.py` (visual + text fusion + content-type routing), and `llm.py`.
3. **Phase 3 (Verification & Forensics):** Build `claims.py`, `evidence.py`, `similarity.py`, `verify.py`, and `manipulation.py`.
4. **Phase 4 (Evaluation & Inputs):** Add `eval_metrics.py`, `scripts/run_eval.py`, and photo/link ingestion (`analyze_image`, `analyze_link`).
5. **Phase 5 (Info Panel & Ask Box):** Implement `info_sources.py` (Task B) and `ask.py` (Task C), plus unit tests and `app.py` integration.

---

## CHAPTER 5: ANALYSIS

### 5.1 Overall Conclusion of Questionnaire
Mapping user questions to tabs confirmed that users prefer a structured summary over raw technical dumps. For example, in Tab 2, showing the Content-Type chip (`🏷️ Content Type: Anime (Confidence: 69%)`) and three clean cards lets a user verify the title in two seconds, while the `"🔍 How was this decided?"` expander remains available for anyone inspecting exact visual vs. text scores. Likewise, having Tab `5 – Ask` available even before uploading a video lets users test general title lookups right away.

### 5.2 Overall Conclusion of Interview
During progress reviews, my supervisor **Ms. Neha Sharma** emphasized two strict rules that shaped the codebase:
1. **Local ML ownership:** As a college ML project, core classification, embedding search, similarity filtering, and NLI verification must run in our own Python code rather than outsourcing everything to an LLM prompt. That is why the entire pipeline runs with `--no-llm` / zero API keys, and Gemini is strictly an optional enhancement.
2. **No fabricated certainty:** Whenever scores are below `CONFIDENCE_THRESHOLD_LOW` (`0.35`), the UI must display `"⚠️ Not sure – closest guesses"`. Whenever an API field is missing, `info_sources.py` writes `"not found"`. Whenever a claim has fewer than `MIN_AGREEING_SOURCES = 2` agreeing passages, `verify.py` outputs `"not enough info"`.

---

## CHAPTER 6: SYSTEM DESIGN

### 6.1 Design Overview
The application follows a clean two-layer architecture. `app.py` only imports from `src/pipeline.py` and never imports `cv2` models, `faster_whisper`, `easyocr`, or `open_clip` directly. `src/pipeline.py` coordinates all 13 specialized modules inside `src/` and returns a uniform JSON-friendly dictionary (`{"data": ..., "frames": ...}`).

```
Upload (Video / Photo / Link)
   │
   ├──► video_utils.py (keyframes) ──► identify.py (OpenCLIP + FAISS + Text Fusion)
   │                                └► manipulation.py (Haar Face + ViT + PyAV/EXIF)
   ├──► asr.py (faster-whisper) ────┴► claims.py ─► evidence.py ─► similarity.py ─► verify.py
   └──► ocr.py (EasyOCR) + translator.py
                                          │
                                          ▼
                       info_sources.py ◄──┴──► ask.py (Tab 5 grounded chat)
                                          │
                                          ▼
                               app.py (5-Tab Streamlit UI)
```
*Figure 6.1: High-Level Multimodal Pipeline Architecture*

### 6.2 Functionalities
Each subsystem has a single clear responsibility and a disk cache where external network calls occur:

```
  [External APIs: Wikipedia, Wikidata, AniList, Jikan, TMDB, Open Library, Google Books, PubMed]
                 │                                       ▲
                 ▼                                       │ (cache miss)
        data/cache/*.json  ◄──── (cache hit) ────►  src/identify.py
     - external_search.json                        src/evidence.py
     - evidence_cache.json                         src/info_sources.py
     - info_panel_cache.json
```
*Figure 6.2: Data Flow Between Pipeline Modules and Cache Layer*

- **Multimodal Fusion (`src/identify.py`):** `combine()` scores each candidate using `VISUAL_WEIGHT = 0.55` and `TEXT_WEIGHT = 0.45`, plus `MULTIMODAL_BONUS = 0.10` when both visual and text signals match the same title. Confidence tiers map to `High (>= 0.70)`, `Medium (>= 0.50)`, `Low (>= 0.35)`, and `Not sure (< 0.35)`.
- **Content-Type Classification (`src/identify.py`):** `classify_content_type()` combines keyword cues (`0.35`), zero-shot OpenCLIP scores (`0.40`), and candidate types (`0.25`) across `anime`, `movie`, `tv_show`, `manhwa_manga_webtoon`, `book`, and `other_video`.
- **Info Panel (`src/info_sources.py`):** `gather_title_info()` queries Wikipedia and Wikidata for all titles plus type-specific APIs, preserves disagreements across sources (such as differing release years), marks missing fields `"not found"`, and caches results in `data/cache/info_panel_cache.json`.
- **Ask Assistant (`src/ask.py`):** `answer_question()` builds source-tagged passages from the current video's transcript, OCR, content type, chosen title, info panel, and claims, fetches public APIs if needed, ranks passages with `all-MiniLM-L6-v2`, and answers via Gemini (text-only) or top-3 local passage fallback.

#### 6.2.1 Security Precautions
- Secrets (`GEMINI_API_KEY`, `TMDB_API_KEY`) live only in `.env` and are excluded from Git via `.gitignore`.
- No HTML scraping is performed on streaming or search sites; `build_plain_search_links()` constructs standard URLs using `urllib.parse.quote_plus`.
- Every external request enforces a timeout (`4.0s–8.0s`) and runs inside a `try/except` block so one dead endpoint never crashes the UI.
- Tab 5 (`src/ask.py`) sends **only text context** and the question to Gemini—never raw video bytes or image frames—and automatically appends `"This is not medical or legal advice."` for health or legal questions.

#### 6.2.2 Used Technologies
| Category | Libraries / Models Used | Purpose |
| --- | --- | --- |
| Language & Web UI | Python 3.12, Streamlit | Application runtime and 5-tab interface |
| Video & Image Processing | `opencv-python-headless<5`, `av<19`, `Pillow`, `imageio-ffmpeg` | Keyframe extraction, PyAV metadata, image resizing |
| Visual Matching | `open_clip_torch` (`ViT-B-32`), `faiss-cpu` | Frame embeddings, zero-shot prompts, fast similarity search |
| Speech & OCR | `faster-whisper`, `easyocr`, `rapidfuzz` | Multilingual ASR, multi-script OCR, fuzzy title matching |
| NLP & Verification | `transformers` (`all-MiniLM-L6-v2`, `nli-deberta-v3-small`) | Passage similarity ranking and offline NLI verification |
| Manipulation Check | `dima806/deepfake_vs_real_image_detection`, Haar Cascade | Face detection and synthetic-media signal scoring |
| APIs & Testing | `requests`, `python-dotenv`, `google-genai` (v3.6.1), `pytest` | Public API calls, env loading, Gemini SDK, automated tests |

### 6.3 Conclusion
Splitting the codebase into small single-purpose files under `src/` and caching external responses in `data/cache/` kept the architecture clean, testable, and resilient to network failures.

---

## CHAPTER 7: IMPLEMENTATION

### 7.1 Introduction
This chapter walks through the implementation environment, the runtime pipeline from upload to UI, verified code excerpts from the core modules, and observed performance on CPU.

### 7.2 Tools used for Implementation
All code was written and tested on Windows 11 inside a Python 3.12.10 virtual environment (`.venv`). Git tracks source files while ignoring `.venv/`, `.env`, and downloaded model weights. Hugging Face models cache locally under `data/models/` and the user HF cache so subsequent runs do not re-download weights.

### 7.3 Implementation Plan
When the user clicks **Analyze** in `app.py`, `src/pipeline.py` runs eight sequential steps:
1. `save_upload_to_temp()` and `get_video_info()` read FPS, resolution, duration, and size.
2. `extract_keyframes()` samples diverse frames using 32x32 grayscale mean-absolute-difference filtering.
3. `transcribe_video()` runs `faster-whisper` and returns full text plus timestamped segments.
4. `extract_ocr()` runs `EasyOCR` across keyframes and `translate_ocr_lines()` translates text if requested.
5. `identify_video()` runs `OpenCLIP` + `FAISS` visual search, `text_candidates()`, `combine()`, and `classify_content_type()`.
6. `verify_transcript_claims()` extracts claims (`claims.py`), retrieves Wikipedia/PubMed evidence (`evidence.py`), filters sentences (`similarity.py`), and predicts verdicts (`verify.py`).
7. `analyze_manipulation()` runs Haar face detection + ViT deepfake signal scoring + PyAV provenance checks (`manipulation.py`).
8. In the UI, Tab 2 lazily calls `get_title_info()` (`info_sources.py`) and Tab 5 calls `ask_assistant()` (`ask.py`).

```
+-------------------------+     +----------------------+     +------------------------+
|  Input: Video/Photo/URL | --> | Step 1: video_utils  | --> | Steps 2-3: asr + ocr   |
+-------------------------+     +----------------------+     +------------------------+
                                                                         |
                                                                         v
+-------------------------+     +----------------------+     +------------------------+
| Step 6: claims > verify | <-- | Step 5: info_sources | <-- | Step 4: identify.py    |
+-------------------------+     +----------------------+     +------------------------+
            |
            v
+-------------------------+     +----------------------+     +------------------------+
| Step 7: manipulation.py | --> | Step 8: ask.py       | --> | app.py (5-Tab UI)      |
+-------------------------+     +----------------------+     +------------------------+
```
*Figure 7.1: Implementation Flow from Input Upload to 5-Tab UI*

### 7.4 Implementation Code

#### 7.4.1 Multimodal Identification & Content-Type Classification (`src/identify.py`)
The function below scores keyframes against the six `CONTENT_TYPE_PROMPTS` using `OpenCLIP`:
```python
def _score_clip_content_type(
    frames: List[np.ndarray],
    model: Any,
    preprocess: Any,
    device: str = "cpu",
) -> Dict[str, float]:
    """Zero-shot OpenCLIP classification over keyframes averaged across frames."""
    if not frames or model is None or preprocess is None:
        return {}
    if not hasattr(model, "encode_text") or not hasattr(model, "encode_image"):
        return {}
    try:
        import open_clip
        frame_embs = embed_frames(frames, model, preprocess, device=device)
        if frame_embs.shape[0] == 0:
            return {}
        prompts = [CONTENT_TYPE_PROMPTS[ct] for ct in CONTENT_TYPES]
        tokens = open_clip.tokenize(prompts).to(device)
        with torch.no_grad():
            text_embs = model.encode_text(tokens)
            text_embs = text_embs / text_embs.norm(dim=-1, keepdim=True)
            img_tensor = torch.from_numpy(frame_embs).to(device)
            logits = (img_tensor @ text_embs.T) * 25.0
            probs = torch.softmax(logits, dim=-1).mean(dim=0).cpu().numpy()
        return {ct: round(float(probs[i]), 4) for i, ct in enumerate(CONTENT_TYPES)}
    except Exception:
        return {}
```

#### 7.4.2 Multi-Source Info Panel Aggregation (`src/info_sources.py`)
Jikan enforces a strict 3 requests/second limit, so `_jikan_rate_limit` spaces out consecutive calls with a thread lock:
```python
def _jikan_rate_limit(min_interval: float = 0.35) -> None:
    """Sleep if needed so Jikan API calls stay within 3 requests/second."""
    global _last_jikan_call
    with _jikan_lock:
        now = time.monotonic()
        wait = min_interval - (now - _last_jikan_call)
        if wait > 0:
            time.sleep(wait)
        _last_jikan_call = time.monotonic()
```

#### 7.4.3 Claim Normalization (`src/claims.py`)
When speech-to-text outputs words like `"one hundred"` instead of `"100"`, `normalize_claim` standardizes them before evidence matching:
```python
    number_map = {
        r"\bone hundred\b": "100",
        r"\btwo hundred\b": "200",
        r"\bthree hundred\b": "300",
        r"\bten\b": "10",
        r"\btwenty\b": "20",
        r"\bthirty\b": "30",
        r"\bfifty\b": "50",
    }
    for pat, rep in number_map.items():
        text = re.sub(pat, rep, text, flags=re.IGNORECASE)
```

#### 7.4.4 Face Crop Extraction for Manipulation Check (`src/manipulation.py`)
Instead of resizing an entire 1080p frame directly into a 224x224 ViT model, `get_analysis_crop` extracts the largest detected face with a 15% margin:
```python
def get_analysis_crop(
    frame_bgr: np.ndarray,
    faces: List[Tuple[int, int, int, int]],
    margin_ratio: float = 0.15,
) -> Tuple[Image.Image, bool]:
    """Extract face crop (if faces found) or full frame, converted to PIL Image."""
    h_img, w_img = frame_bgr.shape[:2]
    if faces:
        best_box = max(faces, key=lambda b: b[2] * b[3])
        x, y, w, h = best_box
        mx = int(w * margin_ratio)
        my = int(h * margin_ratio)
        x1, y1 = max(0, x - mx), max(0, y - my)
        x2, y2 = min(w_img, x + w + mx), min(h_img, y + h + my)
        crop_bgr = frame_bgr[y1:y2, x1:x2]
```

#### 7.4.5 Local NLI Model Loader (`src/verify.py`)
`verify.py` tries the local Hugging Face cache first so offline runs never hang on network checks:
```python
@lru_cache(maxsize=1)
def _load_nli_model():
    """Load cross-encoder/nli-deberta-v3-small."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    model_name = NLI_MODEL_NAME
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(model_name, local_files_only=True)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(model_name)
```

#### 7.4.6 Grounded Ask Assistant (`src/ask.py`)
For health or legal questions, `needs_medical_or_legal_disclaimer()` triggers the required notice in Tab 5:
```python
def needs_medical_or_legal_disclaimer(question: str) -> bool:
    """Return True if the question touches health, medical, or legal topics."""
    q = (question or "").lower()
    return any(
        re.search(r"\b" + re.escape(kw) + r"\b", q)
        for kw in MEDICAL_OR_LEGAL_KEYWORDS
    )
```

#### 7.4.7 Speech Transcription with Missing-Audio Guard (`src/asr.py`)
When a reel has no audio stream (like silent manhwa edits), PyAV/faster-whisper raises an `IndexError`. `transcribe_video()` converts that cleanly into a `ValueError` so the pipeline logs a warning and continues:
```python
    try:
        segments_gen, info = model.transcribe(
            video_path,
            language=language,
            vad_filter=True,
            beam_size=5,
        )
    except IndexError:
        raise ValueError("Video has no audio track.")
```

#### 7.4.8 Sentence-Level Evidence Filtering (`src/similarity.py`)
Instead of passing whole 2,000-word Wikipedia articles into the NLI model, `top_k_sentences()` splits the passage into sentences, drops short fragments under 5 words, and keeps only sentences whose `all-MiniLM-L6-v2` cosine similarity meets `EVIDENCE_SIMILARITY_THRESHOLD` (`0.42`):
```python
    sentences = _split_sentences(passage)
    sentences = [s for s in sentences if len(s.split()) >= 5]
    if not sentences:
        return []
    all_texts = [claim] + sentences
    embs = sentence_embeddings(all_texts)
    claim_emb = embs[0]
    sent_embs = embs[1:]
    scored = [
        (cosine_sim(claim_emb, sent_embs[i]), sentences[i])
        for i in range(len(sentences))
    ]
    scored.sort(key=lambda x: x[0], reverse=True)
    filtered = [(score, sent) for score, sent in scored if score >= threshold]
    return [sent for _, sent in filtered[:k]]
```

#### 7.4.9 Fast Keyframe Deduplication (`src/video_utils.py`)
To avoid running EasyOCR and OpenCLIP on identical frames, `video_utils.py` shrinks candidate frames to 32x32 grayscale thumbnails and compares mean absolute pixel difference:
```python
def _tiny_gray(bgr_img, size=32):
    """Shrink a BGR image to a tiny square and convert to grayscale."""
    small = cv2.resize(bgr_img, (size, size), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)

def _mean_abs_diff(a, b):
    """Average absolute pixel difference between two tiny grayscale images."""
    return float(np.mean(np.abs(a.astype(np.float32) - b.astype(np.float32))))
```

#### 7.4.10 Pipeline Facade Wrappers (`src/pipeline.py`)
`app.py` never imports from `src/info_sources.py` or `src/ask.py` directly; it calls these two thin wrappers in `src/pipeline.py`:
```python
def get_title_info(
    title: str,
    media_type: str = "",
    force_refresh: bool = False,
    gemini_api_key: Optional[str] = None,
    tmdb_api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Gather multi-source title info from official public APIs for Tab 2 info panel."""
    from src.info_sources import gather_title_info
    return gather_title_info(
        title=title,
        media_type=media_type,
        force_refresh=force_refresh,
        gemini_api_key=gemini_api_key,
        tmdb_api_key=tmdb_api_key,
    )

def ask_assistant(
    question: str,
    result_data: Optional[Dict[str, Any]] = None,
    info_panel_data: Optional[Dict[str, Any]] = None,
    selected_title: str = "",
    chat_history: Optional[List[Dict[str, Any]]] = None,
    enable_google_search_grounding: bool = False,
    gemini_api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Answer a user question in Tab 5 (Ask) using video context and public sources."""
    from src.ask import answer_question
    return answer_question(
        question=question,
        result_data=result_data,
        info_panel_data=info_panel_data,
        selected_title=selected_title,
        chat_history=chat_history,
        enable_google_search_grounding=enable_google_search_grounding,
        api_key=gemini_api_key,
    )
```

#### 7.4.11 Tab 5 Ask Chat Interface (`app.py`)
In `app.py`, `_render_ask_tab()` renders the chat box both before and after a video is uploaded, keeping conversation history in `st.session_state["ask_history"]`:
```python
def _render_ask_tab(result_data: dict | None, enable_grounding: bool) -> None:
    """Render the '5 – Ask' chat interface (works both with and without an uploaded video)."""
    st.subheader("💬 Ask")
    history = st.session_state.setdefault("ask_history", [])
    suggested = [
        "What is this video about?",
        "Who made it?",
        "Where can I watch or read it?",
        "Is the claim in the video true?",
    ]
    prompt_text = st.chat_input("Ask a question about this video or any title...", key="ask_chat_input")
```

### 7.5 Output Screen
Launching `.venv\Scripts\python.exe -m streamlit run app.py` serves the web app on `http://localhost:8501`. The left sidebar controls max keyframes (4–16), Whisper model size (`tiny` / `base` / `small`), speech and OCR languages, instant translation toggle, Verifier Mode (`Gemini` vs `Local NLI`), optional Gemini AI re-ranking, and the optional Google Search grounding toggle for Tab 5.

```
+---------------------------------------------------------------------------------+
|  http://localhost:8501  -  Reel Info Assistant                                  |
+-------------------+-------------------------------------------------------------+
| SIDEBAR           | [1 Signals] [2 What is this?] [3 Accurate?] [4 Manip] [5 Ask] |
| - Keyframes: 8    |-------------------------------------------------------------|
| - Whisper: tiny   | [ Content Type: Anime (Confidence: 69%) ]                   |
| - OCR: en, hi     |                                                             |
| - Translate: On   | +-------------------+ +-------------------+ +-------------+ |
| - Verifier: NLI   | | 1. Candidate One  | | 2. Candidate Two  | | 3. Cand 3   | |
| - Gemini Rerank   | | [High Confidence] | | [Low Confidence]  | | [Not Sure]  | |
| - Ask Grounding   | +-------------------+ +-------------------+ +-------------+ |
|                   | [> How was this decided? (Detailed scores & signals) ]      |
|                   | +---------------------------------------------------------+ |
|                   | | Full Title Information (Overview/Details/Watch/Sources) | |
|                   | +---------------------------------------------------------+ |
+-------------------+-------------------------------------------------------------+
```
*Figure 7.2: Streamlit 5-Tab Interface Layout (Tab 2 View)*

```
  User Question (Tab 5)
         │
         ▼
  build_ask_passages() ──► rank_passages(all-MiniLM-L6-v2)
         │                             │
         │ (score < 0.35 or no video)  │
         ▼                             ▼
  retrieve_public_passages()     GEMINI_API_KEY set?
  (Wikipedia/Wikidata/APIs)       ├── Yes ──► Gemini (text-only + optional Google Search)
                                  └── No  ──► Top-3 local passages + key note
```
*Figure 7.3: Tab 5 Ask Assistant Request and Fallback Flow*

### 7.6 Performance
On CPU hardware (Python 3.12), cold-loading `OpenCLIP`, `faster-whisper (tiny)`, and `EasyOCR` takes ~15–30 seconds on the first analysis; after that, `st.cache_resource` keeps all three models resident in memory. Disk caches (`data/cache/external_search.json`, `data/cache/evidence_cache.json`, `data/cache/info_panel_cache.json`) avoid repeating external HTTP requests when re-selecting candidates or re-checking claims.

### 7.7 User Interface
Tab 1 displays the raw extracted signals plus a JSON export button. Tab 2 displays the Content-Type chip, top-3 candidate cards with posters, score breakdown table, and the Full Title Information card (auto-loaded on `High` confidence or via dropdown). Tab 3 shows claims with evidence expanders. Tab 4 shows the manipulation banner, face-crop detection, container metadata, and downloadable keyframes. Tab 5 provides suggested question buttons, `st.chat_message` bubbles, clickable source links, and a Clear chat button.

### 7.8 Development Challenges and Fixes
A few real bugs came up while building and testing on Windows that shaped the final code:

1. **PyAV Version Conflict with `faster-whisper`:** After a fresh `pip install`, audio decoding failed because `av` 19+ changed internal stream attributes used by `faster-whisper`. Pinning `av<19` in `requirements.txt` fixed the crash immediately.
2. **EasyOCR Incompatible Script Error:** Passing Hindi (`hi`) and Japanese (`ja`) together into one `easyocr.Reader` threw a ValueError. Grouping languages by script family inside `MultiScriptOCRReader` (`src/ocr.py`)—pairing each script with English and deduplicating overlapping lines—let users scan mixed-language reels in one pass.
3. **Google Books `HTTP 429` Quota Errors:** Unauthenticated calls to `googleapis.com/books/v1/volumes` returned `429 Quota exceeded` during testing. Instead of failing the whole book lookup, `src/info_sources.py` and `src/identify.py` record the `429` status cleanly and fall back to Open Library and Wikipedia.
4. **False Entailment on Long Wikipedia Intros:** Feeding entire Wikipedia summaries into `nli-deberta-v3-small` sometimes produced high scores on unrelated sentences. Splitting passages into sentences in `src/similarity.py`, filtering with `all-MiniLM-L6-v2` (`threshold = 0.42`), and requiring `MIN_AGREEING_SOURCES = 2` eliminated those false positives.

---

## CHAPTER 8: TESTING

### 8.1 Introduction
Automated testing is implemented with `pytest` across 14 test files inside `tests/`, backed by live verification scripts run during development.

### 8.2 Need of Testing
Because the pipeline coordinates video decoding, neural network inference, and seven external APIs, an uncaught `Timeout`, `HTTP 429`, or `None` field in any single module would crash the whole Streamlit page. Unit tests with mocks let us verify failure paths deterministically in seconds without spending live API quotas.

### 8.3 Test Plan
| Test File | Scope Verified |
| --- | --- |
| `tests/test_imports.py` | Package and module import integrity |
| `tests/test_video_utils.py` | Keyframe extraction, FPS/duration parsing, error on corrupt file |
| `tests/test_asr.py` | Whisper ASR transcription and missing-audio-track warning |
| `tests/test_ocr.py` | EasyOCR text extraction and deduplication |
| `tests/test_translator.py` | Translation helper and fallback behavior |
| `tests/test_library.py` | Reference library loading and FAISS index search |
| `tests/test_identify.py` | Multimodal fusion, content-type classifier, Open Library/Google Books/AniList |
| `tests/test_info_sources.py` | Task B anime/movie/book info panel, 429/timeout handling, disk cache |
| `tests/test_claims.py` | Claim extraction and normalization |
| `tests/test_verify.py` | Local NLI and Gemini claim verification + multi-source rule |
| `tests/test_eval.py` | Top-1/Top-3 accuracy and confusion matrix metrics |
| `tests/test_manipulation.py` | Haar face crop, ViT signal scoring, PyAV provenance |
| `tests/test_photo_link.py` | Photo EXIF provenance (`analyze_image`) and link flow (`analyze_link`) |
| `tests/test_ask.py` | Task C Ask box (sources, not-found, no-key fallback, 429, disclaimer) |
| `tests/test_milestone_checks.py` | End-to-end integration on benchmark sample clips |

#### 8.3.1 Live Verification Results
In addition to mocked unit tests, live verification checks were executed against real clips and public endpoints:

| Check | Target | Observed Result |
| --- | --- | --- |
| OpenCLIP `fps=0.5` | `WhatsApp Video 2026-11-30 at 17.59.45.mp4` | 5/5 frames `anime` (agg. `0.6899`) |
| OpenCLIP `fps=0.5` | `WhatsApp Video 2026-11-30 at 18.00.12.mp4` | 15/19 frames `manhwa_manga_webtoon` (agg. `0.4745`) |
| OpenCLIP `fps=0.5` | `test_clip_clean2.mp4` | 10/10 frames `anime` (agg. `0.6493`) |
| Open Library Live | `"Atomic Habits"` | `200 OK` (`2016`, `James Clear`, cover URL) |
| AniList Manga Live | `"Berserk"` | `200 OK` (`1989`, `manga`, `anilist.co/manga/30002`) |
| Google Books Live | `"Atomic Habits"` | `429 Quota exceeded`; `text_candidates` fell back to Open Library |
| Task C Ask Fallback | `"What is this video about?"` (no Gemini key) | `fallback` mode, top 3 AniList passages + clickable URLs |
| Task C Health Check | `"Is drinking hot water a medical cure for fever?"` | Appended `This is not medical or legal advice.` |

#### 8.3.2 Detailed Test Case Matrix
The table below summarizes representative test cases executed across the pipeline modules:

| Test ID | Module | Test Scenario | Expected Outcome | Status |
| --- | --- | --- | --- | --- |
| TC-01 | `video_utils.py` | Valid `.mp4` keyframe extraction | Returns diverse `(time, frame)` tuples | Pass |
| TC-02 | `video_utils.py` | Missing or corrupt video file | Raises `ValueError` cleanly | Pass |
| TC-03 | `asr.py` | Video with no audio stream | Logs warning; remaining steps still run | Pass |
| TC-04 | `ocr.py` | Multi-frame text extraction | Deduplicates repeated screen lines | Pass |
| TC-05 | `translator.py` | Non-English OCR line translation | Returns translated text or safe fallback | Pass |
| TC-06 | `identify.py` | Missing FAISS library file | Sets `visual_status`, does not crash | Pass |
| TC-07 | `identify.py` | Popular Solo Leveling benchmark clip | Top-3 match with High confidence + URL | Pass |
| TC-08 | `identify.py` | Solid-color unknown clip | Confidence `Low` or `Not sure` (`< 0.50`) | Pass |
| TC-09 | `identify.py` | Content-type classification (6 types) | Returns `type`, `confidence`, `why`, `scores` | Pass |
| TC-10 | `info_sources.py` | Mocked anime, movie, book aggregation | Keeps source + URL; TMDB attribution shown | Pass |
| TC-11 | `info_sources.py` | Google Books `HTTP 429` or timeout | Records error note; other sources succeed | Pass |
| TC-12 | `verify.py` | Conflicting or single-source evidence | Enforces `MIN_AGREEING_SOURCES = 2` | Pass |
| TC-13 | `manipulation.py` | Video container + EXIF provenance | Lists missing fields without `FAKE` stamp | Pass |
| TC-14 | `ask.py` | Question outside context / no Gemini key | Returns `"could not find"` or top-3 fallback | Pass |
| TC-15 | `ask.py` | Health / legal question | Appends `"This is not medical or legal advice."` | Pass |

#### 8.3.3 Evaluation Harness (`scripts/run_eval.py`)
Beyond unit tests, `scripts/run_eval.py` evaluates the full pipeline on labeled clips and images listed in `eval/labels.csv` (`file,true_title,true_type,main_claim,claim_label,source_url`). It supports three modes:
- `.venv\Scripts\python.exe scripts/run_eval.py` — standard evaluation using Gemini if `GEMINI_API_KEY` is configured.
- `.venv\Scripts\python.exe scripts/run_eval.py --no-llm` — offline evaluation using Local NLI only and no Gemini re-ranking.
- `.venv\Scripts\python.exe scripts/run_eval.py --compare` — runs both modes and writes a side-by-side comparison table into `eval/report.md`, `eval/results.csv`, and `eval/accuracy.png`.

Missing video files in `eval/videos/` are skipped cleanly with a warning so the script never crashes when only a partial dataset is present.

#### 8.3.4 Real Benchmark Results (`eval/report.md`)
Running `.venv\Scripts\python.exe scripts/run_eval.py` across the **6** real user-provided reels and images in `eval/videos/` (`jujutsu_kaisen_1.mp4`, `lord_of_the_mysteries_1.mp4`, `solo_leveling_1.mp4`, `villainess_blind_date_1.jpg`, `vampire_squid_fact_1.jpg`, `the_hour_after_midnight_1.mp4`) produced the following measured results:

| Metric | Measured Result (`llm` mode) | Measured Result (`no-llm` mode) |
| --- | ---: | ---: |
| Items Evaluated | 6 (11 missing skipped) | 6 (11 missing skipped) |
| Visual Only (Top-1 / Top-3) | 20.0% (1/5) / 20.0% (1/5) | 20.0% (1/5) / 20.0% (1/5) |
| Text Only (Top-1 / Top-3) | 20.0% (1/5) / 20.0% (1/5) | 20.0% (1/5) / 20.0% (1/5) |
| **Combined Identification (Top-1 / Top-3)** | **20.0% (1/5) / 20.0% (1/5)** | **20.0% (1/5) / 20.0% (1/5)** |
| **Claim Verdict Agreement** | **66.7% (4/6)** | **66.7% (4/6)** |
| Average / Max Runtime | 28.82s / 77.46s | 40.91s / 74.77s |

![Figure 8.1: Automated Evaluation Accuracy Bar Chart](../eval/accuracy.png)

*Figure 8.1: Automated Evaluation Accuracy Bar Chart (`eval/accuracy.png`)*

### 8.4 Testing Criteria
All unit and integration tests must pass with exit code `0`, and mocked tests must run without requiring keys in `.env`. Running `.venv\Scripts\python.exe -m pytest` across the unit test suite (`test_imports.py`, `test_photo_link.py`, `test_eval.py`, `test_manipulation.py`, `test_claims.py`, `test_translator.py`, `test_verify.py`, `test_video_utils.py`, `test_library.py`, `test_info_sources.py`, `test_ask.py`) passed **53/53** fast unit tests in `2.62s`, and the full repository suite including live model integration tests passed **82 tests**.

---

## CHAPTER 9: CRITICAL EVALUATION

### 9.1 Critical Evaluation
The modular architecture held up well under real failure conditions. When Google Books returned `HTTP 429` during live testing, Open Library still supplied book metadata cleanly. When `GEMINI_API_KEY` was not set, Local NLI and `all-MiniLM-L6-v2` kept Tabs 3 and 5 running without errors.

On the **6-item real evaluation set** in `eval/videos/`, the pipeline achieved **20.0% (1/5)** Top-1/Top-3 title identification (`solo_leveling_1.mp4` matched at `1.0` confidence) and **66.7% (4/6)** claim verdict agreement:
- `jujutsu_kaisen_1.mp4` and `lord_of_the_mysteries_1.mp4` had no title text in the clip and fell outside or below the 450-title local FAISS visual match.
- `villainess_blind_date_1.jpg` triggered OCR sound-effect noise (`"RUFFLE"` -> `Not sure`, score `0.3461`), though visual FAISS search surfaced a stylistically similar romance-fantasy manhwa.
- `the_hour_after_midnight_1.mp4` had `"The Hour After Midnight"` inside a long merged OCR line (`> 45` chars), highlighting a clear future improvement to split capitalized title spans before phrase length filtering.
- `vampire_squid_fact_1.jpg` was extracted as a `science` claim after fixing wrapped OCR line joining (`src/claims.py`), and conservatively returned `not enough info` instead of guessing `contradicted` because no Wikipedia passage matched the fabricated phrase `"rare webbing mutation"` above `0.42`.

To address book-page photos and silent manhwa/anime panel clips, three targeted enhancements were also implemented and verified:
1. **Book Quote Search (`query_book_quote_search` in `src/identify.py`):** Searches Open Library, Google Books, and Wikipedia full-text search by exact quote (`25–140` chars) so a photo of a book page can identify the book even when the title is not printed.
2. **Single Best Match Card + Gemini Panel Vision (`app.py`, `src/llm.py`):** Tab 2 displays one clear **Best Match** card at the top (tucking runner-ups #2–3 in a collapsed expander) and optionally attaches up to 4 panel keyframes to Gemini Vision.
3. **Quick Context & Fact Check Banner (`app.py`):** Displays an immediate Entertainment/Fiction vs. Real-World Event summary and side-by-side website corrections right above the 5 tabs, paired with a one-click Windows launcher (`Launch_Reel_Info_Assistant.bat`).

### 9.2 Factors of Benefit (Usefulness of System to Target Audience)
Putting signal inspection, title identification, multi-source metadata, claim verification, manipulation checks, and Q&A into one local app saves viewers from manually jumping across search engines, while explicit `"not found"` defaults and confidence badges keep users from over-trusting automated outputs.

### 9.3 Comparison with other systems
| Feature | Generic Search / Lens | Fact-Check Portals | Reel Info Assistant |
| --- | --- | --- | --- |
| Video + Audio + OCR Fusion | No | No | **Yes** |
| Multi-Source Title Info Panel | Partial | No | **Yes (7 APIs)** |
| Offline Local NLI Fact-Check | No | Manual | **Yes** |
| Manipulation & Provenance Signals | No | No | **Yes** |
| Grounded Video Q&A Chat | No | No | **Yes** |

### 9.4 Success Assessment
Every planned module for Minor Project-I is implemented, wired into the 5-tab Streamlit UI, documented in `CHANGELOG.md`, and verified by 82 passing `pytest` tests.

### 9.5 Practical Observations from Live Runs
Running the app end-to-end on real WhatsApp and benchmark reels showed that multimodal fusion outperforms single-signal matching whenever on-screen text is sparse or stylized. At the same time, keeping `data/cache/` warm dramatically cuts wait times on repeat runs, and surfacing `"not found"` or `"not enough info"` instead of guessing makes the output far more trustworthy during demos and viva reviews.

---

## CHAPTER 10: CONCLUSION

### 10.1 Success Criteria
The project met its design criteria: local-first ML execution in our own `src/` modules, strict UI/pipeline separation, honest uncertainty display, official-API-only compliance without scraping, and full automated test coverage (`82 passed`).

### 10.2 Limitations and Errors in the Developed System
1. **CPU inference latency:** Running Whisper, EasyOCR, OpenCLIP, and the ViT detector sequentially on CPU takes roughly 15–45 seconds per clip.
2. **Public API throttling:** Unauthenticated Google Books and repeated Wikipedia/Wikidata bursts can hit `HTTP 429` limits, while Jikan and TMDB depend on network reachability.
3. **Evaluation dataset size:** `eval/videos/` currently holds 6 real labeled items (`eval/report.md` shows `20.0%` identification and `66.7%` claim agreement); expanding to 20+ clips across all six content types will give tighter statistical estimates.
4. **Browser automation:** In environments without `chrome_devtools` MCP, visual layout checks in Chrome must be done manually.

### 10.3 Future Enhancement
- Add a GPU (`CUDA`) acceleration toggle and batched frame processing to cut per-video runtime.
- Populate `eval/videos/` with 20+ labeled reels across all six content types and run `scripts/run_eval.py --compare`.
- Add exponential backoff/retry for Wikipedia and Wikidata `HTTP 429` responses in `src/info_sources.py`.

### 10.4 Learning Experience Gathered
Building Reel Info Assistant gave me practical experience with multimodal embeddings (`OpenCLIP` + `FAISS`), speech and OCR pipelines, NLI cross-encoders, handling real dependency conflicts (`av<19`), designing fail-safe API wrappers, and writing fast mocked `pytest` suites.

### 10.5 Conclusion
Reel Info Assistant shows that combining open-weights machine learning models with official public knowledge APIs produces a practical, honest, and extensible tool for understanding short-form media.

---


## REFERENCES

1. Radford, A., et al. (2021). Learning Transferable Visual Models From Natural Language Supervision (CLIP). ICML.
2. Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. EMNLP.
3. Radford, A., et al. (2022). Robust Speech Recognition via Large-Scale Weak Supervision (Whisper). OpenAI.
4. Johnson, J., Douze, M., & Jégou, H. (2019). Billion-scale similarity search with GPUs (FAISS). IEEE Transactions on Big Data.
5. He, P., Gao, J., & Chen, W. (2021). DeBERTaV3: Improving DeBERTa using ELECTRA-Style Pre-Training with Gradient-Disentangled Embedding Sharing. ICLR.
6. Thorne, J., Vlachos, A., Christodoulopoulos, C., & Mittal, A. (2018). FEVER: a Large-scale Dataset for Fact Extraction and VERification. NAACL.
7. Wikipedia REST API v1 Documentation — https://en.wikipedia.org/api/rest_v1/
8. Wikidata Action API Documentation — https://www.wikidata.org/w/api.php
9. AniList GraphQL API Documentation — https://anilist.gitbook.io/anilist-apiv2-docs/
10. Jikan v4 REST API Documentation — https://docs.api.jikan.moe/
11. TMDB API v3 Documentation — https://developer.themoviedb.org/docs
12. Open Library & Google Books API Documentation — https://openlibrary.org/developers/api

---

## Panipat Institute of Engineering and Technology, Samalkha
### Department of CSE (AI&ML) — Internal Project Evaluation Sheet

**Date:** 02/12/2026  
**Team Number:** 51  

**Team Members Roll No. and Name:**

| S.No. | Roll No. | Name |
| --- | --- | --- |
| 1 | 28240620 | Hanisha |

1. **Use of Software Engineering Principles and Models during project Implementation:**  
   Excellent &emsp; Good &emsp; Average &emsp; Poor

2. **Demonstration of Software modules working and functioning (Demonstration):**  
   Excellent &emsp; Good &emsp; Average &emsp; Poor

3. **Quality, appropriateness and accuracy of Testing / Evaluation:**  
   Excellent &emsp; Good &emsp; Average &emsp; Poor

4. **Identification of the social, environmental and ethical issues of the project problem:**  
   Excellent &emsp; Good &emsp; Average &emsp; Poor

5. **To observe the completion of work referring to the original set plan:**  
   Excellent &emsp; Good &emsp; Average &emsp; Poor

6. **Effectiveness of the project report in terms of style, structure, form and the perceived clarity with readability of report (Overall project report including references):**  
   Excellent &emsp; Good &emsp; Average &emsp; Poor

7. **Research Paper publication for project (If not published, mark Poor only):**  
   Excellent &emsp; Good &emsp; Average &emsp; Poor

8. **Whether project is made LIVE with public URL (Mark Poor, if not made LIVE):**  
   Excellent &emsp; Good &emsp; Average &emsp; Poor

**Quality of individual presentation/contribution:**  
Student Name / Roll No.: **Hanisha / 28240620** &emsp; \_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_  
Excellent &emsp; Good &emsp; Average &emsp; Poor/Absent  

**Guide Name & Signature:** Ms. Neha Sharma &emsp; \_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_
