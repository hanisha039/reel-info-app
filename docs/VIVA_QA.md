# Viva / Reviewer Q&A (20 Questions)

1. **Why does `app.py` only import from `src/pipeline.py`?**  
   To keep the UI separate from ML logic. `app.py` handles Streamlit widgets and display, while `src/pipeline.py` orchestrates all backend modules and returns plain JSON-friendly dicts and lists.

2. **What happens if one ML model fails or a file has no audio?**  
   Every step in `src/pipeline.py` is wrapped in `try/except`. Failures are recorded in `data["errors"]` and shown as warnings in the UI so the rest of the pipeline keeps running without crashing.

3. **Why did you pin `av<19` and `opencv-python-headless<5` in `requirements.txt`?**  
   `faster-whisper` breaks on PyAV 19+, and OpenCV 5.x removed `cv2.CascadeClassifier` and `cv2.data.haarcascades`, which we use for zero-download face detection.

4. **How are keyframes extracted in `src/video_utils.py`?**  
   It samples frames along the video and selects up to `max_frames` frames that represent visual scene changes (histogram differences) rather than uniform blank frames.

5. **How does speech recognition (`src/asr.py`) work offline?**  
   It uses `faster-whisper` (CTranslate2 `int8` on CPU) to transcribe audio with language auto-detection and timestamps locally without sending audio to an external API.

6. **How does `src/ocr.py` handle multiple scripts like Hindi and English together?**  
   EasyOCR does not allow incompatible scripts in a single reader, so `_group_languages_by_script()` groups compatible languages (each paired with English) into `MultiScriptOCRReader` and merges deduplicated text hits.

7. **How does `src/translator.py` translate OCR and speech text?**  
   It translates extracted lines into the user's chosen target language and falls back cleanly to the original text if translation fails or the source already matches the target language.

8. **How does visual matching (`src/identify.py`) work?**  
   Each keyframe is converted from BGR to RGB, encoded into a normalized 512-d vector with OpenCLIP (`ViT-B-32`, `laion2b_s34b_b79k`), and queried against a local FAISS `IndexFlatIP` index built by `scripts/build_library.py`.

9. **How do you combine visual and text clues in `combine()`?**  
   We compute a weighted sum (`0.55 * visual_score + 0.45 * text_score`) plus a `+0.10` multimodal bonus when both visual and text signals agree on the same title, and map the score to `High / Medium / Low / Not sure`.

10. **What if the reel's title is not in the local FAISS library?**  
    `text_candidates()` extracts promising phrases (hashtags, quotes, capitalized sequences, OCR lines), filters generic noise words (`MANHWA`, `FOLLOW`), and queries cached external APIs (Wikipedia, TMDB, Jikan/AniList).

11. **What does `src/llm.py` do, and is `GEMINI_API_KEY` required?**  
    `src/llm.py` optionally uses `gemini-2.5-flash` via the official `google-genai` SDK to re-rank candidates and verify claims. If `GEMINI_API_KEY` is missing, the app still works offline using multimodal fusion and Local NLI.

12. **How do you separate factual claims from opinions in `src/claims.py`?**  
    When Gemini is unavailable, a heuristic extractor splits sentences, filters out greetings, questions, and subjective opinions (e.g., *"this movie is amazing"*), and builds concise keyword search queries (`build_search_query`).

13. **Why did you add sentence-level filtering in `src/evidence.py`?**  
    Whole-article summaries or irrelevant PubMed abstracts previously misled the NLI model. Now we split Wikipedia intros into sentences, rank them with `all-MiniLM-L6-v2` cosine similarity, keep only the top 3 above threshold, and restrict PubMed to health/medical claims.

14. **Why does `src/verify.py` require 2 agreeing sources for `supported` or `contradicted`?**  
    A single noisy snippet can produce a high NLI score (`0.99`) for the wrong reason. Requiring at least 2 independent agreeing snippets—and returning `not enough info` when snippets conflict—prevents overconfident wrong verdicts.

15. **Why do you call the number `NLI Score` instead of `Confidence`?**  
    An NLI model's softmax score only measures how strongly a premise entails a hypothesis, not the real-world probability that a claim is true. Calling it `NLI Score` with a disclaimer avoids misleading the user.

16. **Which deepfake model is used in `src/manipulation.py`, and why not show `FAKE`?**  
    We use `dima806/deepfake_vs_real_image_detection` (Apache-2.0, ViT trained on 140k Real & Fake Faces) on Haar-cascade face crops (or full frames). Because compression degrades detectors, we report `possible synthetic-media signal: 0.xx` instead of a bare `FAKE` stamp.

17. **Why does Part B of Tab 4 often say "No provenance data found"?**  
    Social-media platforms strip camera make/model, creation timestamps, and GPS tags when re-encoding uploads. Our UI explicitly states: *"No provenance data found. This does not mean the video is fake."*

18. **How do Photo (`analyze_image`) and Link (`analyze_link`) inputs reuse the pipeline?**  
    `analyze_image` treats the photo as a single frame (`(0.0, img)`) and runs OCR, OpenCLIP, claim check, and Pillow EXIF provenance. `analyze_link` fetches direct video/image URLs or public HTML OpenGraph metadata and routes them into the same `{"data", "frames"}` structure.

19. **How do you evaluate the pipeline in `scripts/run_eval.py`?**  
    It runs `analyze_video()` on labeled clips in `eval/videos/` against `eval/labels.csv`, computes Top-1/Top-3 identification accuracy, visual-vs-text-vs-combined ablation, claim confusion matrix, and runtime stats, and supports `--no-llm` comparison.

20. **Why don't you scrape Instagram or TikTok links directly?**  
    Automated scraping breaks easily on login walls, triggers IP rate-limits, and violates platform Terms of Service. Users upload their own local clips/photos or paste direct/public links instead.
