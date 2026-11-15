REEL INFO ASSISTANT - PROJECT CONTEXT (read this before every task)

WHAT WE ARE BUILDING
A Streamlit web app. The user uploads a short reel/video and gets:
1. SIGNALS: keyframes, speech transcript, text shown on screen.
2. WHAT IS THIS?: the movie / TV show / anime / manhwa / book the reel is about (even if it is never named), with info links (Wikipedia, TMDB, MyAnimeList).
3. IS IT ACCURATE?: the factual claims made in the reel, checked against trusted sources and marked supported / contradicted / not enough info, with links.
4. MANIPULATION CHECK: warning signs of deepfake / edited / out-of-context video, plus what reliable sources say.
It is a college ML project: the ML pipeline must run in our own code (not only external APIs) and be evaluated on a small test set.

ABOUT THE USER
Complete beginner. Explain in simple words. Add short comments in code. Keep files small.

RULES FOR THE AI AGENT
- Work in small steps. After every task: run it, test it, and tell me what I should see on screen.
- Allowed stack: Python 3.12, Streamlit, opencv-python-headless, numpy, pandas, faster-whisper, easyocr, open_clip_torch, faiss-cpu, requests, python-dotenv, rapidfuzz, transformers, pytest, and Google's official Gemini Python SDK. Do not add FastAPI, Flask, React or other frameworks unless I ask.
- Pin av<19 in requirements.txt (the newest PyAV breaks faster-whisper). Use opencv-python-headless only, never also opencv-python.
- Never put API keys in code or commit them. Keys live in .env (loaded with python-dotenv); .env.example lists the names. Tell me which key I need and where to get it.
- Load heavy models lazily, once, with st.cache_resource. If one step fails, show a warning and let the other steps continue. Never crash the whole page.
- Fix any deprecation warning you see in the terminal.
- No fake or hard-coded results in final code. If something needs my action (a key, a download, a file), stop and tell me exactly what to do.
- Every module returns plain dicts and lists (JSON-friendly). app.py only calls src/pipeline.py; pipeline.py calls the modules.
- Add one line per finished task to CHANGELOG.md.

HONESTY RULES (fact-checking and manipulation)
- Never show a bare TRUE / FALSE / FAKE stamp.
- Show the claim, a verdict (supported / contradicted / not enough info), a confidence, short evidence snippets and links.
- Say clearly when something could not be verified. Checkers and detectors can be wrong; show that uncertainty in the UI.

