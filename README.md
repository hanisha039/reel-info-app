# Reel Info Assistant

A Streamlit web app that analyses short reels/videos and tells you:
1. **Signals** – keyframes, speech transcript, on-screen text
2. **What is this?** – the movie / show / anime the reel is about
3. **Is it accurate?** – factual claims checked against trusted sources
4. **Manipulation check** – signs of deepfake or out-of-context video

## Setup
```bash
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
copy .env.example .env   # then fill in your API keys
.venv\Scripts\python -m streamlit run app.py
```

