"""
Reel Info Assistant – main Streamlit app.
Only talks to src/pipeline.py; never imports video_utils or models directly.
"""

import json
from pathlib import Path

import cv2
import streamlit as st

from src.pipeline import analyze_video, save_upload_to_temp

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Reel Info Assistant",
    page_icon="🎬",
    layout="wide",
)

st.title("🎬 Reel Info Assistant")
st.caption("Upload a short reel and find out what it's about, what's true, and what might be manipulated.")

# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Settings")
    max_frames = st.slider(
        "Keyframes to analyse",
        min_value=4,
        max_value=16,
        value=8,
        help="How many representative frames to extract from the video.",
    )

# ── File uploader ─────────────────────────────────────────────────────────────
uploaded = st.file_uploader(
    "Upload a video (mp4 / mov / mkv / webm)",
    type=["mp4", "mov", "mkv", "webm"],
)

# Show the video preview as soon as a file is chosen
if uploaded:
    st.video(uploaded)

# ── Analyze button ────────────────────────────────────────────────────────────
if uploaded and st.button("Analyze", type="primary"):
    # Save the upload to a temp file (deleted when we're done)
    tmp_path = save_upload_to_temp(uploaded)
    try:
        with st.spinner("Analysing video…"):
            result = analyze_video(tmp_path, max_frames=max_frames)
    finally:
        # Never keep uploaded files permanently
        try:
            Path(tmp_path).unlink(missing_ok=True)
        except Exception:
            pass

    # Persist results so the page doesn't reset on widget interaction
    st.session_state["result"] = result
    st.session_state["filename"] = uploaded.name

# ── Display results ───────────────────────────────────────────────────────────
if "result" in st.session_state:
    result = st.session_state["result"]
    data = result["data"]
    frames = result["frames"]   # list of (time_seconds, bgr_image)

    # Show any pipeline errors as warnings (don't crash the page)
    for step, msg in data.get("errors", {}).items():
        st.warning(f"⚠️ {step}: {msg}")

    # ── Tabs ──────────────────────────────────────────────────────────────────
    tab1, tab2, tab3, tab4 = st.tabs([
        "1 – Signals",
        "2 – What is this?",
        "3 – Is it accurate?",
        "4 – Manipulation check",
    ])

    # ── Tab 1: Signals ────────────────────────────────────────────────────────
    with tab1:
        info = data.get("video_info", {})

        # Length and size metrics
        col_len, col_size, col_res, col_frames = st.columns(4)
        col_len.metric("⏱ Length", f"{info.get('duration_seconds', 0):.1f} s")
        size_kb = info.get("size_bytes", 0) / 1024
        size_str = f"{size_kb:.1f} KB" if size_kb < 1024 else f"{info.get('size_mb', 0):.2f} MB"
        col_size.metric("💾 Size", size_str)
        col_res.metric("📐 Resolution", f"{info.get('width', '?')} × {info.get('height', '?')}")
        col_frames.metric("🎞 Keyframes", len(frames))

        st.divider()
        st.subheader("🖼 Keyframes")

        if frames:
            # Show frames in a 4-column grid
            cols = st.columns(4)
            for i, (t, bgr) in enumerate(frames):
                # OpenCV uses BGR; Streamlit needs RGB
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                cols[i % 4].image(
                    rgb,
                    caption=f"t = {t:.1f} s",
                    use_container_width=True,
                )
        else:
            st.info("No keyframes extracted.")

        st.divider()

        # Timing info (useful for debugging / college report)
        with st.expander("⏱ Pipeline timings"):
            for step, secs in data.get("timings_seconds", {}).items():
                st.write(f"**{step}**: {secs} s")

        # JSON download button (frames are numpy arrays – omitted from json data)
        json_data = json.dumps(data, indent=2, default=str)
        st.download_button(
            label="⬇️ Download results (JSON)",
            data=json_data,
            file_name=f"{st.session_state.get('filename', 'result')}.json",
            mime="application/json",
        )

    # ── Tabs 2-4: Coming soon ─────────────────────────────────────────────────
    with tab2:
        st.info("🚧 Coming soon – we'll identify the movie / show / anime the reel is about.")

    with tab3:
        st.info("🚧 Coming soon – we'll check factual claims against trusted sources.")

    with tab4:
        st.info("🚧 Coming soon – we'll flag signs of deepfakes or out-of-context video.")
