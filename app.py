"""
Reel Info Assistant – main Streamlit app.
Only talks to src/pipeline.py; never imports video_utils, asr, ocr, or models directly.
"""

import sys
from pathlib import Path

# Add project root directory to sys.path so 'src' can always be imported
ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# If user accidentally runs `python app.py` instead of `streamlit run app.py`,
# redirect immediately without running Streamlit code in bare Python mode:
if __name__ == "__main__":
    try:
        from streamlit.runtime import exists
        if not exists():
            import subprocess
            cmd = [
                sys.executable,
                "-m",
                "streamlit",
                "run",
                str(Path(__file__).resolve()),
            ]
            sys.exit(subprocess.call(cmd))
    except Exception:
        pass

import json
import cv2
import pandas as pd
import streamlit as st

from src.pipeline import (
    analyze_video,
    analyze_image,
    analyze_link,
    load_whisper_model,
    load_ocr_reader,
    load_identify_library,
    save_upload_to_temp,
    check_has_gemini_key,
    rerank_with_llm,
    get_title_info,
    ask_assistant,
    SPEECH_LANGUAGES,
    OCR_LANGUAGES,
    LANGUAGE_NAME_MAP,
    TRANSLATION_LANGUAGES,
    translate_ocr_lines,
    translate_text,
)

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Reel Info Assistant",
    page_icon="🎬",
    layout="wide",
)

st.title("🎬 Reel Info Assistant")
st.caption("Upload a short reel and find out what it's about, what's true, and what might be manipulated.")


# ── Lazy-load heavy models once with st.cache_resource ───────────────────────
@st.cache_resource(show_spinner=False)
def get_speech_model(model_size: str):
    """Cached loader for Whisper speech recognition model."""
    return load_whisper_model(model_size)


@st.cache_resource(show_spinner=False)
def get_ocr_reader(languages: tuple):
    """Cached loader for EasyOCR Reader."""
    return load_ocr_reader(languages)


@st.cache_resource(show_spinner=False)
def get_identify_library():
    """Cached loader for reference library and OpenCLIP model."""
    try:
        return load_identify_library()
    except Exception:
        return None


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

    # ── Task 2: Speech settings ──
    st.subheader("🗣️ Speech Recognition")
    speech_model_size = st.selectbox(
        "Speech model",
        options=["tiny", "base", "small"],
        index=1,
        help="Try small for Indian languages / Hinglish for better accuracy.",
    )

    speech_lang_label = st.selectbox(
        "Speech language (Whisper)",
        options=list(SPEECH_LANGUAGES.keys()),
        index=0,
        help="Auto-detect automatically identifies any of 99+ spoken languages (English, Hindi, Japanese, Spanish, Korean, Tamil, Telugu, Arabic, etc.). You can also select a specific language to force.",
    )
    speech_language_code = SPEECH_LANGUAGES[speech_lang_label]
    st.caption("ℹ️ First run downloads the speech model (~150 MB for base) and needs internet.")

    # ── Task 3: OCR settings ──
    st.subheader("📝 On-Screen Text (EasyOCR)")
    ocr_mode = st.radio(
        "OCR Language Mode",
        options=[
            "🌐 Universal Auto-Detect (All Languages & Scripts)",
            "🎯 Custom Language Selection",
        ],
        index=0,
        help="Universal Auto-Detect runs multi-script OCR to detect text across all Indian, Asian, and Global languages.",
    )

    if ocr_mode == "🌐 Universal Auto-Detect (All Languages & Scripts)":
        ocr_languages = ("all",)
        st.caption("Using Universal OCR: detects text across all Latin, Indian (Devanagari, Hindi, etc.), and multi-script languages.")
    else:
        select_all_ocr = st.checkbox("Select all available languages (All Indian & Foreign)", value=False)
        if select_all_ocr:
            selected_ocr_labels = list(OCR_LANGUAGES.keys())
        else:
            selected_ocr_labels = st.multiselect(
                "Select languages to read on screen",
                options=list(OCR_LANGUAGES.keys()),
                default=["🌍 English", "🇮🇳 Hindi"],
                help="Select any combination of Indian and Foreign languages. Multi-script combinations are supported seamlessly.",
            )
        if not selected_ocr_labels:
            selected_ocr_labels = ["🌍 English"]
        ocr_languages = tuple(sorted(set(OCR_LANGUAGES[lbl] for lbl in selected_ocr_labels)))

    st.caption("ℹ️ MultiScript OCR aggregates compatible models to recognize text in all selected languages without script conflict.")

    # ── Language Translation Settings ──
    st.subheader("🌐 Instant Translation")
    enable_translation = st.checkbox(
        "Translate scanned text to my language",
        value=True,
        help="Translates on-screen text and speech into the language you need to understand.",
    )
    if enable_translation:
        target_lang_label = st.selectbox(
            "Translate text into",
            options=list(TRANSLATION_LANGUAGES.keys()),
            index=0,
            help="Choose your preferred language (e.g. English, Hindi, Spanish, Tamil, Japanese, etc.).",
        )
        target_lang_code = TRANSLATION_LANGUAGES[target_lang_label]
    else:
        target_lang_code = None

    # ── Task 7: Gemini LLM Re-Ranking Settings ──
    st.subheader("🤖 AI Entity Re-Ranking (Gemini)")
    has_gemini_key = check_has_gemini_key()
    if has_gemini_key:
        enable_llm_rerank = st.checkbox(
            "Enable Gemini AI Re-Ranking",
            value=False,
            help="Uses Google's Gemini Flash model to evaluate transcript, OCR text, and candidate matches to pick the most accurate title.",
        )
    else:
        enable_llm_rerank = st.checkbox(
            "Enable Gemini AI Re-Ranking",
            value=False,
            disabled=True,
            help="Requires GEMINI_API_KEY in .env",
        )
        st.caption("ℹ️ To enable, get a free key at [aistudio.google.com](https://aistudio.google.com/) and add `GEMINI_API_KEY=...` to your `.env` file.")

    # ── Task C: Ask Grounding Setting ──
    st.subheader("💬 Ask Assistant (Tab 5)")
    enable_ask_grounding = st.checkbox(
        "Ground Ask with Google Search (Gemini)",
        value=False,
        disabled=not has_gemini_key,
        help="Optional: lets Gemini use Google Search grounding for general questions when GEMINI_API_KEY is set. Default OFF.",
    )

# ── Verifier selector (Gemini vs Local NLI) ──
st.subheader("🔍 Verifier Mode")
verifier_options = ["Gemini (online)", "Local NLI (offline)"]
default_index = 0 if has_gemini_key else 1
verifier_choice = st.radio("Select verifier", verifier_options, index=default_index)
verifier_mode = "gemini" if verifier_choice.startswith("Gemini") else "local"
st.session_state["verifier_mode"] = verifier_mode

# ── Input Mode Selector (Video / Photo / Link) ───────────────────────────────
st.subheader("📥 Choose Input")
input_mode = st.radio(
    "Input source",
    options=["🎬 Upload a Video", "🖼️ Upload a Photo", "🔗 Paste a Link"],
    horizontal=True,
    label_visibility="collapsed",
)

uploaded_video = None
uploaded_photo = None
link_url = ""

if input_mode == "🎬 Upload a Video":
    uploaded_video = st.file_uploader(
        "Upload a video (mp4 / mov / mkv / webm)",
        type=["mp4", "mov", "mkv", "webm"],
    )
    if uploaded_video:
        st.video(uploaded_video)

elif input_mode == "🖼️ Upload a Photo":
    uploaded_photo = st.file_uploader(
        "Upload a photo or screenshot (jpg / jpeg / png / webp / bmp)",
        type=["jpg", "jpeg", "png", "webp", "bmp"],
    )
    if uploaded_photo:
        st.image(uploaded_photo, caption="Uploaded Photo", width=360)

else:
    link_url = st.text_input(
        "Paste a video, photo, or article URL",
        placeholder="https://example.com/reel.mp4 or https://en.wikipedia.org/wiki/...",
    )
    st.caption(
        "ℹ️ Supports direct video/image links (`.mp4`, `.jpg`, `.png`, etc.) and public web pages. "
        "For sites behind a login wall (like Instagram or TikTok), download the clip or screenshot and upload it above."
    )

# ── Analyze button ────────────────────────────────────────────────────
ready_to_analyze = bool(uploaded_video or uploaded_photo or link_url.strip())
if ready_to_analyze and st.button("Analyze", type="primary"):
    with st.spinner("Loading OCR model (first run downloads models)..."):
        try:
            ocr_reader = get_ocr_reader(ocr_languages)
        except Exception:
            ocr_reader = None

    with st.spinner("Loading reference library & vision model..."):
        try:
            identify_lib = get_identify_library()
        except Exception:
            identify_lib = None

    if uploaded_video is not None:
        tmp_path = save_upload_to_temp(uploaded_video)
        try:
            with st.spinner(f"Loading '{speech_model_size}' speech model (first run downloads ~150 MB)..."):
                try:
                    whisper_model = get_speech_model(speech_model_size)
                except Exception:
                    whisper_model = None

            with st.spinner("Analysing video (frames + speech + OCR + multimodal identification)..."):
                result = analyze_video(
                    tmp_path,
                    max_frames=max_frames,
                    whisper_model=whisper_model,
                    speech_model_size=speech_model_size,
                    speech_language=speech_language_code,
                    ocr_reader=ocr_reader,
                    ocr_languages=ocr_languages,
                    identify_library=identify_lib,
                    translate_target_lang=target_lang_code,
                    enable_llm_rerank=enable_llm_rerank,
                    gemini_api_key=None,
                    verifier_mode=st.session_state.get("verifier_mode", "gemini"),
                )
        finally:
            try:
                Path(tmp_path).unlink(missing_ok=True)
            except Exception:
                pass
        st.session_state["result"] = result
        st.session_state["filename"] = uploaded_video.name

    elif uploaded_photo is not None:
        tmp_path = save_upload_to_temp(uploaded_photo)
        try:
            with st.spinner("Analysing photo (OCR + visual identification + claim & manipulation check)..."):
                result = analyze_image(
                    tmp_path,
                    ocr_reader=ocr_reader,
                    ocr_languages=ocr_languages,
                    identify_library=identify_lib,
                    translate_target_lang=target_lang_code,
                    enable_llm_rerank=enable_llm_rerank,
                    gemini_api_key=None,
                    verifier_mode=st.session_state.get("verifier_mode", "gemini"),
                )
        finally:
            try:
                Path(tmp_path).unlink(missing_ok=True)
            except Exception:
                pass
        st.session_state["result"] = result
        st.session_state["filename"] = uploaded_photo.name

    elif link_url.strip():
        with st.spinner(f"Loading '{speech_model_size}' speech model (if link is a video)..."):
            try:
                whisper_model = get_speech_model(speech_model_size)
            except Exception:
                whisper_model = None

        with st.spinner("Fetching link and running analysis..."):
            result = analyze_link(
                link_url.strip(),
                max_frames=max_frames,
                whisper_model=whisper_model,
                speech_model_size=speech_model_size,
                speech_language=speech_language_code,
                ocr_reader=ocr_reader,
                ocr_languages=ocr_languages,
                identify_library=identify_lib,
                translate_target_lang=target_lang_code,
                enable_llm_rerank=enable_llm_rerank,
                gemini_api_key=None,
                verifier_mode=st.session_state.get("verifier_mode", "gemini"),
            )
        st.session_state["result"] = result
        st.session_state["filename"] = link_url.strip()

# ── Display results ───────────────────────────────────────────────────────────
if "result" in st.session_state:
    result = st.session_state["result"]
    data = result["data"]
    frames = result["frames"]   # list of (time_seconds, bgr_image)

    # Show any pipeline errors as warnings (never crash the page)
    for step, msg in data.get("errors", {}).items():
        st.warning(f"⚠️ {step}: {msg}")

    # ── Quick Fact & Entertainment Context Summary (shown immediately) ────────
    _ident_top = data.get("identification", {})
    _ct_data = _ident_top.get("content_type") or {}
    _ct_type = _ct_data.get("type", "other_video")
    _ct_label = str(_ct_type).replace("_", " ").title()
    _claims_verif = data.get("claims_verification", [])
    _top_match = (_ident_top.get("combined_candidates") or [None])[0]

    with st.container(border=True):
        st.markdown("### 📋 Quick Context & Fact Check")
        is_entertainment_type = _ct_type in ("anime", "movie", "tv_show", "manhwa_manga_webtoon", "book")
        if is_entertainment_type and not _claims_verif:
            st.info(
                f"🎭 **Entertainment / Fiction Context (`{_ct_label}`):** "
                "This appears to be entertainment/storytelling content rather than a real-world factual claim."
            )
        elif is_entertainment_type:
            st.caption(f"🎭 Detected context: **{_ct_label}** (with checkable statements below)")

        if _claims_verif:
            for _idx, _entry in enumerate(_claims_verif, start=1):
                _c_text = _entry.get("claim", {}).get("claim", "")
                _ver = _entry.get("verification", {})
                _v = _ver.get("verdict", "not enough info").replace("_", " ").lower()
                _ev_list = _entry.get("evidence", [])
                _ev_lines = []
                for _ev in _ev_list[:2]:
                    _esrc = _ev.get("source", "Source")
                    _etit = _ev.get("title", "Link")
                    _eurl = _ev.get("url", "#")
                    _etxt = (_ev.get("text", "") or "").strip()
                    _ev_lines.append(f"- **{_esrc} ([{_etit}]({_eurl})):** {_etxt}")
                _ev_block = "\n".join(_ev_lines) if _ev_lines else "_No matching website passage passed the relevance filter._"

                if _v == "contradicted":
                    st.error(
                        f"**Claim {_idx} — Contradicted by trusted websites**\n\n"
                        f"- **What the reel said/showed:** \"{_c_text}\"\n"
                        f"- **What trusted websites state instead:**\n{_ev_block}"
                    )
                elif _v == "supported":
                    st.success(
                        f"**Claim {_idx} — Supported by trusted websites**\n\n"
                        f"- **What the reel said/showed:** \"{_c_text}\"\n"
                        f"- **Website evidence:**\n{_ev_block}"
                    )
                else:
                    st.warning(
                        f"**Claim {_idx} — Not enough info to confirm or deny**\n\n"
                        f"- **What the reel said/showed:** \"{_c_text}\"\n"
                        f"- **Websites discussing this topic:**\n{_ev_block}"
                    )
        else:
            if not is_entertainment_type:
                st.info("ℹ️ No checkable real-world factual claims were detected in this reel.")
            if _top_match:
                _t_links = []
                if _top_match.get("wikipedia_url"):
                    _t_links.append(f"[Wikipedia]({_top_match['wikipedia_url']})")
                if _top_match.get("tmdb_url"):
                    _t_links.append(f"[TMDB]({_top_match['tmdb_url']})")
                if _top_match.get("mal_url"):
                    _t_links.append(f"[MyAnimeList]({_top_match['mal_url']})")
                if _top_match.get("url") and not any(_top_match["url"] in x for x in _t_links):
                    _t_links.append(f"[Reference]({_top_match['url']})")
                if _t_links:
                    st.markdown(f"**Websites with info on `{_top_match.get('title', 'this topic')}`:** " + " • ".join(_t_links))

    # ── Tabs ──────────────────────────────────────────────────────────────────
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "1 – Signals",
        "2 – What is this?",
        "3 – Is it accurate?",
        "4 – Manipulation check",
        "5 – Ask",
    ])

    # ── Tab 1: Signals ────────────────────────────────────────────────────────
    with tab1:
        info = data.get("video_info", {})
        speech = data.get("speech", {})
        ocr_data = data.get("ocr", {})

        # Length and size metrics
        col_len, col_size, col_res, col_frames = st.columns(4)
        col_len.metric("⏱ Length", f"{info.get('duration_seconds', 0):.1f} s")
        size_kb = info.get("size_bytes", 0) / 1024
        size_str = f"{size_kb:.1f} KB" if size_kb < 1024 else f"{info.get('size_mb', 0):.2f} MB"
        col_size.metric("💾 Size", size_str)
        col_res.metric("📐 Resolution", f"{info.get('width', '?')} × {info.get('height', '?')}")
        col_frames.metric("🎞 Keyframes", len(frames))

        st.divider()

        # ── Keyframes grid ────────────────────────────────────────────────────
        st.subheader("🖼 Keyframes")
        if frames:
            cols = st.columns(4)
            for i, (t, bgr) in enumerate(frames):
                # OpenCV uses BGR; Streamlit needs RGB
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                with cols[i % 4]:
                    st.image(rgb, caption=f"{t:.1f}s", width="stretch")
        else:
            st.write("*(No keyframes extracted)*")

        st.divider()

        # ── Speech section ────────────────────────────────────────────────────
        st.subheader("🗣️ Spoken Words (Transcript)")
        speech_text = speech.get("text", "").strip()

        # Detected Language Badge
        detected_lang_code = speech.get("language", "unknown")
        detected_lang_prob = speech.get("language_probability", 0.0)
        readable_lang_name = LANGUAGE_NAME_MAP.get(detected_lang_code, detected_lang_code.upper())

        if speech_text:
            col_t1, col_t2 = st.columns([3, 1])
            with col_t1:
                st.markdown(f"**Detected Speech Language:** `{readable_lang_name}` ({detected_lang_prob * 100:.1f}% confidence)")
            with col_t2:
                st.caption(f"Language Code: `{detected_lang_code}`")

            st.write(speech_text)

            # Show translated transcript if available
            if "translated_text" in speech:
                target_code = speech.get("target_language", "en")
                target_readable = LANGUAGE_NAME_MAP.get(target_code, target_code.upper())
                st.markdown(f"**🌐 Translated Transcript ({target_readable}):**")
                st.info(speech["translated_text"])
        else:
            st.write("*(No speech detected in this video)*")

        # Segments expander (timestamped speech lines)
        with st.expander("⏱ View transcript with timestamps"):
            segments = speech.get("segments", [])
            if segments:
                for seg in segments:
                    st.markdown(
                        f"`{seg.get('start', 0.0):.1f}s - {seg.get('end', 0.0):.1f}s`: {seg.get('text', '')}"
                    )
            else:
                st.caption("No timestamped speech segments found.")

        st.divider()

        # ── OCR section: Text shown on screen ─────────────────────────────────
        st.subheader("📝 Text Shown on Screen")

        ocr_lines = ocr_data.get("lines", [])
        ocr_hits = ocr_data.get("hits", [])
        translated_lines = ocr_data.get("translated_lines", [])

        if ocr_lines:
            if translated_lines:
                trans_lang = ocr_data.get("target_language", "en")
                st.markdown(f"**Scanned Text & Translation (`{trans_lang}`):**")
                trans_rows = []
                for item in translated_lines:
                    orig = item.get("original", "")
                    trans = item.get("translated", "")
                    trans_rows.append({
                        "Original Text on Screen": orig,
                        f"Translation ({trans_lang})": trans,
                    })
                df_trans = pd.DataFrame(trans_rows)
                st.dataframe(df_trans, width="stretch", hide_index=True)
            else:
                for line in ocr_lines:
                    st.markdown(f"- **{line}**")

            # On-the-fly translation selector
            with st.expander("🌐 Translate to another language instantly"):
                new_lang_label = st.selectbox(
                    "Select language to translate scanned text into:",
                    options=list(TRANSLATION_LANGUAGES.keys()),
                    key="tab1_translate_select",
                )
                new_lang_code = TRANSLATION_LANGUAGES[new_lang_label]
                if st.button("Translate Text Now", key="tab1_translate_btn"):
                    with st.spinner(f"Translating to {new_lang_label}..."):
                        updated_ocr = translate_ocr_lines(ocr_data, target_lang=new_lang_code)
                        data["ocr"] = updated_ocr
                        st.session_state["result"]["data"]["ocr"] = updated_ocr
                        st.rerun()
        else:
            st.write("*(No text detected on screen)*")

        # Details table expander (time, text, confidence)
        with st.expander("🔍 OCR details table (time, text, confidence)"):
            if ocr_hits:
                df = pd.DataFrame(ocr_hits)
                df.rename(
                    columns={
                        "time": "Time (s)",
                        "text": "Detected Text",
                        "confidence": "Confidence",
                    },
                    inplace=True,
                )
                st.dataframe(df, width="stretch")
            else:
                st.caption("No text hits detected.")

        st.divider()

        # Timing info (useful for debugging / college report)
        with st.expander("⏱ Pipeline timings"):
            for step, secs in data.get("timings_seconds", {}).items():
                st.write(f"**{step}**: {secs} s")

        # JSON download button (frames are numpy arrays – stripped before saving)
        json_data = json.dumps(data, indent=2, default=str)
        st.download_button(
            label="⬇️ Download results (JSON)",
            data=json_data,
            file_name=f"{st.session_state.get('filename', 'result')}.json",
            mime="application/json",
        )

    # ── Tab 2: What is this? (Multimodal Identification) ─────────────────────
    with tab2:
        st.subheader("🎬 What is this?")
        st.caption("Multimodal identification combining OpenCLIP visual matching, on-screen OCR text clues, and speech transcript.")

        ident = data.get("identification", {})
        combined_candidates = data.get("combined_candidates", [])
        visual_status = data.get("visual_status", "ok")

        # Content-Type Chip (Task A)
        ct_info = ident.get("content_type") or {}
        if ct_info:
            ct_label = str(ct_info.get("type", "other_video")).replace("_", " ").title()
            ct_conf = float(ct_info.get("confidence", 0.0) or 0.0)
            ct_why = ct_info.get("why", "")
            st.info(f"🏷️ **Content Type:** `{ct_label}` (Confidence: `{ct_conf:.0%}`) — {ct_why}")

        if visual_status != "ok":
            if "build the library first" in visual_status.lower():
                st.warning("⚠️ Reference library not found. Build the library first with: `python scripts/build_library.py`")
            else:
                st.warning(f"⚠️ Visual matching status: {visual_status}")

        # Gemini LLM assessment if executed
        llm_rerank = ident.get("llm_rerank")
        if llm_rerank and isinstance(llm_rerank, dict):
            if "best_title" in llm_rerank:
                conf = llm_rerank.get("confidence", "Medium")
                badge_color = "🟢" if conf == "High" else "🟡" if conf == "Medium" else "🟠"
                st.success(
                    f"🤖 **Gemini AI Assessment: {llm_rerank.get('best_title')}** "
                    f"({badge_color} {conf} Confidence)\n\n"
                    f"_{llm_rerank.get('reason')}_"
                )
            elif llm_rerank.get("error"):
                st.caption(f"ℹ️ Gemini re-ranking notice: {llm_rerank.get('error')}")

        top_cand = combined_candidates[0] if combined_candidates else None

        # Check if confidence threshold is met
        is_uncertain = (
            not top_cand
            or top_cand.get("confidence") == "Not sure"
            or top_cand.get("final_score", 0.0) < 0.35
        )

        if is_uncertain:
            st.warning(
                "⚠️ **Not sure – closest guesses**\n\n"
                "None of the visual keyframes or text clues matched a known title with high confidence. "
                "This can happen if the video has heavy stylistic edits, no text or speech clues, or depicts a title outside our reference library. "
                "Never treat guesses as certainty. Below are the closest candidate matches:"
            )

        def _render_candidate_card(c: dict, rank: int, is_best: bool = False) -> None:
            with st.container(border=True):
                col_poster, col_info = st.columns([1, 4])
                with col_poster:
                    poster_path = c.get("poster", "")
                    has_image = False
                    if poster_path:
                        local_p = Path(poster_path)
                        if local_p.exists():
                            st.image(str(local_p), width="stretch")
                            has_image = True
                        elif str(poster_path).startswith("http"):
                            st.image(poster_path, width="stretch")
                            has_image = True
                    if not has_image:
                        st.markdown(
                            "<div style='text-align: center; font-size: 55px; padding: 25px 0;'>🎬</div>",
                            unsafe_allow_html=True,
                        )

                with col_info:
                    title_text = c.get("title", "Unknown Title")
                    year_text = f" ({c.get('year')})" if c.get("year") else ""
                    prefix = "Best Match: " if is_best else f"{rank}. "
                    st.markdown(f"### {prefix}{title_text}{year_text}")

                    # Confidence and Category badges
                    conf = c.get("confidence", "Not sure")
                    conf_badge = (
                        "🟢 **High Confidence**" if conf == "High"
                        else "🟡 **Medium Confidence**" if conf == "Medium"
                        else "🟠 **Low Confidence**" if conf == "Low"
                        else "⚪ **Not Sure**"
                    )
                    category = str(c.get("type", "Unknown")).replace("_", " ").capitalize()
                    st.markdown(
                        f"**Category:** `{category}` &nbsp;|&nbsp; "
                        f"**Confidence:** {conf_badge} &nbsp;|&nbsp; "
                        f"**Combined Score:** `{c.get('final_score', 0.0):.2f}`"
                    )

                    # Why explanation
                    st.markdown(f"**Why:** {c.get('why', 'Matched based on visual / text similarity.')}")

                    # External reference links
                    link_parts = []
                    if c.get("wikipedia_url"):
                        link_parts.append(f"[🌐 Wikipedia]({c['wikipedia_url']})")
                    if c.get("tmdb_url"):
                        link_parts.append(f"[🎬 TMDB]({c['tmdb_url']})")
                    elif c.get("url") and "themoviedb" in c.get("url"):
                        link_parts.append(f"[🎬 TMDB]({c['url']})")
                    if c.get("mal_url"):
                        link_parts.append(f"[🍙 MyAnimeList]({c['mal_url']})")
                    elif c.get("url") and "myanimelist" in c.get("url"):
                        link_parts.append(f"[🍙 MyAnimeList]({c['url']})")
                    elif c.get("url"):
                        link_parts.append(f"[🔗 Reference Link]({c['url']})")

                    if link_parts:
                        st.markdown(" • ".join(link_parts))

                    # Overview / synopsis
                    if c.get("overview"):
                        with st.expander("📖 Synopsis"):
                            st.write(c.get("overview"))

        if combined_candidates:
            # Show the single best match prominently at the top
            _render_candidate_card(combined_candidates[0], rank=1, is_best=True)

            # Keep runner-ups tucked neatly in a collapsed expander
            runners = combined_candidates[1:3]
            if runners:
                with st.expander("📋 Other possible matches (2–3)", expanded=False):
                    for rank, c in enumerate(runners, start=2):
                        _render_candidate_card(c, rank=rank, is_best=False)

            # Expander: How was this decided?
            with st.expander("🔍 How was this decided? (Detailed scores & signals)"):
                if ct_info and ct_info.get("scores"):
                    ct_scores_str = " | ".join(
                        f"`{k}`: {v:.2f}" for k, v in ct_info["scores"].items() if v > 0
                    )
                    if ct_scores_str:
                        st.markdown(f"**Content-Type Scores:** {ct_scores_str}")
                st.markdown(
                    "**Scoring Weights:** Visual Similarity: `55%`, Text Clue Match: `45%`, Multimodal Agreement Bonus: `+0.10`.\n\n"
                    "Scores are combined and mapped to confidence tiers: "
                    "`High (≥ 0.70)`, `Medium (≥ 0.50)`, `Low (≥ 0.35)`, and `Not sure (< 0.35)`."
                )
                score_rows = []
                for rank, c in enumerate(combined_candidates[:5], start=1):
                    score_rows.append({
                        "Rank": rank,
                        "Title": c.get("title", ""),
                        "Type": str(c.get("type", "")).capitalize(),
                        "Year": c.get("year", ""),
                        "Final Score": f"{c.get('final_score', 0.0):.4f}",
                        "Visual Score": f"{c.get('visual_score', 0.0):.4f}",
                        "Text Score": f"{c.get('text_score', 0.0):.4f}",
                        "Confidence": c.get("confidence", "Not sure"),
                        "Evidence": c.get("why", ""),
                    })
                df_scores = pd.DataFrame(score_rows)
                st.dataframe(df_scores, width="stretch", hide_index=True)

            # ── Task B: Multi-Source Information Panel ─────────────────────────
            st.divider()
            st.subheader("📚 Full Title Information")
            cand_options = []
            for rank, c in enumerate(combined_candidates[:5], start=1):
                c_title = c.get("title", "Unknown")
                c_type = str(c.get("type", "unknown"))
                c_year = f" ({c['year']})" if c.get("year") else ""
                cand_options.append((f"{rank}. {c_title}{c_year} [{c_type}]", c))

            is_high_top = bool(top_cand and top_cand.get("confidence") == "High")
            if is_high_top:
                labels = [lbl for lbl, _ in cand_options]
                selected_label = st.selectbox(
                    "Showing full info for top High-Confidence match (or pick another candidate):",
                    options=labels,
                    index=0,
                    key="tab2_info_cand_select",
                )
                selected_cand = dict(cand_options)[selected_label]
            else:
                labels = ["(Pick a candidate to load full info...)"] + [lbl for lbl, _ in cand_options]
                selected_label = st.selectbox(
                    "Pick a candidate to load full info from official sources:",
                    options=labels,
                    index=0,
                    key="tab2_info_cand_select",
                )
                selected_cand = dict(cand_options).get(selected_label)

            if selected_cand:
                sel_title = selected_cand.get("title", "")
                sel_type = str(selected_cand.get("type", ""))
                info_cache = st.session_state.setdefault("info_panel_cache", {})
                cache_k = f"{sel_type.lower()}:{sel_title.lower()}"

                col_ref1, col_ref2 = st.columns([4, 1])
                with col_ref2:
                    refresh_clicked = st.button("🔄 Refresh Info", key="tab2_refresh_info")

                if refresh_clicked or cache_k not in info_cache:
                    with st.spinner(f"Fetching details for '{sel_title}' from official sources..."):
                        try:
                            info_cache[cache_k] = get_title_info(
                                title=sel_title,
                                media_type=sel_type,
                                force_refresh=refresh_clicked,
                            )
                        except Exception as e:
                            info_cache[cache_k] = {
                                "title": sel_title,
                                "type": sel_type or "not found",
                                "year": "not found",
                                "synopsis": "not found",
                                "genres": [],
                                "creators_or_cast": [],
                                "ratings": [],
                                "status": "not found",
                                "details": {},
                                "where_to_watch_or_read": [],
                                "search_links": [],
                                "images": [],
                                "sources": [{"name": "Pipeline", "url": "", "status": "error", "note": str(e)}],
                                "disagreements": [],
                                "tmdb_attribution": "",
                                "ai_summary": {"text": "not found", "mode": "fallback", "sources_used": []},
                            }

                info_data = info_cache.get(cache_k) or {}
                with st.container(border=True):
                    # 1. Overview
                    st.markdown("#### 📖 Overview")
                    ov_col1, ov_col2 = st.columns([1, 4])
                    with ov_col1:
                        imgs = info_data.get("images") or []
                        if imgs and imgs[0].get("url"):
                            st.image(imgs[0]["url"], width="stretch")
                        else:
                            st.markdown(
                                "<div style='text-align:center; font-size:48px; padding:18px 0;'>📚</div>",
                                unsafe_allow_html=True,
                            )
                    with ov_col2:
                        st.markdown(
                            f"**{info_data.get('title', 'not found')}** &nbsp;|&nbsp; "
                            f"**Type:** `{info_data.get('type', 'not found')}` &nbsp;|&nbsp; "
                            f"**Year:** `{info_data.get('year', 'not found')}` &nbsp;|&nbsp; "
                            f"**Status:** `{info_data.get('status', 'not found')}`"
                        )
                        ai_sum = info_data.get("ai_summary") or {}
                        sum_text = ai_sum.get("text") or info_data.get("synopsis") or "not found"
                        mode_tag = "🤖 AI Summary (from collected sources)" if ai_sum.get("mode") == "gemini" else "📝 Synopsis"
                        st.markdown(f"**{mode_tag}:** {sum_text}")

                        ratings = info_data.get("ratings") or []
                        if ratings:
                            r_str = " • ".join(
                                f"[{r['source']}]({r['url']}): `{r['score']}`" if r.get("url") else f"{r['source']}: `{r['score']}`"
                                for r in ratings
                            )
                            st.markdown(f"**Ratings:** {r_str}")
                        else:
                            st.markdown("**Ratings:** `not found`")

                        for dis in info_data.get("disagreements") or []:
                            st.caption(f"⚖️ Note: {dis}")

                    # 2. Details
                    st.markdown("#### 🧩 Details")
                    genres_list = info_data.get("genres") or []
                    if genres_list:
                        g_str = ", ".join(f"{g['name']} ({g['source']})" for g in genres_list[:10])
                        st.markdown(f"**Genres / Subjects:** {g_str}")
                    else:
                        st.markdown("**Genres / Subjects:** `not found`")

                    people_list = info_data.get("creators_or_cast") or []
                    if people_list:
                        p_str = ", ".join(f"{p['name']} ({p['role']}, {p['source']})" for p in people_list[:10])
                        st.markdown(f"**Creators / Cast:** {p_str}")
                    else:
                        st.markdown("**Creators / Cast:** `not found`")

                    det = info_data.get("details") or {}
                    ep_val = det.get("episodes", "not found")
                    ch_val = det.get("chapters", "not found")
                    rt_val = det.get("runtime", "not found")
                    site_val = det.get("official_website", "not found")
                    ext_val = det.get("external_ids", "not found")
                    st.markdown(
                        f"**Episodes:** `{ep_val}` &nbsp;|&nbsp; "
                        f"**Chapters:** `{ch_val}` &nbsp;|&nbsp; "
                        f"**Runtime:** `{rt_val}`"
                    )
                    if site_val and site_val != "not found":
                        st.markdown(f"**Official Website:** [{site_val}]({site_val})")
                    else:
                        st.markdown("**Official Website:** `not found`")
                    if isinstance(ext_val, dict) and ext_val:
                        ext_str = " • ".join(f"{k}: `{v}`" for k, v in ext_val.items())
                        st.markdown(f"**External IDs:** {ext_str}")

                    # 3. Where to watch or read
                    st.markdown("#### 📺 Where to Watch or Read")
                    providers = info_data.get("where_to_watch_or_read") or []
                    if providers:
                        prov_str = " • ".join(
                            f"[{p['name']} ({p['kind']})]({p['url']}) _via {p['source']}_"
                            for p in providers[:10]
                        )
                        st.markdown(prov_str)
                    else:
                        st.caption("No direct streaming or reading links returned by official APIs.")

                    search_links = info_data.get("search_links") or []
                    if search_links:
                        sl_str = " • ".join(f"[{sl['label']}]({sl['url']})" for sl in search_links)
                        st.markdown(f"**Search links:** {sl_str}")

                    if info_data.get("tmdb_attribution"):
                        st.caption(f"ℹ️ {info_data['tmdb_attribution']}")

                    # 4. Sources
                    st.markdown("#### 🔗 Sources")
                    sources_list = info_data.get("sources") or []
                    if sources_list:
                        ok_parts = []
                        err_parts = []
                        for s in sources_list:
                            if s.get("status") == "ok":
                                link_md = f"[{s['name']}]({s['url']})" if s.get("url") else s["name"]
                                ok_parts.append(f"✅ {link_md}")
                            else:
                                err_parts.append(f"⚠️ {s['name']}: {s.get('note', 'unavailable')}")
                        if ok_parts:
                            st.markdown(" • ".join(ok_parts))
                        for enote in err_parts:
                            st.caption(enote)
                    else:
                        st.caption("No sources queried.")

        elif visual_status == "ok":
            st.info("No matching visual or text clues detected for this video.")

    with tab3:
        # Evidence assistant UI
        st.warning(
            "**This is an evidence assistant.** It can be wrong. Read the sources yourself. "
            "Health claims are not medical advice."
        )
        claims_data = data.get("claims_verification", [])
        if not claims_data:
            ct_kind = str((data.get("identification", {}).get("content_type") or {}).get("type", "other_video")).replace("_", " ").title()
            st.info(
                f"No factual claims were detected in this reel. "
                f"(Detected content type: **{ct_kind}** — likely entertainment or opinion rather than a verifiable factual claim.)"
            )
        else:
            for idx, entry in enumerate(claims_data, start=1):
                claim_obj = entry.get("claim", {})
                claim_text = claim_obj.get("claim", "(missing claim)")
                claim_type = claim_obj.get("type", "other").capitalize()
                verification = entry.get("verification", {})
                verdict = verification.get("verdict", "not enough info").replace("_", " ")
                nli_score = verification.get("nli_score", verification.get("confidence", 0.0))
                rationale = verification.get("rationale", "")

                st.subheader(f"Claim {idx}: {claim_text}")
                st.caption(f"Type: {claim_type} | Stated in reel: \"{claim_text}\"")

                # Two-column layout: claim side vs evidence side
                col_left, col_right = st.columns([1, 2])
                with col_left:
                    if verdict.lower() == "contradicted":
                        st.error(f"**Verdict:** {verdict.title()} (disagrees with trusted websites)")
                    elif verdict.lower() == "supported":
                        st.success(f"**Verdict:** {verdict.title()} (matches trusted websites)")
                    else:
                        st.warning(f"**Verdict:** {verdict.title()}")
                    st.metric("NLI Score", f"{nli_score:.2f}")
                    st.caption(
                        "NLI score = how strongly the evidence text matches the verdict, "
                        "not the probability the claim is true."
                    )
                    if rationale:
                        st.markdown(f"**Rationale:** {rationale}")
                with col_right:
                    evidence_list = entry.get("evidence", [])
                    if verdict.lower() == "contradicted":
                        st.markdown("**What trusted websites state instead (correct information):**")
                    elif verdict.lower() == "supported":
                        st.markdown("**Trusted website passages supporting this:**")
                    else:
                        st.markdown("**Websites discussing this topic:**")

                    if not evidence_list:
                        st.caption("No evidence snippets passed the relevance filter.")
                    else:
                        for ev in evidence_list:
                            src = ev.get("source", "")
                            title = ev.get("title", "")
                            url = ev.get("url", "#")
                            snippet = ev.get("text", "")
                            st.markdown(
                                f"- **{src}**: [{title}]({url})\n  {snippet}"
                            )
                st.divider()
        # End of claims loop
        st.caption("*All evidence is cached under `data/cache/`. Refresh for new results.*")

    with tab4:
        # ── Banner at the top (Task 9 constraint) ────────────────────────────
        st.warning(
            "⚠️ **Notice**: Detectors are unreliable on compressed social-media videos. "
            "Treat these as weak signals, not proof."
        )

        manip_data = data.get("manipulation", {})
        synthetic_info = manip_data.get("synthetic", {})
        provenance = manip_data.get("provenance", {})

        # ── Part A: Synthetic-Media Signal ───────────────────────────────────
        st.subheader("A) Synthetic-Media Signal")
        avg_score = synthetic_info.get("average_score", 0.0)
        summary_label = synthetic_info.get("summary_label", f"possible synthetic-media signal: {avg_score:.2f}")

        col_m1, col_m2 = st.columns([1, 2])
        with col_m1:
            st.metric("Synthetic Media Signal", f"{avg_score:.2f}")
            st.caption(f"**{summary_label}**")
        with col_m2:
            st.info(
                "Detects faces via OpenCV Haar cascade and evaluates face crops (or full frames) "
                "with an open-weights Vision Transformer image classifier (`dima806/deepfake_vs_real_image_detection`). "
                "Output is worded strictly as an uncertainty signal, never as a definitive 'FAKE' label."
            )

        frame_results = synthetic_info.get("frame_results", [])
        if frame_results:
            with st.expander("🔍 Per-Keyframe Analysis & Scores", expanded=True):
                n_cols = min(len(frame_results), 4) if frame_results else 1
                cols = st.columns(n_cols)
                for idx, fr in enumerate(frame_results):
                    col = cols[idx % n_cols]
                    with col:
                        if idx < len(frames):
                            t, img_bgr = frames[idx]
                            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                            st.image(img_rgb, caption=f"Frame {idx+1} ({fr.get('timestamp', 0):.1f}s)", use_container_width=True)
                        face_str = f"👤 {fr.get('face_count', 0)} face(s) cropped" if fr.get("face_detected") else "🖼️ Full frame analysed"
                        st.markdown(f"**{face_str}**")
                        st.markdown(f"`{fr.get('label', 'signal: 0.00')}`")

        st.divider()

        # ── Part B: Provenance and Metadata ──────────────────────────────────
        st.subheader("B) Provenance & Metadata")
        note = provenance.get("note", "No provenance data found. This does not mean the video is fake.")
        has_prov = provenance.get("has_provenance", False)

        if has_prov:
            st.success(f"✓ {note}")
        else:
            st.warning(f"ℹ️ **{note}**")

        col_p1, col_p2 = st.columns(2)
        with col_p1:
            st.markdown("**Container & Stream Properties:**")
            v_stream = provenance.get("video_stream", {})
            st.markdown(f"- **Resolution**: `{v_stream.get('resolution', 'Unknown')}`")
            st.markdown(f"- **Frame Rate**: `{v_stream.get('frame_rate', 'Unknown')} fps`")
            st.markdown(f"- **Codec**: `{v_stream.get('codec', 'Unknown')}`")
            c_meta = provenance.get("container_metadata", {})
            encoder = c_meta.get("encoder", "Unknown")
            st.markdown(f"- **Encoder**: `{encoder}`")
        with col_p2:
            st.markdown("**Missing Provenance Fields:**")
            missing = provenance.get("missing_fields", [])
            if missing:
                for m in missing:
                    st.markdown(f"- ❓ {m}")
            else:
                st.markdown("All standard provenance fields are present.")
        st.caption("Re-uploaded or edited social media reels typically have stripped camera and GPS metadata.")

        st.divider()

        # ── Part C: Context Helper & Reverse Image Search ────────────────────
        st.subheader("C) Context Helper & Reverse Search")
        st.markdown(
            "Automated reverse search APIs are not free. Use this manual verification workflow:"
        )
        st.markdown(
            """
            1. **Download a keyframe** below.
            2. Upload it to **Google Lens**, **TinEye**, or **Yandex Images**, or paste it into the **InVID-WeVerify** browser extension.
            3. **Compare**: Check the earliest date of publication, original event location, and what context was cropped or cut.
            """
        )

        if frames:
            st.markdown("**Keyframe Downloads for Reverse Search:**")
            n_cols = min(len(frames), 4)
            kf_cols = st.columns(n_cols)
            for idx, (t, img_bgr) in enumerate(frames):
                col = kf_cols[idx % n_cols]
                with col:
                    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                    st.image(img_rgb, caption=f"Keyframe {idx+1} ({t:.1f}s)", use_container_width=True)
                    is_success, buffer = cv2.imencode(".jpg", img_bgr)
                    if is_success:
                        st.download_button(
                            label=f"⬇️ Download #{idx+1}",
                            data=buffer.tobytes(),
                            file_name=f"keyframe_{idx+1}_{t:.1f}s.jpg",
                            mime="image/jpeg",
                            key=f"dl_kf_{idx}",
                        )

        st.markdown("---")
        st.markdown("### What Reliable Sources Say")
        claims_verification = data.get("claims_verification", [])
        if claims_verification:
            st.markdown("Fact-checked claims and evidence retrieved from Tab 3:")
            for c_idx, cv in enumerate(claims_verification, 1):
                c_text = cv.get("claim", {}).get("claim", "")
                v_verdict = cv.get("verification", {}).get("verdict", "not enough info")
                v_score = cv.get("verification", {}).get("nli_score", cv.get("verification", {}).get("confidence", 0.0))
                v_rat = cv.get("verification", {}).get("rationale", "")
                badge = "🟢 Supported" if v_verdict == "supported" else "🔴 Contradicted" if v_verdict == "contradicted" else "🟡 Not Enough Info"
                st.markdown(f"- **Claim {c_idx}**: *\"{c_text}\"* — **{badge}** (NLI Score: `{v_score:.2f}`)\n  _{v_rat}_")
        else:
            st.info("No factual claims were identified or checked for this clip in Tab 3.")


def _render_ask_tab(result_data: dict | None, enable_grounding: bool) -> None:
    """Render the '5 – Ask' chat interface (works both with and without an uploaded video)."""
    st.subheader("💬 Ask")
    st.caption(
        "Ask questions about the current video, its identified title, or general topics. "
        "Answers use only the analyzed video signals and official public sources."
    )

    history = st.session_state.setdefault("ask_history", [])
    col_q, col_clr = st.columns([5, 1])
    with col_clr:
        if st.button("🗑️ Clear chat", key="ask_clear_btn"):
            st.session_state["ask_history"] = []
            st.rerun()

    suggested = [
        "What is this video about?",
        "Who made it?",
        "Where can I watch or read it?",
        "Is the claim in the video true?",
    ]
    s_cols = st.columns(len(suggested))
    clicked_suggestion = None
    for idx, q_text in enumerate(suggested):
        with s_cols[idx]:
            if st.button(q_text, key=f"ask_sug_{idx}", use_container_width=True):
                clicked_suggestion = q_text

    # Display chat history
    for msg in history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("sources"):
                src_md = " • ".join(
                    f"[{s['name']}]({s['url']})" if s.get("url") else s["name"]
                    for s in msg["sources"]
                )
                st.caption(f"**Sources used:** {src_md}")

    prompt_text = st.chat_input("Ask a question about this video or any title...", key="ask_chat_input")
    user_question = clicked_suggestion or prompt_text

    if user_question:
        history.append({"role": "user", "content": user_question})
        with st.chat_message("user"):
            st.markdown(user_question)

        # Pull active info panel data if a candidate was loaded in Tab 2
        info_cache = st.session_state.get("info_panel_cache", {})
        selected_title = ""
        info_panel_data = None
        if result_data:
            top_c = (result_data.get("identification") or {}).get("top_candidate") or {}
            selected_title = top_c.get("title", "")
            c_key = f"{str(top_c.get('type', '')).lower()}:{selected_title.lower()}"
            info_panel_data = info_cache.get(c_key) or (next(iter(info_cache.values()), None) if info_cache else None)

        with st.chat_message("assistant"):
            with st.spinner("Searching available context & sources..."):
                reply = ask_assistant(
                    question=user_question,
                    result_data=result_data,
                    info_panel_data=info_panel_data,
                    selected_title=selected_title,
                    chat_history=history[:-1],
                    enable_google_search_grounding=enable_grounding,
                )
            st.markdown(reply["answer"])
            if reply.get("sources_used"):
                src_md = " • ".join(
                    f"[{s['name']}]({s['url']})" if s.get("url") else s["name"]
                    for s in reply["sources_used"]
                )
                st.caption(f"**Sources used:** {src_md}")

        history.append({
            "role": "assistant",
            "content": reply["answer"],
            "sources": reply.get("sources_used", []),
        })


if "result" in st.session_state:
    with tab5:
        _render_ask_tab(st.session_state["result"]["data"], enable_ask_grounding)
else:
    (tab5_standalone,) = st.tabs(["5 – Ask"])
    with tab5_standalone:
        _render_ask_tab(None, enable_ask_grounding)
