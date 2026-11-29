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
    load_whisper_model,
    load_ocr_reader,
    load_identify_library,
    save_upload_to_temp,
    check_has_gemini_key,
    rerank_with_llm,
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

# ── Verifier selector (Gemini vs Local NLI) ──
st.subheader("🔍 Verifier Mode")
verifier_options = ["Gemini (online)", "Local NLI (offline)"]
default_index = 0 if has_gemini_key else 1
verifier_choice = st.radio("Select verifier", verifier_options, index=default_index)
verifier_mode = "gemini" if verifier_choice.startswith("Gemini") else "local"
st.session_state["verifier_mode"] = verifier_mode

# ── File uploader ─────────────────────────────────────────────────────────────
uploaded = st.file_uploader(
    "Upload a video (mp4 / mov / mkv / webm)",
    type=["mp4", "mov", "mkv", "webm"],
)

# Show the video preview as soon as a file is chosen
if uploaded:
    st.video(uploaded)

# ── Analyze button ────────────────────────────────────────────────────
if uploaded and st.button("Analyze", type="primary"):
    # Save the upload to a temp file (deleted when analysis finishes)
    tmp_path = save_upload_to_temp(uploaded)
    try:
        # Load models (cached with st.cache_resource)
        with st.spinner(f"Loading '{speech_model_size}' speech model (first run downloads ~150 MB)..."):
            try:
                whisper_model = get_speech_model(speech_model_size)
            except Exception as e:
                whisper_model = None

        with st.spinner("Loading OCR model (first run downloads models)..."):
            try:
                ocr_reader = get_ocr_reader(ocr_languages)
            except Exception as e:
                ocr_reader = None

        with st.spinner("Loading reference library & vision model..."):
            try:
                identify_lib = get_identify_library()
            except Exception:
                identify_lib = None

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

    # Show any pipeline errors as warnings (never crash the page)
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

        if combined_candidates:
            # Display up to 3 result cards
            top3 = combined_candidates[:3]
            for rank, c in enumerate(top3, start=1):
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
                        st.markdown(f"### {rank}. {title_text}{year_text}")

                        # Confidence and Category badges
                        conf = c.get("confidence", "Not sure")
                        conf_badge = (
                            "🟢 **High Confidence**" if conf == "High"
                            else "🟡 **Medium Confidence**" if conf == "Medium"
                            else "🟠 **Low Confidence**" if conf == "Low"
                            else "⚪ **Not Sure**"
                        )
                        category = str(c.get("type", "Unknown")).capitalize()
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

            # Expander: How was this decided?
            with st.expander("🔍 How was this decided? (Detailed scores & signals)"):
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
            st.info("No factual claims were detected in the reel.")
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
                st.caption(f"Type: {claim_type}")

                # Two-column layout: claim side vs evidence side
                col_left, col_right = st.columns([1, 2])
                with col_left:
                    st.markdown(f"**Verdict:** {verdict.title()}")
                    st.metric("NLI Score", f"{nli_score:.2f}")
                    st.caption(
                        "NLI score = how strongly the evidence text matches the verdict, "
                        "not the probability the claim is true."
                    )
                    if rationale:
                        st.markdown(f"**Rationale:** {rationale}")
                with col_right:
                    evidence_list = entry.get("evidence", [])
                    if not evidence_list:
                        st.caption("No evidence snippets collected.")
                    else:
                        for ev in evidence_list:
                            src = ev.get("source", "")
                            title = ev.get("title", "")
                            url = ev.get("url", "#")
                            snippet = ev.get("text", "")
                            st.markdown(
                                f"- **{src}**: [{title}]({url})\\n  {snippet}"
                            )
                st.divider()
        # End of claims loop
        st.caption("*All evidence is cached under `data/cache/`. Refresh for new results.*")

    with tab4:
        st.info("🚧 Coming soon – we'll flag signs of deepfakes or out-of-context video.")
