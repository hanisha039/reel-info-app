"""
src/config.py
Project-wide configuration: supported languages, model defaults, constants.
Includes comprehensive Indian and Foreign languages for Speech (ASR) and OCR.
"""

# ── Speech Recognition Languages (faster-whisper) ───────────────────────────
# None indicates automatic language detection
SPEECH_LANGUAGES_INDIAN = {
    "🇮🇳 Hindi": "hi",
    "🇮🇳 Bengali": "bn",
    "🇮🇳 Tamil": "ta",
    "🇮🇳 Telugu": "te",
    "🇮🇳 Marathi": "mr",
    "🇮🇳 Urdu": "ur",
    "🇮🇳 Gujarati": "gu",
    "🇮🇳 Kannada": "kn",
    "🇮🇳 Malayalam": "ml",
    "🇮🇳 Punjabi": "pa",
    "🇮🇳 Nepali": "ne",
    "🇮🇳 Sanskrit": "sa",
    "🇮🇳 Assamese": "as",
}

SPEECH_LANGUAGES_FOREIGN = {
    "🌍 English": "en",
    "🌍 Spanish": "es",
    "🌍 French": "fr",
    "🌍 German": "de",
    "🌍 Japanese": "ja",
    "🌍 Korean": "ko",
    "🌍 Chinese (Mandarin)": "zh",
    "🌍 Russian": "ru",
    "🌍 Arabic": "ar",
    "🌍 Portuguese": "pt",
    "🌍 Italian": "it",
    "🌍 Indonesian": "id",
    "🌍 Turkish": "tr",
    "🌍 Vietnamese": "vi",
    "🌍 Thai": "th",
    "🌍 Dutch": "nl",
    "🌍 Polish": "pl",
    "🌍 Swedish": "sv",
    "🌍 Ukrainian": "uk",
    "🌍 Persian (Farsi)": "fa",
}

# Unified Speech Language Map for UI selection
SPEECH_LANGUAGES = {
    "🌐 Auto-detect (any of 99+ languages automatically)": None,
    **SPEECH_LANGUAGES_INDIAN,
    **SPEECH_LANGUAGES_FOREIGN,
}


# ── OCR Supported Languages (EasyOCR) ────────────────────────────────────────
# Maps display labels to verified EasyOCR language codes
OCR_LANGUAGES_INDIAN = {
    "🇮🇳 Hindi": "hi",
    "🇮🇳 Bengali": "bn",
    "🇮🇳 Tamil": "ta",
    "🇮🇳 Telugu": "te",
    "🇮🇳 Marathi": "mr",
    "🇮🇳 Kannada": "kn",
    "🇮🇳 Urdu": "ur",
    "🇮🇳 Bhojpuri": "bho",
    "🇮🇳 Maithili": "mai",
    "🇮🇳 Nepali": "ne",
    "🇮🇳 Assamese": "as",
}

OCR_LANGUAGES_FOREIGN = {
    "🌍 English": "en",
    "🌍 Spanish": "es",
    "🌍 French": "fr",
    "🌍 German": "de",
    "🌍 Japanese": "ja",
    "🌍 Korean": "ko",
    "🌍 Chinese (Simplified)": "ch_sim",
    "🌍 Chinese (Traditional)": "ch_tra",
    "🌍 Russian": "ru",
    "🌍 Arabic": "ar",
    "🌍 Portuguese": "pt",
    "🌍 Italian": "it",
    "🌍 Indonesian": "id",
    "🌍 Turkish": "tr",
    "🌍 Vietnamese": "vi",
    "🌍 Thai": "th",
    "🌍 Dutch": "nl",
    "🌍 Polish": "pl",
    "🌍 Swedish": "sv",
    "🌍 Ukrainian": "uk",
    "🌍 Persian": "fa",
}

# Unified OCR Language Map for UI selection
OCR_LANGUAGES = {
    **OCR_LANGUAGES_FOREIGN,
    **OCR_LANGUAGES_INDIAN,
}

# Mapping of language codes to readable names for display
LANGUAGE_NAME_MAP = {
    "en": "English",
    "hi": "Hindi",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "ja": "Japanese",
    "ko": "Korean",
    "zh": "Chinese",
    "ru": "Russian",
    "ar": "Arabic",
    "pt": "Portuguese",
    "it": "Italian",
    "id": "Indonesian",
    "tr": "Turkish",
    "vi": "Vietnamese",
    "th": "Thai",
    "nl": "Dutch",
    "pl": "Polish",
    "sv": "Swedish",
    "uk": "Ukrainian",
    "fa": "Persian",
    "bn": "Bengali",
    "ta": "Tamil",
    "te": "Telugu",
    "mr": "Marathi",
    "ur": "Urdu",
    "gu": "Gujarati",
    "kn": "Kannada",
    "ml": "Malayalam",
    "pa": "Punjabi",
    "ne": "Nepali",
    "sa": "Sanskrit",
    "as": "Assamese",
    "bho": "Bhojpuri",
    "mai": "Maithili",
    "ch_sim": "Chinese (Simplified)",
    "ch_tra": "Chinese (Traditional)",
}


# ── Translation Target Languages ─────────────────────────────────────────────
TRANSLATION_LANGUAGES = {
    "🌍 English": "en",
    "🇮🇳 Hindi (हिंदी)": "hi",
    "🇮🇳 Bengali (বাংলা)": "bn",
    "🇮🇳 Tamil (தமிழ்)": "ta",
    "🇮🇳 Telugu (తెలుగు)": "te",
    "🇮🇳 Marathi (मराठी)": "mr",
    "🇮🇳 Gujarati (ગુજરાતી)": "gu",
    "🇮🇳 Kannada (ಕನ್ನಡ)": "kn",
    "🇮🇳 Malayalam (മലയാളം)": "ml",
    "🇮🇳 Punjabi (ਪੰਜਾਬੀ)": "pa",
    "🇮🇳 Urdu (اردو)": "ur",
    "🇮🇳 Nepali (नेपाली)": "ne",
    "🌍 Spanish (Español)": "es",
    "🌍 French (Français)": "fr",
    "🌍 German (Deutsch)": "de",
    "🌍 Japanese (日本語)": "ja",
    "🌍 Korean (한국어)": "ko",
    "🌍 Chinese Simplified (简体中文)": "zh-CN",
    "🌍 Russian (Русский)": "ru",
    "🌍 Arabic (العربية)": "ar",
    "🌍 Portuguese (Português)": "pt",
    "🌍 Italian (Italiano)": "it",
    "🌍 Indonesian (Bahasa)": "id",
    "🌍 Turkish (Türkçe)": "tr",
    "🌍 Vietnamese (Tiếng Việt)": "vi",
    "🌍 Thai (ไทย)": "th",
    "🌍 Dutch (Nederlands)": "nl",
}


# ── OpenCLIP & Reference Library Settings ───────────────────────────────────
# Model architecture and pre-trained weights tag
CLIP_MODEL_NAME = "ViT-B-32"
CLIP_PRETRAINED_TAG = "laion2b_s34b_b79k"

# Default library paths
from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent.parent
LIBRARY_DIR = BASE_DIR / "data" / "library"
LIBRARY_IMAGES_DIR = LIBRARY_DIR / "images"
LIBRARY_TITLES_FILE = LIBRARY_DIR / "titles.json"
LIBRARY_INDEX_FILE = LIBRARY_DIR / "images.index"
LIBRARY_IMAGE_META_FILE = LIBRARY_DIR / "image_meta.json"

# Cache paths
CACHE_DIR = BASE_DIR / "data" / "cache"
SEARCH_CACHE_FILE = CACHE_DIR / "external_search.json"

# ── Multimodal Fusion & Scoring Weights (Task 7) ────────────────────────────
VISUAL_WEIGHT = 0.55
# ── Local NLI & Evidence Filtering Settings (Task 8C) ───────────────────────
NLI_MODEL_NAME = "cross-encoder/nli-deberta-v3-small"
SIMILARITY_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Evidence passage filtering threshold (cosine similarity with sentence embedding)
# Sentences with similarity >= threshold are kept as relevant evidence
EVIDENCE_SIMILARITY_THRESHOLD = 0.42

# Confidence thresholds for Local NLI model
LOCAL_NLI_ENTAILMENT_THRESHOLD = 0.70    # >= 70% entailment
LOCAL_NLI_CONTRADICTION_THRESHOLD = 0.70  # >= 70% contradiction

# Minimum distinct evidence sources/pages required to declare supported or contradicted
MIN_AGREEING_SOURCES = 2
TEXT_WEIGHT = 0.45
MULTIMODAL_BONUS = 0.10  # Reward titles confirmed by both visual keyframes & text clues

# Confidence labels thresholds
CONFIDENCE_THRESHOLD_HIGH = 0.70
CONFIDENCE_THRESHOLD_MEDIUM = 0.50
CONFIDENCE_THRESHOLD_LOW = 0.35

# ── Google Gemini LLM Settings ──────────────────────────────────────────────
# Current recommended Google Gemini free-tier flash model
GEMINI_MODEL = "gemini-2.5-flash"

# ── Manipulation Check Settings (Task 9) ────────────────────────────────────
# Pretrained deepfake / AI-image detector on HuggingFace (Apache-2.0, ViT-based, ~327 MB)
DEEPFAKE_MODEL_NAME = "dima806/deepfake_vs_real_image_detection"

# ── Content Type Classification Settings (Task A) ───────────────────────────
CONTENT_TYPES = (
    "anime",
    "movie",
    "tv_show",
    "manhwa_manga_webtoon",
    "book",
    "other_video",
)

CONTENT_TYPE_PROMPTS = {
    "anime": "a screenshot from an anime",
    "movie": "a scene from a live-action movie",
    "tv_show": "a scene from a live-action television show or series",
    "manhwa_manga_webtoon": "a manhwa, manga, or webtoon comic panel",
    "book": "a book cover or printed book page",
    "other_video": "an ordinary social media video or vlog",
}

CONTENT_TYPE_KEYWORDS = {
    "anime": ["anime", "episode", "ep", "opening", "ending", "ost", "amv", "crunchyroll", "sub", "dub", "shonen", "isekai"],
    "movie": ["movie", "film", "cinema", "trailer", "box office", "director", "actor", "theaters", "hollywood", "bollywood"],
    "tv_show": ["season", "series", "episode", "show", "netflix", "sitcom", "finale", "tv", "drama"],
    "manhwa_manga_webtoon": ["manhwa", "manga", "webtoon", "chapter", "ch", "panel", "scanlation", "regressor"],
    "book": ["book", "novel", "author", "page", "pages", "chapter", "read", "reading", "paperback", "hardcover", "bestseller"],
    "other_video": ["vlog", "tutorial", "recipe", "workout", "news", "podcast", "travel", "haul", "unboxing"],
}

CONTENT_TYPE_WEIGHTS = {
    "text": 0.35,
    "clip": 0.40,
    "candidates": 0.25,
}


