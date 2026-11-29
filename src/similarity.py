"""
src/similarity.py
Sentence-level relevance filtering using sentence-transformers/all-MiniLM-L6-v2.

We use the raw transformers AutoTokenizer + AutoModel + mean pooling so that the
`sentence_transformers` package is NOT required.

Model: sentence-transformers/all-MiniLM-L6-v2 (Apache-2.0).
Expected size: ~90 MB (cached in ~/.cache/huggingface/hub).
"""

import logging
import re
from functools import lru_cache
from typing import List

import numpy as np

from src.config import SIMILARITY_MODEL_NAME, EVIDENCE_SIMILARITY_THRESHOLD

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _load_sim_model():
    """Load the sentence embedding model.

    Tries local HF cache first; if not cached, downloads with a log message.
    Returns (tokenizer, model).
    """
    from transformers import AutoTokenizer, AutoModel

    try:
        tokenizer = AutoTokenizer.from_pretrained(SIMILARITY_MODEL_NAME, local_files_only=True)
        model = AutoModel.from_pretrained(SIMILARITY_MODEL_NAME, local_files_only=True)
        logger.info(f"[similarity] Loaded {SIMILARITY_MODEL_NAME} from local cache.")
    except Exception:
        logger.info(
            f"[similarity] {SIMILARITY_MODEL_NAME} not in local cache. "
            "Downloading (~90 MB, Apache-2.0)…"
        )
        try:
            tokenizer = AutoTokenizer.from_pretrained(SIMILARITY_MODEL_NAME)
            model = AutoModel.from_pretrained(SIMILARITY_MODEL_NAME)
        except Exception as e:
            raise RuntimeError(
                f"Cannot load similarity model '{SIMILARITY_MODEL_NAME}': {e}. "
                "Check your internet connection or pre-download the model."
            )

    model.eval()
    return tokenizer, model


# ---------------------------------------------------------------------------
# Embedding helpers
# ---------------------------------------------------------------------------

def _mean_pool(token_embeddings, attention_mask):
    """Mean pooling over non-padding tokens."""
    mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    return (token_embeddings * mask_expanded).sum(1) / mask_expanded.sum(1).clamp(min=1e-9)


def sentence_embeddings(texts: List[str]) -> np.ndarray:
    """Return L2-normalised mean-pooled embeddings for a list of texts.

    Shape: (len(texts), 384)
    """
    import torch

    tokenizer, model = _load_sim_model()
    encoded = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=128,
        return_tensors="pt",
    )
    with torch.no_grad():
        outputs = model(**encoded)
    pooled = _mean_pool(outputs.last_hidden_state, encoded["attention_mask"])
    pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
    return pooled.cpu().numpy()


def cosine_sim(emb_a: np.ndarray, emb_b: np.ndarray) -> float:
    """Cosine similarity between two 1-D embeddings (already L2-normalised → dot product)."""
    return float(np.dot(emb_a, emb_b))


# ---------------------------------------------------------------------------
# Sentence splitting
# ---------------------------------------------------------------------------

def _split_sentences(text: str) -> List[str]:
    """Split text into sentences using basic punctuation heuristics.

    Splits on sentence-ending punctuation [.!?] followed by whitespace or quotes/parentheses.
    """
    lines = [line.strip() for line in text.split("\n") if line.strip()]
    sentences = []
    pattern = re.compile(r'(?:(?<=[.!?])\s+|(?<=[.!?][)"\'])\s+)')
    for line in lines:
        sents = pattern.split(line)
        for s in sents:
            s = s.strip()
            if s:
                sentences.append(s)
    return sentences


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def top_k_sentences(
    passage: str,
    claim: str,
    k: int = 3,
    threshold: float = None,
) -> List[str]:
    """Extract the top-k most relevant sentences from *passage* for *claim*.

    Only sentences with cosine similarity >= threshold are returned.
    Returns up to k sentences, sorted by similarity descending.

    Args:
        passage:   Full article text (or extract).
        claim:     The factual claim to match against.
        k:         Maximum number of sentences to return.
        threshold: Minimum similarity (defaults to EVIDENCE_SIMILARITY_THRESHOLD).

    Returns:
        List of sentence strings, best-first. Empty list if none pass threshold.
    """
    if threshold is None:
        threshold = EVIDENCE_SIMILARITY_THRESHOLD

    sentences = _split_sentences(passage)
    # Filter very short sentences (likely headings or fragments)
    sentences = [s for s in sentences if len(s.split()) >= 5]
    if not sentences:
        return []

    try:
        all_texts = [claim] + sentences
        embs = sentence_embeddings(all_texts)
        claim_emb = embs[0]
        sent_embs = embs[1:]

        scored = [
            (cosine_sim(claim_emb, sent_embs[i]), sentences[i])
            for i in range(len(sentences))
        ]
        scored.sort(key=lambda x: x[0], reverse=True)

        # Apply threshold
        filtered = [(score, sent) for score, sent in scored if score >= threshold]

        return [sent for _, sent in filtered[:k]]
    except Exception as e:
        logger.warning(f"[similarity] top_k_sentences failed: {e}")
        return []
