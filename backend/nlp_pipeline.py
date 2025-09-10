# ==== Robust NLP Utilities with Graceful Fallbacks ====

import os
import re
from typing import List, Dict, Any

# -------- Optional deps detection --------
def _is_available(mod_name: str) -> bool:
    try:
        _import_(mod_name)
        return True
    except Exception:
        return False

HAVE_NUMPY           = _is_available("numpy")
HAVE_TRANSFORMERS    = _is_available("transformers") and HAVE_NUMPY
HAVE_SENTENCE_TX     = _is_available("sentence_transformers") and HAVE_NUMPY
HAVE_SPACY           = _is_available("spacy")
HAVE_BERTOPIC        = _is_available("bertopic") and HAVE_NUMPY and _is_available("sklearn") and _is_available("hdbscan") and _is_available("umap")
HAVE_PANDAS          = _is_available("pandas")  # BERTopic returns DataFrame in get_topic_info

# -------- NLTK setup (with resource fallbacks) --------
import nltk
try:
    nltk.download("punkt", quiet=True)
except Exception:
    pass

# NLTK 3.8 sometimes also needs punkt_tab
try:
    nltk.download("punkt_tab", quiet=True)
except Exception:
    pass

# VADER lexicon for sentiment fallback
try:
    nltk.download("vader_lexicon", quiet=True)
except Exception:
    pass

from nltk.tokenize.punkt import PunktSentenceTokenizer
from nltk.sentiment import SentimentIntensityAnalyzer

# Safe sentence splitter fallback
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")

def safe_sentence_tokenize(text: str) -> List[str]:
    text = (text or "").strip()
    if not text:
        return []
    try:
        # If NLTK punkt resources are OK, this gives best quality
        tokenizer = PunktSentenceTokenizer()
        sents = tokenizer.tokenize(text)
        # Fallback to regex if punkt returned nothing (edge cases)
        if not sents:
            sents = _SENT_SPLIT_RE.split(text)
        return [s.strip() for s in sents if s and len(s.split()) >= 2]
    except Exception:
        # Regex fallback
        sents = _SENT_SPLIT_RE.split(text)
        return [s.strip() for s in sents if s and len(s.split()) >= 2]

# -------- Optional: spaCy noun chunking with fallback --------
def _load_spacy():
    if not HAVE_SPACY:
        return None
    import spacy
    try:
        return spacy.load("en_core_web_sm")
    except Exception:
        return None

_NLP = _load_spacy()

def extract_noun_keywords(text: str) -> List[str]:
    text = (text or "").strip()
    if not text:
        return []
    if _NLP is not None:
        try:
            doc = _NLP(text)
            kws = []
            for chunk in doc.noun_chunks:
                words = [w for w in chunk.text.lower().split() if len(w) > 3]
                kws.extend(words)
            # simple frequency filter
            return sorted(set(kws), key=lambda w: (-text.lower().count(w), w))[:15]
        except Exception:
            pass
    # Heuristic fallback: top frequent words (excluding very short tokens)
    tokens = [t for t in re.findall(r"[A-Za-z][A-Za-z\-']{3,}", text.lower())]
    # basic stop set
    stops = set("""
        the and for with from this that have been were was into over under after before they them his her she him its our your you are not but had has their there
        about into onto out than then when where which while whose what who whom will would could should shall
    """.split())
    tokens = [t for t in tokens if t not in stops]
    # simple frequency count
    freq = {}
    for t in tokens:
        freq[t] = freq.get(t, 0) + 1
    return [w for w, _ in sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))][:15]

# -------- Topic Modeling (BERTopic if available; otherwise fallbacks) --------
if HAVE_BERTOPIC and HAVE_SENTENCE_TX:
    from bertopic import BERTopic
    from sentence_transformers import SentenceTransformer
    import umap

    # Light UMAP config for speed/stability on short texts
    _umap = umap.UMAP(n_components=2, n_neighbors=5, min_dist=0.1, metric="cosine")
    _st_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    _topic_model = BERTopic(embedding_model=_st_model, verbose=False, umap_model=_umap)
else:
    _topic_model = None

def chunk_text(text: str, max_sent_per_chunk: int = 4, min_tokens: int = 6) -> List[str]:
    sentences = safe_sentence_tokenize(text)
    if not sentences:
        return []
    chunks, current = [], []
    for s in sentences:
        current.append(s)
        if len(current) >= max_sent_per_chunk:
            chunk = " ".join(current)
            if len(chunk.split()) >= min_tokens:
                chunks.append(chunk)
            current = []
    if current:
        chunk = " ".join(current)
        if len(chunk.split()) >= min_tokens:
            chunks.append(chunk)
    return chunks

def extract_topics_from_text(text: str) -> Dict[str, Any]:
    text = (text or "").strip()
    if not text:
        return {"error": "Empty text"}

    chunks = chunk_text(text)
    # If we have too few chunks or no topic model, return keyword-based fallback
    if _topic_model is None or len(chunks) < 3:
        kws = extract_noun_keywords(text)
        fallback_name = ", ".join(kws[:10]) if kws else "insufficient content"
        return {
            "dominant_topics": [{"Topic": -1, "Count": max(1, len(chunks)), "Name": fallback_name}],
            "topic_representations": {},
            "warning": "Short input or topic model unavailable. Returning keyword-based summary."
        }

    try:
        topics, _ = _topic_model.fit_transform(chunks)
        topic_info = _topic_model.get_topic_info()
        top_topics = _topic_model.get_topics()
        # Defensive: ensure pandas frame exists
        if HAVE_PANDAS and hasattr(topic_info, "head"):
            dom = topic_info.head(3).to_dict(orient="records")
        else:
            # Minimal representation if pandas is not available
            # Build a small frequency table from topics list
            from collections import Counter
            c = Counter(t for t in topics if t != -1)
            dom = [{"Topic": k, "Count": v, "Name": f"Topic {k}"} for k, v in c.most_common(3)]
        reprs = {k: v for k, v in top_topics.items() if k != -1}
        return {"dominant_topics": dom, "topic_representations": reprs}
    except Exception as e:
        # Final fallback
        kws = extract_noun_keywords(text)
        return {
            "dominant_topics": [{"Topic": -1, "Count": len(chunks), "Name": ", ".join(kws[:10])}],
            "topic_representations": {},
            "warning": f"Topic modeling failed: {e}. Returning keyword-based summary."
        }

# -------- Sentiment (Transformers if possible; VADER fallback) --------
if HAVE_TRANSFORMERS:
    from transformers import pipeline
    try:
        _sentiment_model = pipeline(
            "sentiment-analysis",
            model="distilbert-base-uncased-finetuned-sst-2-english",
        )
    except Exception:
        _sentiment_model = None
else:
    _sentiment_model = None

_vader = None
try:
    _vader = SentimentIntensityAnalyzer()
except Exception:
    _vader = None

def analyze_sentiment(text: str) -> Dict[str, Any]:
    text = (text or "").strip()
    if not text:
        return {"error": "Empty text"}

    # Preferred: Transformers
    if _sentiment_model is not None:
        try:
            # Limit to ~512 chars to be safe; tokenization happens internally
            result = _sentiment_model(text[:1024])[0]
            return {"label": result["label"], "score": round(float(result["score"]), 3)}
        except Exception as e:
            # Fall through to VADER
            pass

    # Fallback: VADER (no NumPy required)
    if _vader is not None:
        try:
            s = _vader.polarity_scores(text)
            # Map compound score to POS/NEG/NEU
            comp = s.get("compound", 0.0)
            if comp >= 0.05:
                label = "POSITIVE"
            elif comp <= -0.05:
                label = "NEGATIVE"
            else:
                label = "NEUTRAL"
            return {"label": label, "score": round(comp, 3)}
        except Exception as e:
            return {"error": f"VADER failed: {e}"}

    return {"error": "No sentiment backend available (Transformers/NumPy missing and VADER unavailable)."}

# -------- Political bias (zero-shot if possible; heuristic fallback) --------
if HAVE_TRANSFORMERS:
    from transformers import pipeline as hf_pipeline
    try:
        _zs_classifier = hf_pipeline("zero-shot-classification", model="facebook/bart-large-mnli")
    except Exception:
        _zs_classifier = None
else:
    _zs_classifier = None

# lightweight keyword heuristic for fallback
_LEFT = {"progressive", "left", "liberal", "democrat", "climate", "union", "welfare", "redistribution"}
_RIGHT = {"conservative", "right", "republican", "tax cuts", "border", "pro-life", "gun rights", "nationalist"}

def classify_bias(text: str) -> Dict[str, Any]:
    text = (text or "").strip()
    if not text:
        return {"error": "Empty text"}

    if _zs_classifier is not None:
        try:
            labels = ["left", "center", "right"]
            res = _zs_classifier(text[:1024], candidate_labels=labels)
            top = res["labels"][0]
            scores = {lab: round(float(score), 3) for lab, score in zip(res["labels"], res["scores"])}
            return {"label": top, "scores": scores}
        except Exception:
            pass

    # Heuristic fallback (very rough; transparent about limitations)
    tl = text.lower()
    left_hits  = sum(t in tl for t in _LEFT)
    right_hits = sum(t in tl for t in _RIGHT)
    if left_hits > right_hits:
        label = "left"
        scores = {"left": 0.6, "center": 0.2, "right": 0.2}
    elif right_hits > left_hits:
        label = "right"
        scores = {"left": 0.2, "center": 0.2, "right": 0.6}
    else:
        label = "center"
        scores = {"left": 0.33, "center": 0.34, "right": 0.33}
    return {
        "label": label,
        "scores": {k: round(v, 3) for k, v in scores.items()},
        "note": "Heuristic fallback used; install NumPy/Transformers for zero-shot classification."
    }

# -------- Public API (your original names preserved) --------
def extract_topics_from_text_public(text: str) -> Dict[str, Any]:
    return extract_topics_from_text(text)

def analyze_sentiment_public(text: str) -> Dict[str, Any]:
    return analyze_sentiment(text)

def classify_bias_public(text: str) -> Dict[str, Any]:
    return classify_bias(text)

# Example combined driver
def analyze_text(text: str) -> Dict[str, Any]:
    return {
        "topics": extract_topics_from_text_public(text),
        "sentiment": analyze_sentiment_public(text),
        "political_bias": classify_bias_public(text),
    }