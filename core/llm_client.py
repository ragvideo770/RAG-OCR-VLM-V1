# core/llm_client.py  — v6.0 (VIDEO-AWARE CONTEXT + STREAMING IMPROVED)
# ═══════════════════════════════════════════════════════════════════════
#
#  v6.0 IMPROVEMENTS:
#    VIDEO-AWARE-1  synthesize_answer() now accepts video_metadata dict
#                   containing title, summary, domain, keywords, topics.
#                   This is injected as a "video overview" block at the
#                   top of the user prompt so the LLM understands the
#                   full context of the video before reading chunks.
#
#    VIDEO-AWARE-2  New _build_video_context_block() helper — formats
#                   the video overview cleanly in all 3 languages.
#
#    VIDEO-AWARE-3  stream_answer() also accepts video_metadata —
#                   the streaming path and blocking path are now identical
#                   in quality; neither is a second-class citizen.
#
#    VIDEO-AWARE-4  _build_system_prompt() upgraded: the LLM is now
#                   explicitly told to reason as "someone who has watched
#                   this specific video", not a generic video analyst.
#                   The video title + domain are embedded in the system
#                   prompt for maximum grounding.
#
#    VIDEO-AWARE-5  max_items 5 → 8 for better coverage, num_predict
#                   384 → 512 for fuller answers.
#
#    STREAM-1       stream_answer() now sends a metadata SSE preamble
#                   (event:meta) before the first token so the frontend
#                   can show the video title / intent / language while
#                   tokens are still streaming.
#
#  Previous fixes kept:
#    BUG-5  stream_answer() with Ollama stream:true NDJSON
#    FIX-1  think=false for Qwen3/3.5
#    FIX-2  Single LLM call, no retry
#    FIX-3  Relaxed quality validation
#    FIX-4  max_items, text truncation
#
# ═══════════════════════════════════════════════════════════════════════

from __future__ import annotations

import json
import logging
import math
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Generator, List, Optional, Tuple

import requests

try:
    from config.settings import settings
except Exception:
    settings = None

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────

DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_TIMEOUT = 300
DEFAULT_NUM_PREDICT = 512          # v6.0: 384 → 512
DEFAULT_TEMPERATURE = 0.3
DEFAULT_TOP_P = 0.85
DEFAULT_REPEAT_PENALTY = 1.15

PREFERRED_MODEL_PRIORITY = [
     "qwen3.5:2b", "qwen3:4b", "qwen3:8b", "qwen3:1.7b",
    "qwen2.5:7b", "qwen2.5:3b", "qwen2.5:1.5b",
    "mistral:7b", "llama3.1:8b", "llama3.2:3b", "phi3:3.8b", "gemma2:2b",
]

PREFERRED_FAMILIES = [
    "qwen3.5", "qwen3", "qwen2.5", "qwen",
    "mistral", "llama3", "phi", "gemma",
]

TEMPORAL_PATTERNS = [
    r"\bwhen\b", r"\bwhat time\b", r"\bhow long\b",
    r"\bstart\b", r"\bend\b", r"\bbefore\b", r"\bafter\b",
    r"\bfirst\b", r"\blast\b", r"\bthen\b", r"\bduring\b",
    r"\bminute\b", r"\bsecond\b", r"\btimestamp\b", r"\bhour\b",
    r"\bmoment\b", r"\bbeginning\b", r"\bsequence\b",
    r"\bquand\b", r"\bà quel moment\b", r"\bdébut\b", r"\bfin\b",
    r"\bavant\b", r"\baprès\b", r"\bpremier\b", r"\bdernier\b",
    r"\bpendant\b", r"\bcombien de temps\b", r"\bdurant\b",
    r"\bوقت\b", r"\bمتى\b", r"\bقبل\b", r"\bبعد\b",
    r"\bأول\b", r"\bآخر\b", r"\bبداية\b", r"\bنهاية\b",
    r"\bخلال\b", r"\bمدة\b",
]

LIST_PATTERNS = [
    r"\blist\b", r"\ball\b", r"\bwhich\b", r"\bwhat are\b",
    r"\bname\b", r"\benumerate\b", r"\bgive me\b",
    r"\bhow many\b", r"\bevery\b", r"\beach\b",
    r"\bliste\b", r"\btous\b", r"\btoutes\b", r"\bquels\b",
    r"\bquelles\b", r"\bénumère\b", r"\bcombien\b", r"\bchaque\b",
    r"\bاذكر\b", r"\bما هي\b", r"\bجميع\b", r"\bكل\b",
    r"\bكم\b", r"\bعدد\b",
]

TRANSLATE_PATTERNS = [
    r"\btranslat\b", r"\btraduction\b", r"\bترجم\b", r"\bترجمة\b",
    r"\bin arabic\b", r"\bin french\b", r"\bin english\b",
    r"\ben arabe\b", r"\ben français\b", r"\ben anglais\b",
    r"\bبالعربية\b", r"\bبالفرنسية\b", r"\bبالإنجليزية\b",
]

FACTUAL_PATTERNS = [
    r"\bdid\b", r"\bdoes\b", r"\bis\b", r"\bwas\b", r"\bwere\b",
    r"\bwhat\b", r"\bwho\b", r"\bwhy\b", r"\bhow\b",
    r"\best-ce que\b", r"\bqui\b", r"\bquoi\b", r"\bpourquoi\b",
    r"\bcomment\b", r"\bهل\b", r"\bما\b", r"\bلماذا\b", r"\bكيف\b",
    r"\bمن\b",
]

YES_NO_PATTERNS = [
    r"^did\b", r"^does\b", r"^do\b", r"^is\b", r"^are\b",
    r"^was\b", r"^were\b", r"^can\b", r"^could\b", r"^will\b",
    r"^has\b", r"^have\b",
    r"^est-ce que\b", r"^est-il\b",
    r"^هل\b",
]

SUMMARY_PATTERNS = [
    r"\bsummar\b", r"\boverall\b", r"\babout\b", r"\bmain\b",
    r"\btopic\b", r"\btheme\b", r"\bexplain\b", r"\bdescribe\b",
    r"\bde quoi\b", r"\bsujet\b", r"\brésume\b", r"\bparle\b",
    r"\bما موضوع\b", r"\bما هو\b", r"\bيتحدث عن\b",
]


# ─────────────────────────────────────────────────────────────────────
# DATA CLASSES
# ─────────────────────────────────────────────────────────────────────

@dataclass
class LLMAnswer:
    answer: str
    model: Optional[str]
    used_fallback: bool
    citations: List[Dict[str, Any]]
    intent: str
    language_hint: str
    raw: Optional[Dict[str, Any]] = None


# ─────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────

def _cfg(name: str, default: Any) -> Any:
    if settings is None:
        return default
    return getattr(settings, name, default)


def _get_ollama_base_url() -> str:
    host = _cfg("ollama_host", None)
    port = _cfg("ollama_port", None)
    url = _cfg("ollama_url", None) or _cfg("ollama_base_url", None)
    if isinstance(url, str) and url.strip():
        return url.rstrip("/")
    if host and port:
        return f"http://{host}:{port}"
    return DEFAULT_OLLAMA_URL


def _timeout() -> int:
    return int(_cfg("ollama_timeout", DEFAULT_TIMEOUT))


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return default


def _normalize_text(text: Any) -> str:
    if text is None:
        return ""
    return str(text).strip()


def _format_ts(seconds: Any) -> str:
    try:
        s = max(0.0, float(seconds))
    except Exception:
        return "00:00"
    total = int(round(s))
    h, remainder = divmod(total, 3600)
    m, sec = divmod(remainder, 60)
    if h > 0:
        return f"{h:02d}:{m:02d}:{sec:02d}"
    return f"{m:02d}:{sec:02d}"


def _score_of(result: Any) -> float:
    for key in ("rerank_score", "score", "hybrid_score", "dense_score", "sparse_score"):
        val = result.get(key) if isinstance(result, dict) else getattr(result, key, None)
        if val is not None:
            return _safe_float(val, 0.0)
    return 0.0


def _get(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _result_text(result: Any) -> str:
    return (
        _normalize_text(_get(result, "text"))
        or _normalize_text(_get(result, "original_text"))
        or _normalize_text(_get(result, "search_text"))
    )


def _collect_key_points(result: Any) -> List[str]:
    kp = _get(result, "key_points")
    if kp is None:
        return []
    if isinstance(kp, list):
        return [str(x).strip() for x in kp if str(x).strip()]
    if isinstance(kp, str):
        lines = [x.strip("-• \t\r\n") for x in kp.splitlines()]
        return [x for x in lines if x]
    return []


_MATCH_STOPWORDS = {
    "when", "what", "time", "did", "does", "do", "is", "was", "were", "the", "a", "an",
    "mention", "mentioned", "mentions", "say", "says", "said", "talk", "talked", "about",
    "this", "that", "these", "those", "there", "their", "video", "speaker", "moment",
    "quand", "quel", "quelle", "quelles", "quels", "moment", "temps", "mentionne", "parle",
    "dit", "dans", "cette", "vidéo", "video", "est", "sont", "les", "des", "une", "un",
    "متى", "ما", "ماذا", "قال", "ذكر", "تحدث", "هذا", "هذه", "ذلك", "هناك", "فيديو",
}


def _normalize_match_token(token: Any) -> str:
    token = re.sub(r"[^\w\u0600-\u06FF]+", "", str(token or "").strip().lower())
    if token.endswith("'s"):
        token = token[:-2]
    if len(token) > 4 and token.endswith("s"):
        token = token[:-1]
    return token


def _tokenize_for_match(text: Any) -> List[str]:
    raw = re.findall(r"[\w\u0600-\u06FF']+", str(text or "").lower())
    out: List[str] = []
    for tok in raw:
        norm = _normalize_match_token(tok)
        if len(norm) >= 3:
            out.append(norm)
    return out


def _extract_question_keywords(question: str) -> List[str]:
    keywords: List[str] = []
    seen = set()
    for tok in _tokenize_for_match(question):
        if tok in _MATCH_STOPWORDS:
            continue
        if tok not in seen:
            seen.add(tok)
            keywords.append(tok)
    return keywords[:12]


def _extract_timeline_segments(result: Any) -> List[Dict[str, Any]]:
    meta = _get(result, "metadata", {}) or {}
    timeline = meta.get("timeline_segments") or meta.get("segments") or []
    return [seg for seg in timeline if isinstance(seg, dict)]


def _score_timeline_segment(seg: Dict[str, Any], keywords: List[str]) -> float:
    if not keywords:
        return 0.0
    text = str(seg.get("text") or "")
    if not text.strip():
        return 0.0
    normalized_text = " ".join(_tokenize_for_match(text))
    token_set = set(normalized_text.split())
    score = 0.0
    for kw in keywords:
        if kw in token_set:
            score += 4.0
        elif kw in normalized_text:
            score += 2.5
    if keywords and len(token_set.intersection(keywords)) == len(keywords):
        score += 1.5
    return score


def _refine_with_word_timings(words: List[Dict[str, Any]], keywords: List[str]) -> Optional[Dict[str, Any]]:
    if not words or not keywords:
        return None
    for word in words:
        token = _normalize_match_token(word.get("word") or word.get("text") or word.get("token"))
        if token and token in keywords:
            start = word.get("start", word.get("start_time"))
            end = word.get("end", word.get("end_time", start))
            if start is not None:
                start_f = _safe_float(start)
                end_f = _safe_float(end, start_f)
                return {
                    "start_time": start_f,
                    "end_time": max(start_f, end_f),
                    "matched_word": token,
                }
    return None


def _find_precise_span(result: Any, question: str) -> Optional[Dict[str, Any]]:
    keywords = _extract_question_keywords(question)
    if not keywords:
        return None
    timeline = _extract_timeline_segments(result)
    if not timeline:
        return None

    best_seg: Optional[Dict[str, Any]] = None
    best_score = 0.0
    for seg in timeline:
        score = _score_timeline_segment(seg, keywords)
        if score <= 0.0:
            continue
        if best_seg is None:
            best_seg = seg
            best_score = score
            continue
        seg_start = _safe_float(seg.get("start_time"), 0.0)
        best_start = _safe_float(best_seg.get("start_time"), 0.0)
        if score > best_score or (abs(score - best_score) < 1e-9 and seg_start < best_start):
            best_seg = seg
            best_score = score

    if best_seg is None:
        return None

    refined = _refine_with_word_timings(best_seg.get("words") or [], keywords)
    if refined is not None:
        refined["matched_text"] = str(best_seg.get("text") or "").strip()
        return refined

    start = _safe_float(best_seg.get("start_time"), 0.0)
    end = _safe_float(best_seg.get("end_time"), start)
    return {
        "start_time": start,
        "end_time": max(start, end),
        "matched_text": str(best_seg.get("text") or "").strip(),
    }


def _inject_primary_timestamp(text: str, exact_ts: str, language_hint: str) -> str:
    updated = re.sub(r"\[(\d{1,2}:\d{2}(?::\d{2})?)\]", f"[{exact_ts}]", text, count=1)
    if updated == text:
        updated = re.sub(r"\b(\d{1,2}:\d{2}(?::\d{2})?)\b", exact_ts, text, count=1)
    if exact_ts not in updated[:120]:
        prefix = {
            "ar": f"الطابع الزمني الأدق هو [{exact_ts}].\n",
            "fr": f"Le timestamp exact est [{exact_ts}].\n",
            "en": f"The exact timestamp is [{exact_ts}].\n",
        }.get(language_hint, f"The exact timestamp is [{exact_ts}].\n")
        updated = prefix + updated
    return updated
    if isinstance(kp, list):
        return [str(x).strip() for x in kp if str(x).strip()]
    if isinstance(kp, str):
        lines = [x.strip("-• \t\r\n") for x in kp.splitlines()]
        return [x for x in lines if x]
    return []


# ─────────────────────────────────────────────────────────────────────
# LANGUAGE / INTENT DETECTION
# ─────────────────────────────────────────────────────────────────────

def _detect_language_hint(
        question: str,
        results: Optional[List[Any]] = None,
) -> str:
    q = question or ""
    # 1. Explicit target-language keywords take priority (e.g. "translate in arabic")
    q_lower = q.lower()
    if any(kw in q_lower for kw in ("in arabic", "en arabe", "بالعربية", "إلى العربية", "to arabic")):
        return "ar"
    if any(kw in q_lower for kw in ("in french", "en français", "en francais", "بالفرنسية", "to french")):
        return "fr"
    if any(kw in q_lower for kw in ("in english", "en anglais", "بالإنجليزية", "to english")):
        return "en"
    # 2. Script-based detection (Arabic characters in the query itself)
    arabic_chars = sum(1 for c in q if "\u0600" <= c <= "\u06FF")
    if arabic_chars > 0 and arabic_chars >= len(q.replace(" ", "")) * 0.15:
        return "ar"
    q_lower_spaced = f" {q_lower} "
    french_markers = [
        " est-ce que ", " quelle ", " quelles ", " quels ", " comment ",
        " pourquoi ", " vidéo ", " qu'est-ce ", " qu'il ", " n'est ",
        " c'est ", " d'un ", " l'homme ", " dans la ", " parle ",
        " cette ", " quel ", " quoi ", " sur le ", " sur la ",
        " dans le ", " il y a ", " combien ", " après ", " avant ",
        " peut-on ", " est-il ", " sont-ils ", " ils ",
    ]
    if any(m in q_lower_spaced for m in french_markers):
        return "fr"
    french_accents = sum(1 for c in q if c in "àâäéèêëïîôùûüçœæÀÂÄÉÈÊËÏÎÔÙÛÜÇŒÆ")
    if french_accents >= 2:
        return "fr"
    if results:
        counts: Dict[str, int] = {}
        for r in results:
            lang = str(_get(r, "language") or _get(r, "lang") or "").strip().lower()
            if lang and lang != "unknown":
                counts[lang] = counts.get(lang, 0) + 1
        if counts:
            dominant = sorted(counts.items(), key=lambda x: x[1], reverse=True)[0][0]
            if dominant in ("ar", "fr"):
                return dominant
    return "en"


# ─────────────────────────────────────────────────────────────────────
# TIMESTAMP EXTRACTION — detects "at 1:23", "in the min 1:00", etc.
# ─────────────────────────────────────────────────────────────────────

_TS_PATTERNS = [
    # explicit MM:SS or HH:MM:SS
    r"(?:at|around|in|@|vers|à|عند|في)\s+(\d{1,2}:\d{2}(?::\d{2})?)",
    r"\b(\d{1,2}:\d{2}:\d{2})\b",
    r"\b(\d{1,2}:\d{2})\b",
    # "at minute 1", "in the min 1:00", "at 1 minute"
    r"(?:min(?:ute)?s?|دقيقة|دقائق|minute)\s+(\d{1,2}(?::\d{2})?)",
    r"(\d{1,2})\s*(?:min(?:ute)?s?|mn)\b",
    # "at second 30", "at 30 seconds"
    r"(?:second(?:s)?|sec|ثانية)\s+(\d+)",
    r"(\d+)\s*(?:seconds?|sec)\b",
]

def _extract_timestamp_seconds(question: str) -> Optional[float]:
    """
    Extract a timestamp (in seconds) from a question like:
    'what was said at 1:23', 'what happened in the min 00:23', 'at minute 2'
    Returns None if no timestamp found.
    """
    q = question.strip()
    for pat in _TS_PATTERNS:
        m = re.search(pat, q, re.IGNORECASE)
        if m:
            raw = m.group(1).strip()
            # Parse HH:MM:SS or MM:SS
            if ":" in raw:
                parts = raw.split(":")
                try:
                    parts = [int(p) for p in parts]
                    if len(parts) == 2:
                        return float(parts[0] * 60 + parts[1])
                    elif len(parts) == 3:
                        return float(parts[0] * 3600 + parts[1] * 60 + parts[2])
                except ValueError:
                    pass
            else:
                try:
                    val = float(raw)
                    # heuristic: if the pattern is "min X" → multiply by 60
                    if re.search(r"min(?:ute)?s?", pat, re.IGNORECASE):
                        return val * 60.0
                    return val
                except ValueError:
                    pass
    return None


def _filter_results_by_timestamp(
    results: List[Any],
    target_seconds: float,
    window: float = 30.0,
) -> List[Any]:
    """
    Return results whose time range overlaps [target - window, target + window].
    Results are sorted by proximity to target_seconds (closest first).
    Falls back to full results if nothing found in window.
    """
    lo = max(0.0, target_seconds - window)
    hi = target_seconds + window
    matched = []
    for r in results:
        start = _safe_float(_get(r, "start_time") or _get(r, "start"), 0.0)
        end = _safe_float(_get(r, "end_time") or _get(r, "end"), start + 30.0)
        if start <= hi and end >= lo:
            matched.append((abs(start - target_seconds), r))
    if matched:
        matched.sort(key=lambda x: x[0])   # closest to target first
        return [r for _, r in matched]
    return results


def _detect_intent(question: str) -> str:
    q = question.lower().strip()
    # HIGHEST PRIORITY: specific timestamp reference like "at 1:23", "in the min 00:23"
    if _extract_timestamp_seconds(question) is not None:
        return "timestamp_lookup"
    for p in TRANSLATE_PATTERNS:
        if re.search(p, q):
            return "translate"
    for p in YES_NO_PATTERNS:
        if re.search(p, q):
            return "yes_no"
    for p in SUMMARY_PATTERNS:
        if re.search(p, q):
            return "summary"
    for p in TEMPORAL_PATTERNS:
        if re.search(p, q):
            return "temporal"
    for p in LIST_PATTERNS:
        if re.search(p, q):
            return "list"
    for p in FACTUAL_PATTERNS:
        if re.search(p, q):
            return "factual"
    return "factual"


# ─────────────────────────────────────────────────────────────────────
# CITATION BUILDER
# ─────────────────────────────────────────────────────────────────────

def _make_citation(result: Any, question: Optional[str] = None) -> Dict[str, Any]:
    chunk_start = _get(result, "start_time", _get(result, "start", None))
    chunk_end = _get(result, "end_time", _get(result, "end", None))
    start = chunk_start
    end = chunk_end
    meta = _get(result, "metadata", {}) or {}
    chunk_type = _get(result, "chunk_type", "speech") or "speech"

    precise_span = None
    if question and chunk_type == "speech" and _detect_intent(question) == "temporal":
        precise_span = _find_precise_span(result, question)
        if precise_span is not None:
            start = precise_span.get("start_time", chunk_start)
            end = precise_span.get("end_time", chunk_end)

    citation = {
        "chunk_id": _get(result, "chunk_id"),
        "video_id": _get(result, "video_id"),
        "language": _get(result, "language"),
        "speaker": _get(result, "speaker"),
        "start_time": start,
        "end_time": end,
        "start_ts": _format_ts(start),
        "end_ts": _format_ts(end),
        "chunk_start_time": chunk_start,
        "chunk_end_time": chunk_end,
        "chunk_start_ts": _format_ts(chunk_start),
        "chunk_end_ts": _format_ts(chunk_end),
        "key_points": _collect_key_points(result),
        "score": _score_of(result),
        "text": _result_text(result),
        "chunk_type": chunk_type,
        "content_type": meta.get("content_type"),
        "frame_path": meta.get("frame_path"),
    }
    if precise_span is not None:
        citation["matched_text"] = precise_span.get("matched_text") or citation["text"]
        citation["matched_word"] = precise_span.get("matched_word")
        citation["timestamp_source"] = "timeline_refined"
    return citation


# ─────────────────────────────────────────────────────────────────────
# CONTEXT COMPRESSION
# ─────────────────────────────────────────────────────────────────────

def _normalize_relevance_score(result: Any) -> float:
    score = _score_of(result)
    chunk_type = _get(result, "chunk_type", "speech") or "speech"
    if chunk_type == "visual" and -1.0 <= score <= 1.0:
        return max(0.0, min(1.0, (score + 1.0) / 2.0))
    if 0.0 <= score <= 1.0:
        return score
    return 1.0 / (1.0 + math.exp(-score))


def _select_results_for_prompt(
        results: List[Any],
        *,
        question: Optional[str] = None,
        max_items: Optional[int] = None,
) -> List[Any]:
    if not results:
        return []

    ranked = sorted(results, key=_score_of, reverse=True)
    hard_cap = max_items if max_items is not None else 12
    q = (question or "").lower()
    wants_visual = any(token in q for token in [
        "image", "visual", "frame", "screen", "slide", "board", "diagram",
        "photo", "show", "look", "voir", "visuel", "écran", "tableau",
        "diagramme", "صورة", "مرئي", "إطار", "شاشة", "لوحة"
    ])

    selected: List[Any] = []
    seen_keys = set()
    normalized_scores = [_normalize_relevance_score(r) for r in ranked]
    top_score = normalized_scores[0] if normalized_scores else 0.0
    floor = max(0.38, top_score * 0.68)
    min_keep = min(3, len(ranked))

    for idx, item in enumerate(ranked):
        key = (_get(item, "chunk_id") or "", (_result_text(item) or "")[:180])
        if key in seen_keys:
            continue
        seen_keys.add(key)

        score = normalized_scores[idx]
        previous = normalized_scores[idx - 1] if idx > 0 else score
        drop = previous - score

        if len(selected) < min_keep:
            selected.append(item)
            continue
        if len(selected) >= hard_cap:
            break
        if score < floor or drop > 0.22:
            break
        selected.append(item)

    if wants_visual and not any((_get(x, "chunk_type") == "visual") for x in selected):
        for item in ranked:
            if _get(item, "chunk_type") == "visual":
                key = (_get(item, "chunk_id") or "", (_result_text(item) or "")[:180])
                if key not in seen_keys and len(selected) < hard_cap:
                    selected.append(item)
                break

    final = selected or ranked[: min(len(ranked), hard_cap)]

    # BUG-5 FIX: Re-sort chronologically so the LLM sees segments in
    # video order, not relevance-score order.  Prevents the model from
    # presenting earlier content after later content in its answer.
    # Exception: 'temporal' intent handles its own ordering via timestamps.
    intent = _detect_intent(question or "")
    if intent != "temporal":
        def _start_of(item):
            t = _get(item, "start_time") or _get(item, "start") or 0
            try:
                return float(t)
            except (TypeError, ValueError):
                return 0.0
        final = sorted(final, key=_start_of)

    return final


def _select_citations_for_output(
        citations: List[Dict[str, Any]],
        question: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """BUG-5 FIX: Return citations sorted chronologically for all intents.

    Previous behaviour:
    - temporal  → returned only the single best-scored citation (lost all others)
    - all other → returned citations in score order (wrong video order)

    New behaviour:
    - temporal  → best-scored citation first (for the primary timestamp badge),
                  then remaining sorted chronologically (full evidence preserved)
    - all other → all citations sorted chronologically by start_time
    """
    if not citations:
        return []

    def _start_ts(c: Dict[str, Any]) -> float:
        return _safe_float(c.get("start_time"), 10**9)

    def _normalized_score(c: Dict[str, Any]) -> float:
        score = _safe_float(c.get("score"), 0.0)
        chunk_type = c.get("chunk_type") or "speech"
        if chunk_type == "visual" and -1.0 <= score <= 1.0:
            return max(0.0, min(1.0, (score + 1.0) / 2.0))
        if 0.0 <= score <= 1.0:
            return score
        return 1.0 / (1.0 + math.exp(-score))

    intent = _detect_intent(question or "")

    if intent == "temporal":
        # Keep the highest-precision citation first (primary timestamp badge),
        # then append the rest in chronological order so the UI can show a
        # full timeline if it wants to.
        valid = [
            c for c in citations
            if c.get("start_time") is not None or c.get("start_ts")
        ] or list(citations)

        refined = [c for c in valid if c.get("timestamp_source") == "timeline_refined"]
        pool = refined or valid

        def _rank_key(c: Dict[str, Any]):
            exact = 1 if c.get("timestamp_source") == "timeline_refined" else 0
            non_visual = 1 if (c.get("chunk_type") or "speech") != "visual" else 0
            return (exact, non_visual, _normalized_score(c), -_start_ts(c))

        best = sorted(pool, key=_rank_key, reverse=True)[0]
        rest = sorted([c for c in pool if c is not best], key=_start_ts)
        return [best] + rest

    # For summary / translate / list / factual / yes_no:
    # sort all citations chronologically so the answer narrative matches
    # the video order.
    return sorted(citations, key=_start_ts)


def _compress_results_for_prompt(
        results: List[Any],
        max_items: int = 8,
        question: Optional[str] = None,
) -> Tuple[str, List[Dict[str, Any]]]:
    ranked = _select_results_for_prompt(results, question=question, max_items=max_items)
    citations = [_make_citation(r, question=question) for r in ranked]
    output_citations = _select_citations_for_output(citations, question=question)
    blocks = []
    for i, c in enumerate(citations, start=1):
        kp = c.get("key_points") or []
        kp_lines = "\n".join([f"    • {x}" for x in kp[:3]]) if kp else ""
        speaker = c.get("speaker") or ""
        speaker_line = ""
        if speaker and speaker not in ("unknown", "SPEAKER_00", ""):
            speaker_line = f"  Speaker: {speaker}\n"
        lang = c.get("language") or ""
        lang_line = ""
        if lang and lang != "unknown":
            lang_line = f"  Language: {lang}\n"
        chunk_type = c.get("chunk_type") or "speech"
        type_line = "  Type: visual frame\n" if chunk_type == "visual" else ""
        text = (c.get("matched_text") or c.get("text") or "").strip()
        if len(text) > 320:
            text = text[:317] + "..."
        block = (
            f"[EXCERPT {i}] [{c.get('start_ts', '??:??')} → {c.get('end_ts', '??:??')}]\n"
            f"{speaker_line}{lang_line}{type_line}"
            f"  \"{text}\"\n"
        )
        if kp_lines:
            block += f"  Key points:\n{kp_lines}\n"
        blocks.append(block)
    return "\n".join(blocks), output_citations


# ─────────────────────────────────────────────────────────────────────
# VIDEO-AWARE-2: Video context block builder
# ─────────────────────────────────────────────────────────────────────

def _build_video_context_block(
        video_metadata: Optional[Dict[str, Any]],
        language_hint: str,
) -> str:
    """
    VIDEO-AWARE-2: Format the video's high-level overview into a prompt block.
    This gives the LLM the "big picture" before reading individual chunks,
    dramatically improving answer coherence on vague or broad questions.
    """
    if not video_metadata:
        return ""

    title = (video_metadata.get("title") or "").strip()
    summary = (video_metadata.get("summary") or "").strip()
    keywords = video_metadata.get("keywords") or []
    topics = video_metadata.get("topics") or []
    domain = (video_metadata.get("domain") or "").strip()
    language = (video_metadata.get("language") or "").strip()
    duration = video_metadata.get("duration_seconds")

    if not (title or summary):
        return ""

    # Truncate summary to 500 chars to save tokens
    if len(summary) > 500:
        summary = summary[:497] + "..."

    if language_hint == "ar":
        header = "═══ نظرة عامة على الفيديو ═══"
        title_label = "العنوان"
        summary_label = "الملخص"
        topics_label = "المواضيع"
        domain_label = "المجال"
        duration_label = "المدة"
    elif language_hint == "fr":
        header = "═══ Aperçu de la vidéo ═══"
        title_label = "Titre"
        summary_label = "Résumé"
        topics_label = "Sujets"
        domain_label = "Domaine"
        duration_label = "Durée"
    else:
        header = "═══ Video Overview ═══"
        title_label = "Title"
        summary_label = "Summary"
        topics_label = "Topics"
        domain_label = "Domain"
        duration_label = "Duration"

    lines = [header]
    if title:
        lines.append(f"{title_label}: {title}")
    if domain:
        lines.append(f"{domain_label}: {domain}")
    if duration:
        dur_fmt = _format_ts(duration)
        lines.append(f"{duration_label}: {dur_fmt}")
    if summary:
        lines.append(f"{summary_label}: {summary}")
    if topics:
        lines.append(f"{topics_label}: {', '.join(topics[:8])}")
    if keywords:
        kw_str = ", ".join(keywords[:10])
        lines.append(f"Keywords: {kw_str}")
    lines.append("═" * 30)

    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────
# VIDEO-AWARE-4: System prompt with video title/domain embedded
# ─────────────────────────────────────────────────────────────────────

def _build_system_prompt(
        intent: str,
        language_hint: str,
        video_title: str = "",
        video_domain: str = "",
) -> str:
    """
    VIDEO-AWARE-4: Embed video title + domain in the system prompt so the
    LLM is grounded in the specific video from the first token.
    """
    # Context line about which video
    if video_title:
        video_ref = f'the video "{video_title}"'
        if video_domain and video_domain.lower() not in ("other", "unknown", ""):
            video_ref += f" ({video_domain})"
    else:
        video_ref = "a video"

    base = (
        "/nothink\n"
        f"You are an expert analyst who has watched and memorised every second of {video_ref}. "
        "You answer questions the way a human expert who deeply understands this specific content would — "
        "not like a generic search engine.\n"
        "Rules:\n"
        "- Use the VIDEO OVERVIEW to understand the big picture, then use EXCERPTS for specific details\n"
        "- ALWAYS cite exact timestamps [MM:SS] when referencing specific moments\n"
        "- NEVER invent facts not supported by the evidence\n"
        "- Combine the overview + excerpts into one coherent, natural answer\n"
        "- If the question is about the overall topic/theme, rely more on the overview\n"
        "- If the question is specific, cite the relevant excerpts with timestamps\n"
        "- If evidence is insufficient, say clearly what you found and what is missing\n"
    )

    intent_block = {
        "temporal": (
            "Question type: TEMPORAL. Lead with the exact time answer. "
            "Use the earliest relevant timestamp from the evidence, not the chunk start unless the event truly begins there. "
            "Build a clear chronological timeline with [MM:SS] timestamps.\n"
        ),
        "timestamp_lookup": (
            "Question type: TIMESTAMP LOOKUP. The user asked about a specific moment in the video. "
            "Quote the EXACT words spoken or shown at/around that timestamp. "
            "Start with the timestamp [MM:SS], then quote the speaker directly. "
            "Include who is speaking if known. Be precise — do not summarise, quote the actual content.\n"
        ),
        "list": (
            "Question type: LIST. Provide a numbered list. "
            "Each item includes its [MM:SS] timestamp. Merge duplicates.\n"
        ),
        "yes_no": (
            "Question type: YES/NO. CRITICAL: Read EVERY excerpt carefully before answering — "
            "pay attention to emotional language, personal moments, mentions of family, crying, "
            "phone calls, or any indirect references to the topic. "
            "Do NOT answer NO unless you have confirmed the topic is absent from ALL excerpts. "
            "Start with YES, NO, or PARTIALLY. "
            "If ANY excerpt is even loosely related, say PARTIALLY and quote it with [MM:SS]. "
            "Follow with 2-4 evidence bullets with [MM:SS].\n"
        ),
        "summary": (
            "Question type: SUMMARY/OVERVIEW. Give a comprehensive answer about the video's content. "
            "Use the Video Overview section heavily. Mention key topics, themes, and structure.\n"
        ),
        "translate": (
            "Question type: TRANSLATION. The user wants the content translated. "
            "Translate the relevant passages from the video into the target language specified. "
            "Preserve meaning faithfully. Do NOT summarise — translate the actual content.\n"
        ),
        "factual": (
            "Question type: FACTUAL. Give a direct answer (1-2 sentences). "
            "Then supporting evidence with [MM:SS] timestamps.\n"
        ),
    }.get(intent, "Answer directly with [MM:SS] timestamps.\n")

    lang_block = {
        "ar": "RESPOND ENTIRELY IN ARABIC (العربية). Keep timestamps as [MM:SS].\n",
        "fr": "RESPOND ENTIRELY IN FRENCH (Français). Keep timestamps as [MM:SS].\n",
        "en": "Respond in English.\n",
    }.get(language_hint, "Respond in English.\n")

    return base + intent_block + lang_block


def _build_user_prompt(
        question: str,
        compressed_context: str,
        intent: str,
        language_hint: str,
        graph_context: str = "",
        visual_context: str = "",
        video_context_block: str = "",      # VIDEO-AWARE-2
) -> str:
    preamble = {
        "ar": "المقاطع المستخرجة من الفيديو:",
        "fr": "Passages extraits de la vidéo :",
        "en": "Passages from the video:",
    }.get(language_hint, "Passages from the video:")

    # VIDEO-AWARE-2: prepend video overview block
    video_block = ""
    if video_context_block and video_context_block.strip():
        video_block = video_context_block.strip() + "\n\n"

    graph_block = ""
    if graph_context and graph_context.strip():
        gc_label = {
            "ar": "سياق الرسم المعرفي (كيانات / علاقات):",
            "fr": "Contexte du graphe de connaissances (entités / relations) :",
            "en": "Knowledge graph context (entities / relations):",
        }.get(language_hint, "Knowledge graph context (entities / relations):")
        graph_block = f"{gc_label}\n{graph_context.strip()}\n\n"

    visual_block = ""
    if visual_context and visual_context.strip():
        vc_label = {
            "ar": "الأدلة البصرية (تسميات إطارات المفتاح):",
            "fr": "Preuves visuelles (légendes des images clés) :",
            "en": "Visual evidence (keyframe captions):",
        }.get(language_hint, "Visual evidence (keyframe captions):")
        visual_block = (
            f"{vc_label}\n{visual_context.strip()}\n\n"
            "When visual evidence is relevant, cite timestamps in [MM:SS] format.\n\n"
        )

    return (
        f"Question: {question}\n\n"
        f"{video_block}"
        f"{graph_block}"
        f"{visual_block}"
        f"{preamble}\n\n"
        f"{compressed_context}\n\n"
        f"Answer using the Video Overview and Excerpts above. Be specific, cite timestamps [MM:SS].\n"
    )


# ─────────────────────────────────────────────────────────────────────
# ADAPTIVE PARAMETERS
# ─────────────────────────────────────────────────────────────────────

def _get_num_predict(intent: str, num_results: int) -> int:
    base = int(_cfg("ollama_num_predict", DEFAULT_NUM_PREDICT))
    multiplier = {
        "list": 1.5, "temporal": 1.3, "summary": 1.6,
        "factual": 1.0, "yes_no": 1.2, "translate": 1.8, "timestamp_lookup": 1.4,
    }.get(intent, 1.0)
    return max(256, min(1024, int(base * multiplier)))


def _get_temperature(intent: str) -> float:
    configured = float(_cfg("ollama_temperature", DEFAULT_TEMPERATURE))
    targets = {
        "yes_no": 0.0,
        "factual": 0.0,
        "list": 0.05,
        "temporal": 0.05,
        "timestamp_lookup": 0.0,
        "summary": 0.1,
        "translate": 0.05,
    }
    target = targets.get(intent, 0.05)
    return max(0.0, min(0.15, min(configured, target)))


def _get_seed() -> int:
    return int(_cfg("ollama_seed", 42))


# ─────────────────────────────────────────────────────────────────────
# OLLAMA MODEL HANDLING
# ─────────────────────────────────────────────────────────────────────

def _parse_parameter_size_to_billions(value: Any) -> float:
    if not value:
        return 999.0
    s = str(value).strip().lower()
    m = re.search(r"(\d+(?:\.\d+)?)\s*b", s)
    if m:
        return float(m.group(1))
    return 999.0


def _extract_model_family(model_name: str) -> str:
    if not model_name:
        return ""
    return model_name.split(":", 1)[0].strip().lower()


def _list_models() -> List[Dict[str, Any]]:
    base = _get_ollama_base_url()
    url = f"{base}/api/tags"
    try:
        r = requests.get(url, timeout=min(20, _timeout()))
        r.raise_for_status()
        data = r.json()
    except Exception as e:
        logger.warning("Ollama /api/tags failed: %s", e)
        return []
    models = data.get("models", [])
    out: List[Dict[str, Any]] = []
    for m in models:
        if not isinstance(m, dict):
            continue
        full_name = _normalize_text(m.get("name"))
        if not full_name:
            continue
        details = m.get("details") or {}
        parameter_size = details.get("parameter_size")
        size_billions = _parse_parameter_size_to_billions(parameter_size)
        family = _extract_model_family(full_name)
        out.append({"name": full_name, "family": family,
                    "size_billions": size_billions, "parameter_size": parameter_size})
    return out


def _choose_model(preferred_model: Optional[str] = None) -> Optional[str]:
    models = _list_models()
    if not models:
        logger.warning("No Ollama models found!")
        return None
    exact_names = {m["name"]: m for m in models}
    if preferred_model:
        preferred_model = preferred_model.strip()
        if preferred_model in exact_names:
            return preferred_model
        pref_family = _extract_model_family(preferred_model)
        family_matches = [m for m in models if m["family"] == pref_family]
        if family_matches:
            family_matches.sort(key=lambda x: (x["size_billions"], x["name"]))
            return family_matches[0]["name"]
    for candidate in PREFERRED_MODEL_PRIORITY:
        if candidate in exact_names:
            return candidate
    for family in PREFERRED_FAMILIES:
        family_models = [m for m in models if m["family"].startswith(family)]
        if family_models:
            family_models.sort(key=lambda x: (x["size_billions"], x["name"]))
            return family_models[0]["name"]
    models.sort(key=lambda x: (x["size_billions"], x["name"]))
    return models[0]["name"]


# ─────────────────────────────────────────────────────────────────────
# OLLAMA BLOCKING CALL
# ─────────────────────────────────────────────────────────────────────

def _post_json(url: str, payload: Dict[str, Any], timeout_s: int) -> Dict[str, Any]:
    r = requests.post(url, json=payload, timeout=timeout_s)
    r.raise_for_status()
    return r.json()


def _call_ollama_chat(
        model: str,
        system_prompt: str,
        user_prompt: str,
        intent: str,
        num_results: int,
) -> Tuple[Optional[str], Optional[Dict[str, Any]]]:
    base = _get_ollama_base_url()
    url = f"{base}/api/chat"
    num_predict = _get_num_predict(intent, num_results)
    temperature = _get_temperature(intent)
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "stream": False,
        "think": False,
        "options": {
            "temperature": temperature,
            "num_predict": num_predict,
            "top_p": DEFAULT_TOP_P,
            "repeat_penalty": DEFAULT_REPEAT_PENALTY,
            "seed": _get_seed(),
        },
    }
    try:
        started = time.time()
        data = _post_json(url, payload, timeout_s=_timeout())
        elapsed = time.time() - started
        text = ""
        msg = data.get("message")
        if isinstance(msg, dict):
            text = (msg.get("content") or "").strip()
        if not text:
            text = (data.get("response") or "").strip()
        if text:
            logger.info("LLM OK | model=%s | intent=%s | tokens≈%d | %.1fs",
                        model, intent, len(text.split()), elapsed)
            text = _strip_thinking_tags(text)
        return text or None, data
    except requests.Timeout:
        logger.warning("Ollama TIMEOUT after %ds | model=%s", _timeout(), model)
        return None, None
    except requests.HTTPError as e:
        status = getattr(e.response, "status_code", None)
        body = ""
        try:
            body = e.response.text[:500]
        except Exception:
            pass
        logger.warning("Ollama HTTP %s | model=%s | %s", status, model, body)
        return None, None
    except Exception as e:
        logger.warning("Ollama call failed: %s", e)
        return None, None


def _strip_thinking_tags(text: str) -> str:
    """Remove Qwen3/3.5 <think>...</think> blocks."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = re.sub(r"</?think>", "", text)
    return text.strip()


# ─────────────────────────────────────────────────────────────────────
# STREAMING GENERATOR — v6.0 improved
# ─────────────────────────────────────────────────────────────────────

def stream_answer(
        question: str,
        results: List[Any],
        *,
        preferred_model: Optional[str] = None,
        language_hint: Optional[str] = None,
        graph_context: Optional[str] = None,
        visual_context: Optional[str] = None,
        max_items: Optional[int] = None,
        video_metadata: Optional[Dict[str, Any]] = None,   # VIDEO-AWARE-3
) -> Generator[str, None, None]:
    """
    Streaming answer generator.

    v6.0: Accepts video_metadata so the LLM is video-aware.
    STREAM-1: Emits an SSE 'meta' event before the first token.

    SSE format:
        event: meta\\ndata: {"title":"...","intent":"...","language":"..."}\\n\\n
        data: {"token": "<text>", "done": false}\\n\\n
        data: {"token": "", "done": true, "model":"...", "citations":[...]}\\n\\n
    """
    results = results or []
    intent = _detect_intent(question)
    lang = language_hint or _detect_language_hint(question, results)

    # TIMESTAMP LOOKUP: pre-filter results to chunks near the requested time
    if intent == "timestamp_lookup":
        target_ts = _extract_timestamp_seconds(question)
        if target_ts is not None:
            results = _filter_results_by_timestamp(results, target_ts, window=30.0)
            logger.info("stream timestamp_lookup: target=%.1fs, filtered to %d chunks", target_ts, len(results))

    # YES/NO: bump max_items so the model sees more evidence
    if intent == "yes_no" and (max_items is None or max_items < 12):
        max_items = 12

    # STREAM-1: emit metadata preamble immediately
    video_title = (video_metadata or {}).get("title", "") if video_metadata else ""
    yield (
        "event: meta\n"
        "data: " + json.dumps({
            "title": video_title,
            "intent": intent,
            "language": lang,
        }) + "\n\n"
    )

    if not results:
        fb = _extractive_fallback(question, results, intent, lang)
        yield f"data: {json.dumps({'token': fb.answer, 'done': False})}\n\n"
        yield f"data: {json.dumps({'token': '', 'done': True, 'used_fallback': True, 'citations': []})}\n\n"
        return

    configured_model = (
        preferred_model
        or _cfg("ollama_chat_model", None)
        or _cfg("ollama_model", None)
    )
    model_name = _choose_model(configured_model)

    if not model_name:
        fb = _extractive_fallback(question, results, intent, lang)
        yield f"data: {json.dumps({'token': fb.answer, 'done': False})}\n\n"
        yield f"data: {json.dumps({'token': '', 'done': True, 'used_fallback': True, 'citations': []})}\n\n"
        return

    _max_items = max_items if max_items is not None else 8
    compressed_context, citations = _compress_results_for_prompt(results, max_items=_max_items, question=question)

    accumulated: List[str] = []
    if intent == "temporal" and citations:
        lead = {
            "ar": f"الطابع الزمني الأدق: [{citations[0].get('start_ts', '00:00')}].\n",
            "fr": f"Timestamp exact : [{citations[0].get('start_ts', '00:00')}].\n",
            "en": f"Exact timestamp: [{citations[0].get('start_ts', '00:00')}].\n",
        }.get(lang, f"Exact timestamp: [{citations[0].get('start_ts', '00:00')}].\n")
        accumulated.append(lead)
        yield f"data: {json.dumps({'token': lead, 'done': False})}\n\n"

    # VIDEO-AWARE-2 + VIDEO-AWARE-4
    video_domain = (video_metadata or {}).get("domain", "") if video_metadata else ""
    video_context_block = _build_video_context_block(video_metadata, lang)
    system_prompt = _build_system_prompt(intent, lang, video_title, video_domain)
    user_prompt = _build_user_prompt(
        question, compressed_context, intent, lang,
        graph_context=graph_context or "",
        visual_context=visual_context or "",
        video_context_block=video_context_block,
    )

    base = _get_ollama_base_url()
    url = f"{base}/api/chat"
    payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_prompt},
        ],
        "stream": True,
        "think": False,
        "options": {
            "temperature": _get_temperature(intent),
            "num_predict": _get_num_predict(intent, len(results)),
            "top_p": DEFAULT_TOP_P,
            "repeat_penalty": DEFAULT_REPEAT_PENALTY,
            "seed": _get_seed(),
        },
    }

    try:
        with requests.post(url, json=payload, stream=True, timeout=_timeout()) as resp:
            resp.raise_for_status()
            for raw_line in resp.iter_lines():
                if not raw_line:
                    continue
                try:
                    chunk = json.loads(raw_line)
                except json.JSONDecodeError:
                    continue

                msg = chunk.get("message") or {}
                token: str = msg.get("content") or ""

                if "<think>" in token or "</think>" in token:
                    token = re.sub(r"<think>.*?</think>", "", token, flags=re.DOTALL)
                    token = re.sub(r"</?think>", "", token)

                if token:
                    accumulated.append(token)
                    yield f"data: {json.dumps({'token': token, 'done': False})}\n\n"

                if chunk.get("done"):
                    break

        full_answer = "".join(accumulated)
        logger.info("Stream OK | model=%s | intent=%s | chars=%d", model_name, intent, len(full_answer))

        yield (
            "data: " + json.dumps({
                "token": "",
                "done": True,
                "model": model_name,
                "intent": intent,
                "language": lang,
                "citations": citations,
                "used_fallback": False,
            }) + "\n\n"
        )

    except requests.Timeout:
        logger.warning("Stream TIMEOUT | model=%s | partial=%d chars",
                       model_name, sum(len(t) for t in accumulated))
        if accumulated:
            yield (
                "data: " + json.dumps({
                    "token": "",
                    "done": True,
                    "error": "timeout_partial",
                    "model": model_name,
                    "citations": citations,
                    "used_fallback": False,
                }) + "\n\n"
            )
        else:
            fb = _extractive_fallback(question, results, intent, lang)
            yield f"data: {json.dumps({'token': fb.answer, 'done': False})}\n\n"
            yield (
                "data: " + json.dumps({
                    "token": "",
                    "done": True,
                    "used_fallback": True,
                    "citations": citations,
                }) + "\n\n"
            )

    except Exception as exc:
        logger.error("Stream failed: %s", exc)
        if accumulated:
            yield (
                "data: " + json.dumps({
                    "token": "",
                    "done": True,
                    "error": str(exc),
                    "model": model_name,
                    "citations": citations,
                }) + "\n\n"
            )
        else:
            fb = _extractive_fallback(question, results, intent, lang)
            yield f"data: {json.dumps({'token': fb.answer, 'done': False})}\n\n"
            yield (
                "data: " + json.dumps({
                    "token": "",
                    "done": True,
                    "used_fallback": True,
                    "citations": citations,
                }) + "\n\n"
            )


# ─────────────────────────────────────────────────────────────────────
# QUALITY VALIDATION
# ─────────────────────────────────────────────────────────────────────

def _validate_answer_quality(
        answer: str,
        citations: List[Dict[str, Any]],
        intent: str,
) -> bool:
    if not answer or len(answer.strip()) < 20:
        return False
    if citations and len(citations) >= 2:
        refusal_phrases = [
            "no relevant information", "i cannot find",
            "i don't have enough", "the evidence does not contain",
            "aucune information pertinente", "لم أجد",
        ]
        if any(p in answer.lower() for p in refusal_phrases):
            return False
    return True


# ─────────────────────────────────────────────────────────────────────
# POST-PROCESSING
# ─────────────────────────────────────────────────────────────────────

def _postprocess_answer(
        answer: str,
        citations: List[Dict[str, Any]],
        intent: str,
        language_hint: str,
) -> str:
    text = answer.strip()
    if citations and intent == "temporal":
        primary_ts = citations[0].get("start_ts")
        if primary_ts:
            text = _inject_primary_timestamp(text, primary_ts, language_hint)
    if re.search(r"\d{1,2}:\d{2}", text):
        return text
    if not citations:
        return text
    header = {
        "ar": "\n\n📍 المراجع الزمنية:",
        "fr": "\n\n📍 Références temporelles :",
        "en": "\n\n📍 Timestamps:",
    }.get(language_hint, "\n\n📍 Timestamps:")
    tail = [header]
    for c in citations[:4]:
        txt = (c.get("text") or "").strip()
        if len(txt) > 200:
            txt = txt[:197] + "..."
        tail.append(f"• [{c['start_ts']} → {c['end_ts']}] {txt}")
        for kp in (c.get("key_points") or [])[:2]:
            tail.append(f"  ‣ {kp}")
    return text + "\n".join(tail)


# ─────────────────────────────────────────────────────────────────────
# EXTRACTIVE FALLBACK
# ─────────────────────────────────────────────────────────────────────

def _extractive_fallback(
        question: str,
        results: List[Any],
        intent: str,
        language_hint: str,
) -> LLMAnswer:
    _, citations = _compress_results_for_prompt(results, max_items=8, question=question)
    if not citations:
        no_result_msg = {
            "ar": "لم أجد أي مقاطع ذات صلة بسؤالك في هذا الفيديو.",
            "fr": "Je n'ai trouvé aucun passage pertinent à votre question dans cette vidéo.",
            "en": "I couldn't find any relevant passages for your question in this video.",
        }.get(language_hint, "I couldn't find any relevant passages for your question in this video.")
        return LLMAnswer(
            answer=no_result_msg, model=None, used_fallback=True,
            citations=[], intent=intent, language_hint=language_hint, raw=None,
        )
    lines = []
    headers = {
        ("temporal", "ar"): "⏱️ المقاطع الأكثر صلة بالتوقيت:",
        ("temporal", "fr"): "⏱️ Passages les plus pertinents (chronologie) :",
        ("temporal", "en"): "⏱️ Most relevant moments (chronological):",
        ("list", "ar"): "📋 العناصر المستخرجة من الفيديو:",
        ("list", "fr"): "📋 Éléments trouvés dans la vidéo :",
        ("list", "en"): "📋 Items found in the video:",
        ("yes_no", "ar"): "🔍 الأدلة المتوفرة:",
        ("yes_no", "fr"): "🔍 Preuves disponibles :",
        ("yes_no", "en"): "🔍 Available evidence:",
        ("factual", "ar"): "🎯 أقوى الأدلة من الفيديو:",
        ("factual", "fr"): "🎯 Preuves les plus pertinentes :",
        ("factual", "en"): "🎯 Strongest evidence from the video:",
        ("summary", "ar"): "📝 ملخص المحتوى:",
        ("summary", "fr"): "📝 Résumé du contenu :",
        ("summary", "en"): "📝 Content summary:",
        ("translate", "ar"): "🌐 ترجمة المقاطع:",
        ("translate", "fr"): "🌐 Traduction des passages :",
        ("translate", "en"): "🌐 Translated passages:",
        ("timestamp_lookup", "ar"): "🕐 المحتوى عند هذا التوقيت:",
        ("timestamp_lookup", "fr"): "🕐 Contenu à ce moment :",
        ("timestamp_lookup", "en"): "🕐 Content at that timestamp:",
    }
    header = headers.get(
        (intent, language_hint),
        headers.get(("factual", language_hint), "🎯 Strongest evidence:")
    )
    lines.append(header)
    lines.append("")
    for i, c in enumerate(citations[:8], start=1):
        txt = (c.get("text") or "").strip()
        if len(txt) > 300:
            txt = txt[:297] + "..."
        speaker = c.get("speaker") or ""
        speaker_prefix = ""
        if speaker and speaker not in ("unknown", "SPEAKER_00", ""):
            speaker_prefix = f" ({speaker})"
        score_pct = f"{c.get('score', 0):.0%}"
        lines.append(
            f"**{i}.** [{c['start_ts']} → {c['end_ts']}]{speaker_prefix} "
            f"(relevance: {score_pct})"
        )
        lines.append(f"   {txt}")
        for kp in (c.get("key_points") or [])[:3]:
            lines.append(f"   • {kp}")
        lines.append("")
    return LLMAnswer(
        answer="\n".join(lines), model=None, used_fallback=True,
        citations=citations, intent=intent, language_hint=language_hint, raw=None,
    )


# ═════════════════════════════════════════════════════════════════════
# PUBLIC API
# ═════════════════════════════════════════════════════════════════════

def synthesize_answer(
        question: str,
        results: List[Any],
        *,
        preferred_model: Optional[str] = None,
        video_id: Optional[str] = None,
        language_hint: Optional[str] = None,
        graph_context: Optional[str] = None,
        visual_context: Optional[str] = None,
        num_predict: Optional[int] = None,
        temperature: Optional[float] = None,
        max_items: Optional[int] = None,
        video_metadata: Optional[Dict[str, Any]] = None,   # VIDEO-AWARE-1
        **_extra: Any,
) -> LLMAnswer:
    """
    Blocking answer synthesis.
    VIDEO-AWARE-1: accepts video_metadata for full video context injection.
    """
    results = results or []
    intent = _detect_intent(question)
    lang = language_hint or _detect_language_hint(question, results)

    # TIMESTAMP LOOKUP: pre-filter results to chunks near the requested time
    if intent == "timestamp_lookup":
        target_ts = _extract_timestamp_seconds(question)
        if target_ts is not None:
            results = _filter_results_by_timestamp(results, target_ts, window=30.0)
            logger.info("timestamp_lookup: target=%.1fs, filtered to %d chunks", target_ts, len(results))

    # YES/NO: expand max_items so the model sees more evidence before deciding
    if intent == "yes_no" and (max_items is None or max_items < 12):
        max_items = 12

    if not results:
        return _extractive_fallback(question, results, intent, lang)

    configured_model = (
        preferred_model
        or _cfg("ollama_chat_model", None)
        or _cfg("ollama_model", None)
    )
    model_name = _choose_model(configured_model)
    if not model_name:
        return _extractive_fallback(question, results, intent, lang)

    _max_items = max_items if max_items is not None else 8

    # VIDEO-AWARE-1: build context block from metadata
    video_title = (video_metadata or {}).get("title", "") if video_metadata else ""
    video_domain = (video_metadata or {}).get("domain", "") if video_metadata else ""
    video_context_block = _build_video_context_block(video_metadata, lang)

    compressed_context, citations = _compress_results_for_prompt(results, max_items=_max_items, question=question)
    system_prompt = _build_system_prompt(intent, lang, video_title, video_domain)
    user_prompt = _build_user_prompt(
        question, compressed_context, intent, lang,
        graph_context=graph_context or "",
        visual_context=visual_context or "",
        video_context_block=video_context_block,
    )
    answer_text, raw = _call_ollama_chat(
        model=model_name, system_prompt=system_prompt, user_prompt=user_prompt,
        intent=intent, num_results=len(results),
    )
    if answer_text:
        final = _postprocess_answer(answer_text, citations, intent, lang)
        return LLMAnswer(
            answer=final, model=model_name, used_fallback=False,
            citations=citations, intent=intent, language_hint=lang, raw=raw,
        )
    return _extractive_fallback(question, results, intent, lang)


def answer_question(
        question: str,
        search_results: List[Any],
        preferred_model: Optional[str] = None,
        video_id: Optional[str] = None,
        language_hint: Optional[str] = None,
        video_metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Backward-compatible wrapper returning a dict."""
    out = synthesize_answer(
        question=question, results=search_results,
        preferred_model=preferred_model, video_id=video_id,
        language_hint=language_hint,
        video_metadata=video_metadata,
    )
    return {
        "answer": out.answer,
        "model": out.model,
        "used_fallback": out.used_fallback,
        "intent": out.intent,
        "language_hint": out.language_hint,
        "citations": out.citations,
    }


# ═════════════════════════════════════════════════════════════════════
# VLM-3: Build visual_context strings
# ═════════════════════════════════════════════════════════════════════

def build_visual_context(
        vision_results: List[Dict[str, Any]],
        *,
        max_items: int = 5,
        max_chars_per_item: int = 240,
) -> str:
    if not vision_results:
        return ""
    def mmss(t: float) -> str:
        t = max(0.0, float(t))
        m, s = divmod(int(round(t)), 60)
        return f"{m:02d}:{s:02d}"
    lines = []
    for i, r in enumerate(vision_results[:max_items], 1):
        ts = mmss(r.get("timestamp", 0.0))
        cap = (r.get("caption") or r.get("short_caption") or r.get("ocr_text") or "").strip()
        if len(cap) > max_chars_per_item:
            cap = cap[:max_chars_per_item - 1] + "…"
        tags = r.get("tags") or []
        tag_s = (" #" + " #".join(tags[:5])) if tags else ""
        score = r.get("score")
        score_s = f" (score={score:.2f})" if isinstance(score, (int, float)) else ""
        lines.append(f"[{i}] [{ts}]{score_s} {cap}{tag_s}")
    return "\n".join(lines)


# ═══════════════════════════════════════════════════════════════════════
# Lightweight chat helpers for GraphRAG
# ═══════════════════════════════════════════════════════════════════════

def chat_plain(
        prompt: str,
        *,
        system: Optional[str] = None,
        model: Optional[str] = None,
        num_predict: int = 256,
        temperature: float = 0.2,
        timeout: Optional[int] = None,
) -> str:
    """Minimal one-shot text completion via Ollama /api/chat."""
    try:
        import requests as _rq
    except Exception:
        return ""
    chosen = model or _choose_model(_cfg("ollama_chat_model", None))
    if not chosen:
        return ""
    base = _get_ollama_base_url().rstrip("/")
    payload = {
        "model": chosen,
        "messages": (
            ([{"role": "system", "content": system}] if system else [])
            + [{"role": "user", "content": prompt}]
        ),
        "stream": False,
        "think": False,
        "options": {"temperature": float(temperature), "num_predict": int(num_predict), "top_p": 0.9, "seed": _get_seed()},
    }
    try:
        resp = _rq.post(f"{base}/api/chat", json=payload, timeout=int(timeout or _timeout()))
        if resp.status_code != 200:
            return ""
        data = resp.json() or {}
        text = (
            (data.get("message", {}) or {}).get("content")
            or data.get("response") or ""
        )
        return _strip_thinking_tags(text or "").strip()
    except Exception as exc:
        logger.warning("chat_plain failed: %s", exc)
        return ""


def chat_json(
        prompt: str,
        *,
        system: Optional[str] = None,
        model: Optional[str] = None,
        num_predict: int = 512,
        temperature: float = 0.1,
        timeout: Optional[int] = None,
) -> Optional[Dict[str, Any]]:
    """Strict-JSON completion via Ollama /api/generate (format='json')."""
    try:
        import requests as _rq
        import json as _json
    except Exception:
        return None
    chosen = model or _choose_model(_cfg("ollama_chat_model", None))
    if not chosen:
        return None
    base = _get_ollama_base_url().rstrip("/")
    full_prompt = (system + "\n\n" + prompt) if system else prompt
    payload = {
        "model": chosen,
        "prompt": full_prompt,
        "stream": False,
        "format": "json",
        "think": False,
        "options": {"temperature": float(temperature), "num_predict": int(num_predict), "top_p": 0.9, "seed": _get_seed()},
    }
    try:
        resp = _rq.post(f"{base}/api/generate", json=payload, timeout=int(timeout or _timeout()))
        if resp.status_code != 200:
            return None
        raw = (resp.json() or {}).get("response", "").strip()
        if not raw:
            return None
        try:
            return _json.loads(raw)
        except Exception:
            import re as _re
            m = _re.search(r"\{[\s\S]*\}", raw)
            if m:
                try:
                    return _json.loads(m.group(0))
                except Exception:
                    return None
            return None
    except Exception as exc:
        logger.warning("chat_json failed: %s", exc)
        return None
