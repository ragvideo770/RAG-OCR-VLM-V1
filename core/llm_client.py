# core/llm_client.py  — v7.0 (MULTI-TIMESTAMP + CONVERSATION HISTORY + CONFIDENCE SCORING)
# ═══════════════════════════════════════════════════════════════════════
#
#  v7.0 NEW FIXES:
#
#    MULTI-TS-1     _extract_timestamp_seconds() replaced by
#                   _extract_all_timestamps() which returns a LIST of
#                   all timestamps found in the question (not just the
#                   first). Enables answers to multi-part questions like
#                   "what happened at 2:00 and 5:30?".
#
#    MULTI-TS-2     synthesize_answer() and stream_answer() now merge
#                   results from ALL requested timestamps, deduplicated,
#                   then sorted chronologically before sending to the LLM.
#
#    MULTI-TS-3     _build_user_prompt() coverage_note lists ALL
#                   requested timestamps so the LLM knows exactly which
#                   moments to address.
#
#    CONV-1         ConversationTurn dataclass — holds one Q&A pair with
#                   optional intent + language metadata.
#
#    CONV-2         synthesize_answer() and stream_answer() accept an
#                   optional conversation_history: List[ConversationTurn].
#                   The last N turns (default 3) are injected into the
#                   Ollama messages list as real assistant/user turns so
#                   the LLM can resolve pronouns and follow-up references.
#
#    CONV-3         _build_history_messages() helper — formats history
#                   into Ollama message dicts, capped at max_turns to
#                   stay within the context window.
#
#    CONF-1         _confidence_score() — computes a 0-1 score from
#                   the top citation's relevance and how many citations
#                   were found. Low score → uncertain answer.
#
#    CONF-2         _postprocess_answer() now appends a natural-language
#                   uncertainty disclaimer when confidence < LOW_CONF_THRESHOLD
#                   (0.35). The LLM answer is kept but the user is told
#                   it may not be accurate.
#
#    CONF-3         _extractive_fallback() also carries a confidence score
#                   so the UI can decide whether to show a "low confidence"
#                   badge even on fallback answers.
#
#  v6.0 improvements kept (VIDEO-AWARE-1..5, STREAM-1)
#  Previous fixes kept: BUG-5, FIX-1..4, and all 9 fixes from v6.1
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
DEFAULT_NUM_PREDICT = 384          # v6.0: 384 → 512 → back to 384: tighter budget = faster generation
DEFAULT_TEMPERATURE = 0.3
DEFAULT_TOP_P = 0.85
DEFAULT_REPEAT_PENALTY = 1.05  # lower = more natural sentence flow

PREFERRED_MODEL_PRIORITY = [
     "qwen3.5:2b", "qwen3:4b", "qwen3:8b", "qwen3:1.7b",
    "qwen2.5:7b", "qwen2.5:3b", "qwen2.5:1.5b",
    "mistral:7b", "llama3.1:8b", "llama3.2:3b", "phi3:3.8b", "gemma2:2b",
]

PREFERRED_FAMILIES = [
    "qwen3.5", "qwen3", "qwen2.5", "qwen",
    "mistral", "llama3", "phi", "gemma",
]

# ── Arabic ordinal → seconds map (used by timestamp detection) ──────
_AR_ORDINAL_TO_SEC: Dict[str, float] = {
    "الأولى": 60, "الأول": 60,
    "الثانية": 120, "الثاني": 120,
    "الثالثة": 180, "الثالث": 180,
    "الرابعة": 240, "الرابع": 240,
    "الخامسة": 300, "الخامس": 300,
    "السادسة": 360, "السادس": 360,
    "السابعة": 420, "السابع": 420,
    "الثامنة": 480, "الثامن": 480,
    "التاسعة": 540, "التاسع": 540,
    "العاشرة": 600, "العاشر": 600,
}
# Regex for "في الدقيقة الثانية" / "عند الدقيقة 3" / "بعد الدقيقة الخامسة"
_AR_ORDINAL_TS_RE = re.compile(
    r"(دقيقة|دقائق)\s*"
    r"(الأولى|الثانية|الثالثة|الرابعة|الخامسة|السادسة|السابعة|الثامنة|التاسعة|العاشرة"
    r"|الأول|الثاني|الثالث|الرابع|الخامس|السادس|السابع|الثامن|التاسع|العاشر"
    r"|\d+)",
    re.IGNORECASE,
)

def _ar_ordinal_to_seconds(question: str) -> Optional[float]:
    """Convert Arabic ordinal minute reference to seconds, or None."""
    m = _AR_ORDINAL_TS_RE.search(question)
    if not m:
        return None
    val = m.group(2).strip()
    if val.isdigit():
        return float(val) * 60
    return _AR_ORDINAL_TO_SEC.get(val)


# ─────────────────────────────────────────────────────────────────────
# INTENT PATTERNS  (ordered from most-specific to least-specific)
# Each pattern is tested in _detect_intent; first match wins.
# ─────────────────────────────────────────────────────────────────────

# TRANSLATE — always highest priority after timestamp
TRANSLATE_PATTERNS = [
    r"\btranslat\b", r"\btraduction\b", r"\bترجم\b", r"\bترجمة\b",
    r"\bin arabic\b", r"\bin french\b", r"\bin english\b",
    r"\ben arabe\b", r"\ben français\b", r"\ben anglais\b",
    r"\bبالعربية\b", r"\bبالفرنسية\b", r"\bبالإنجليزية\b",
]

# SPEAKER — who/how-many people speak; must beat LIST (كم) and FACTUAL (من)
SPEAKER_PATTERNS = [
    # English — "how many speakers/people/voices [are there/in this/...]"
    r"\bhow many (speaker\w*|person\w*|people|voice\w*|character\w*)\b",
    r"\bnumber of (speaker\w*|person\w*|people|voice\w*)\b",
    r"\bcount.*speaker\w*\b",
    r"\bwho (is|are) (speak\w*|talking|saying|the speaker|the voice)\b",
    r"\bwho (speak|talk|narrat|present)\w*\b",
    r"\bwho is speaking\b",
    r"\bhow many people (speak|talk|are speaking)\b",
    # French
    r"\bcombien.*interlocuteur\b", r"\bcombien.*personne\b",
    r"\bqui parle\b", r"\bqui est.*voix\b",
    # Arabic — count
    r"كم\s*(من\s*)?(متحدث|متحدثون|متحدثين|شخص|أشخاص|صوت|أصوات)",
    r"عدد\s*(المتحدثين|الأشخاص|الأصوات|المتكلمين)",
    r"كم\s*(شخص|متحدث|صوت)\b",
    # Arabic — who is speaking
    r"من\s+(يتحدث|يتكلم|يتحدثون|المتحدث|المتحدثون)",
    r"من\s+هم\s+(الأشخاص|المتحدثون|المتكلمون)",
    r"(المتحدث|المتحدثون|الأشخاص)\s+في\s+الفيديو",
]

# VISUAL — answered from frames, not speech
VISUAL_PATTERNS = [
    r"\bwear\b", r"\bwearing\b", r"\bwore\b", r"\boutfit\b",
    r"\bdress\b", r"\bdressed\b", r"\bclothes\b", r"\bclothing\b",
    r"\bshirt\b", r"\bjacket\b", r"\bsuit\b", r"\bcostume\b",
    r"\bappear\b", r"\bappearance\b", r"\blooks? like\b",
    r"\bhair\b", r"\bglasses\b", r"\bbeard\b",
    r"\bcolor\b", r"\bcolou?r\b",
    r"\bred\b.*\b(dress|shirt|outfit|jacket|clothes)\b",
    r"\b(dress|shirt|outfit|jacket|clothes)\b.*\bred\b",
    # Arabic visual
    r"\bملابس\b", r"\bيلبس\b", r"\bيرتدي\b", r"\bمظهر\b",
    r"\bشكل\b.*\b(الشخص|المتحدث)\b",
]

# YES/NO — questions that start with yes/no auxiliaries
YES_NO_PATTERNS = [
    r"^did\b", r"^does\b", r"^do\b", r"^is\b", r"^are\b",
    r"^was\b", r"^were\b", r"^can\b", r"^could\b", r"^will\b",
    r"^has\b", r"^have\b",
    r"^est-ce que\b", r"^est-il\b",
    r"^هل\b",
]

# SUMMARY — what is the video about / overview
SUMMARY_PATTERNS = [
    # English
    r"\bsummar",           # matches: summary, summarize, summarise, summarization
    r"\boverall\b", r"\bmain (point|topic|idea|theme)\b",
    r"\btopic\b", r"\btheme\b", r"\bexplain\b", r"\bdescribe\b",
    r"\bwhat (is|does|did).{0,25}(video|talk|cover|about)\b",
    r"\btell me about\b", r"\bgive.*overview\b",
    # French
    r"\bde quoi\b", r"\bsujet\b", r"\brésume\b", r"\bparle\b",
    r"\bde quoi.*vidéo\b",
    # Arabic — what is the video about
    r"(عن\s+ماذا|ماذا\s+يتناول|بماذا\s+يتحدث|ما\s+الذي\s+يدور|يدور\s+حوله)",
    r"ما\s+(موضوع|محتوى|مضمون)\s*(ال)?فيديو",
    r"(اشرح|صف|لخّص|لخص)\s*(ما|محتوى|الفيديو)",
    r"ما\s+هو\s+الفيديو\b",
    r"\bيتحدث\s+عن\b",
    r"\bما\s+موضوع\b",
    r"\bما\s+هو\b",
]

# TEMPORAL — when did something happen
TEMPORAL_PATTERNS = [
    r"\bwhen\b", r"\bwhat time\b", r"\bhow long\b",
    r"\bbefore\b", r"\bafter\b",
    r"\bfirst\b", r"\blast\b", r"\bduring\b",
    r"\bminute\b", r"\btimestamp\b", r"\bhour\b",
    r"\bmoment\b", r"\bbeginning\b", r"\bsequence\b",
    r"\bquand\b", r"\bà quel moment\b", r"\bdébut\b", r"\bfin\b",
    r"\bavant\b", r"\baprès\b", r"\bpremier\b", r"\bdernier\b",
    r"\bpendant\b", r"\bcombien de temps\b", r"\bdurant\b",
    r"\bمتى\b", r"\bقبل\b", r"\bبعد\b",
    r"\bأول\b", r"\bآخر\b", r"\bبداية\b", r"\bنهاية\b",
    r"\bخلال\b", r"\bمدة\b", r"\bوقت\b",
    # Arabic ordinal minute references trigger temporal (will be refined to timestamp_lookup)
    r"(دقيقة|دقائق)\s*(الأولى|الثانية|الثالثة|الرابعة|الخامسة|السادسة|السابعة|الثامنة|التاسعة|العاشرة|الأول|الثاني|الثالث|الرابع|الخامس|السادس|السابع|الثامن|التاسع|العاشر|\d+)",
]

# LIST — enumerate / how many (non-speaker)
LIST_PATTERNS = [
    r"\blist\b", r"\ball\b", r"\bwhich\b", r"\bwhat are\b",
    r"\benumerate\b", r"\bgive me (all|a list)\b",
    r"\bhow many\b", r"\bevery\b", r"\beach\b",
    r"\bliste\b", r"\btous\b", r"\btoutes\b", r"\bquels\b",
    r"\bquelles\b", r"\bénumère\b", r"\bcombien\b", r"\bchaque\b",
    r"\bاذكر\b", r"\bما هي\b", r"\bجميع\b",
    r"\bكم\b", r"\bعدد\b",
]

# FACTUAL — catch-all for specific question words
FACTUAL_PATTERNS = [
    r"\bdid\b", r"\bdoes\b", r"\bis\b", r"\bwas\b", r"\bwere\b",
    r"\bwhat\b", r"\bwho\b", r"\bwhy\b", r"\bhow\b",
    r"\best-ce que\b", r"\bqui\b", r"\bquoi\b", r"\bpourquoi\b",
    r"\bcomment\b", r"\bهل\b", r"\bما\b", r"\bلماذا\b", r"\bكيف\b",
    r"\bمن\b", r"\bماذا\b", r"\bأين\b",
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
    confidence: float = 1.0          # CONF-1: 0.0–1.0 answer confidence score


# CONV-1: Represents one prior Q&A turn for conversation history
@dataclass
class ConversationTurn:
    question: str
    answer: str
    intent: str = "factual"
    language_hint: str = "en"


# CONF-1: Answers below this threshold get an uncertainty disclaimer appended
LOW_CONF_THRESHOLD = 0.22   # was 0.35 — lower to avoid false positives on paraphrased questions


# ─────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────


def _clean_visual_text_for_llm(raw):
    """Strip raw JSON/dict/metadata leakage from visual frame text before feeding to LLM."""
    import re as _re2
    if not raw:
        return raw
    s = raw.strip()
    has_text_key = ("'text'" in s) or '"text"' in s
    if s.startswith(("{", "[")) or has_text_key:
        m = _re2.search(r"""['"](text)['"]\s*:\s*['"]([^'\"]{4,})['"]""", s)
        if m:
            return m.group(2).strip()
        m = _re2.search(r"""\btext\b\s*:\s*(.+?)(?:\s+\w+\s*[:{]|$)""", s, _re2.IGNORECASE)
        if m:
            cand = m.group(1).strip().strip("'\"")
            if len(cand) > 4:
                return cand
        return ""
    s = _re2.sub(r"\s*\{[^}]{0,200}\}\s*$", "", s).strip()
    s = _re2.sub(r"\s+(authority|confidence|language|score|confidence_level)\s*:\s*\S+.*$",
                 "", s, flags=_re2.IGNORECASE).strip()
    return s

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

def _extract_all_timestamps(question: str) -> List[float]:
    """
    MULTI-TS-1: Extract ALL timestamps from a question as a sorted list of seconds.
    Handles questions like "what happened at 2:00 and at 5:30?" → [120.0, 330.0]
    Returns empty list if none found.
    """
    q = question.strip()
    found: List[float] = []
    seen_positions: List[Tuple[int, int]] = []   # track match spans to avoid double-counting

    for pat in _TS_PATTERNS:
        for m in re.finditer(pat, q, re.IGNORECASE):
            # Skip if this span overlaps one we already captured
            start_pos, end_pos = m.span()
            overlap = any(
                not (end_pos <= s or start_pos >= e)
                for s, e in seen_positions
            )
            if overlap:
                continue
            raw = m.group(1).strip()
            seconds: Optional[float] = None
            if ":" in raw:
                parts = raw.split(":")
                try:
                    parts_int = [int(p) for p in parts]
                    if len(parts_int) == 2:
                        seconds = float(parts_int[0] * 60 + parts_int[1])
                    elif len(parts_int) == 3:
                        seconds = float(parts_int[0] * 3600 + parts_int[1] * 60 + parts_int[2])
                except ValueError:
                    pass
            else:
                try:
                    val = float(raw)
                    if re.search(r"min(?:ute)?s?", pat, re.IGNORECASE):
                        seconds = val * 60.0
                    else:
                        seconds = val
                except ValueError:
                    pass
            if seconds is not None:
                found.append(seconds)
                seen_positions.append((start_pos, end_pos))

    # Deduplicate and sort
    unique = sorted(set(found))

    # Also check for Arabic ordinal minute references (e.g. "الدقيقة الثانية")
    ar_sec = _ar_ordinal_to_seconds(question)
    if ar_sec is not None and ar_sec not in unique:
        unique = sorted(unique + [ar_sec])

    return unique


def _extract_timestamp_seconds(question: str) -> Optional[float]:
    """
    Backward-compatible single-timestamp extractor.
    Returns the FIRST timestamp found, or None.
    """
    ts_list = _extract_all_timestamps(question)
    return ts_list[0] if ts_list else None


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
    """
    Classify the question into one of:
      timestamp_lookup | translate | speaker | visual | yes_no |
      summary | temporal | list | factual

    Priority (highest → lowest):
      1. timestamp_lookup  — explicit MM:SS or Arabic ordinal minute
      2. translate         — translation request
      3. speaker           — who/how-many speaks
      4. visual            — appearance/clothing/color
      5. yes_no            — starts with yes/no auxiliary
      6. summary           — what is the video about
      7. temporal          — when did something happen
      8. list              — enumerate / how many (non-speaker)
      9. factual           — catch-all
    """
    q = question.strip()
    ql = q.lower()

    # 1. Explicit timestamp (MM:SS / HH:MM:SS) or Arabic ordinal minute
    if _extract_timestamp_seconds(question) is not None:
        return "timestamp_lookup"
    if _ar_ordinal_to_seconds(question) is not None:
        return "timestamp_lookup"

    # 2. Translation
    for p in TRANSLATE_PATTERNS:
        if re.search(p, ql):
            return "translate"

    # 3. Speaker identity / count — before list (كم) and factual (من)
    for p in SPEAKER_PATTERNS:
        if re.search(p, q):          # use original case for Arabic
            return "speaker"

    # 4. Visual appearance
    for p in VISUAL_PATTERNS:
        if re.search(p, ql):
            return "visual"

    # 5. Yes/No — anchored at start of question
    for p in YES_NO_PATTERNS:
        if re.search(p, ql):
            return "yes_no"

    # 6. Summary — what is the video about
    for p in SUMMARY_PATTERNS:
        if re.search(p, q):          # use original case for Arabic
            return "summary"

    # 7. Temporal — when / at what point
    for p in TEMPORAL_PATTERNS:
        if re.search(p, q):
            return "temporal"

    # 8. List — enumerate
    for p in LIST_PATTERNS:
        if re.search(p, q):
            return "list"

    # 9. Factual — catch-all
    for p in FACTUAL_PATTERNS:
        if re.search(p, ql):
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
    if question and chunk_type == "speech" and _detect_intent(question) in ("temporal", "timestamp_lookup"):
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



# ─────────────────────────────────────────────────────────────────────
# NOISE FILTER: drop ads, sponsors, intros before they reach the LLM
# ─────────────────────────────────────────────────────────────────────

_NOISE_PATTERNS = [
    # Channel intros / outros only — these are never content
    r"don't forget to (like|subscribe|hit the bell)",
    r"subscribe (to|for)",
    r"hit the (like|bell|subscribe)",
    r"smash (the )?like",
    r"see you (in the next|next time|tomorrow)",
    r"thanks? for watching",
    r"thanks? for tuning in",
]

# Patterns that signal the chunk IS the content the user may be asking about.
# If the question overlaps with these, we must NOT filter the chunk — the user
# is specifically asking about the guide / sponsored segment.
_CONTENT_QUESTION_SIGNALS = re.compile(
    r"(guide|cash|money|earn|income|monetize|monetise|agent skill|ai skill|"
    r"roi|value.based|pricing|automation|sponsor|ad\b|advertis)",
    re.IGNORECASE,
)

_NOISE_RE = re.compile(
    "|".join(_NOISE_PATTERNS),
    re.IGNORECASE,
)

# Patterns that make a chunk noise ONLY when the question is not about them
_SOFT_NOISE_PATTERNS = re.compile(
    r"(cold hard cash|make money|monetize|turn .{0,30} into (cash|money|income)|"
    r"earn .{0,30} per (month|week|day)|income stream|"
    r"this video is sponsored|sponsored by|brought to you by|"
    r"use code .{2,20} for|discount code|promo code|affiliate link|"
    r"link in (the )?description|link in (the )?bio|"
    r"hubspot|skillshare|squarespace|nord ?vpn|expressvpn|betterhelp|"
    r"curiosity ?stream|brilliant\.org|"
    r"(this|the) guide (is|covers|shows|lays out)|"
    r"lays out (five|5|four|4|three|3|six|6) (real )?paths|"
    r"five real paths|the title undersells|tactical(ly)?|"
    r"welcome to (my channel|the channel|silicon valley|this podcast|our podcast)|"
    r"hello[,\s]+ everyone[,\s]+(welcome|today))",
    re.IGNORECASE,
)

def _is_noise_chunk(result: Any, question: Optional[str] = None) -> bool:
    """Return True if this chunk is noise (channel intro/outro/ad) that the user
    is NOT asking about.

    Hard noise (like/subscribe CTAs) is always filtered.
    Soft noise (sponsor segments, money guides) is filtered ONLY when the
    question does not signal the user is asking about that content.
    """
    text = (_result_text(result) or "").strip()
    if not text:
        return False
    # Always drop hard noise (like/subscribe CTAs — never relevant)
    if _NOISE_RE.search(text):
        return True
    # Soft noise: only drop if the question is NOT asking about it
    if _SOFT_NOISE_PATTERNS.search(text):
        q = (question or "").strip()
        if q and _CONTENT_QUESTION_SIGNALS.search(q):
            # The user IS asking about this segment — keep it
            return False
        return True
    return False

def _proximity_boosted_score(result: Any, target_seconds: float) -> float:
    """
    PROX-1: Blend relevance score with a proximity bonus so chunks
    physically close to the requested timestamp always outrank distant
    chunks — even if the distant chunk has better keyword overlap.

    Formula:
        final = relevance * RELEVANCE_WEIGHT + proximity * PROXIMITY_WEIGHT

    proximity = 1.0 when the chunk contains the exact second,
                decays to 0.0 at PROXIMITY_HALF_LIFE seconds away.
    """
    RELEVANCE_WEIGHT  = 0.20
    PROXIMITY_WEIGHT  = 0.80
    PROXIMITY_HALF_LIFE = 10.0   # seconds at which proximity bonus = 0.5 (was 20 s)

    relevance = _normalize_relevance_score(result)

    start = _safe_float(_get(result, "start_time") or _get(result, "start"), 0.0)
    end   = _safe_float(_get(result, "end_time")   or _get(result, "end"),   start + 30.0)

    # Distance = 0 if target falls inside the chunk, else gap to nearest edge
    if start <= target_seconds <= end:
        distance = 0.0
    else:
        distance = min(abs(target_seconds - start), abs(target_seconds - end))

    proximity = 1.0 / (1.0 + distance / PROXIMITY_HALF_LIFE)

    return relevance * RELEVANCE_WEIGHT + proximity * PROXIMITY_WEIGHT


def _select_results_for_prompt(
        results: List[Any],
        *,
        question: Optional[str] = None,
        max_items: Optional[int] = None,
) -> List[Any]:
    if not results:
        return []

    intent = _detect_intent(question or "")

    # PROX-1: For timestamp_lookup, extract ALL requested timestamps
    # and pre-filter + re-rank using proximity-boosted scores.
    all_target_ts = _extract_all_timestamps(question or "") if intent == "timestamp_lookup" else []

    if intent == "timestamp_lookup" and all_target_ts:
        # Window filter: keep only chunks within 20 s of ANY requested timestamp.
        # Tight window = only what was actually said at that moment, not nearby topics.
        # We try 20 s first; if empty (sparse transcript), we widen to 45 s as fallback.
        windowed: List[Any] = []
        seen_ids: set = set()
        for window_size in (20.0, 45.0):
            for ts in all_target_ts:
                for r in _filter_results_by_timestamp(results, ts, window=window_size):
                    cid = _get(r, "chunk_id") or id(r)
                    if cid not in seen_ids:
                        seen_ids.add(cid)
                        windowed.append(r)
            if windowed:
                break   # found chunks at this window — stop widening
        # If still nothing found, keep original results but log a warning
        if windowed:
            results = windowed
        else:
            logger.warning(
                "timestamp_lookup: no chunks found near %s even at 45 s — returning all results",
                all_target_ts,
            )

        # Re-rank by proximity-boosted score relative to the NEAREST requested timestamp
        def _best_proximity_score(r: Any) -> float:
            return max(_proximity_boosted_score(r, ts) for ts in all_target_ts)

        ranked = sorted(results, key=_best_proximity_score, reverse=True)

        # For timestamp_lookup: hard cap at 3 chunks per timestamp —
        # tight and precise. We show the closest chunk + immediate neighbours only.
        hard_cap = min(max_items if max_items is not None else 3, 3 * len(all_target_ts))

    else:
        # FIX-A: For non-timestamp intents, pre-filter by single target if present
        if intent == "timestamp_lookup":
            target_sec = _extract_timestamp_seconds(question or "")
            if target_sec is not None:
                windowed2 = _filter_results_by_timestamp(results, target_sec, window=60.0)
                results = windowed2 if windowed2 else results

        ranked = sorted(results, key=_score_of, reverse=True)
        hard_cap = max_items if max_items is not None else 12

    # FIX-B: Context-aware noise filter
    clean = [r for r in ranked if not _is_noise_chunk(r, question=question)]
    ranked = clean if clean else ranked

    q = (question or "").lower()
    wants_visual = any(token in q for token in [
        "image", "visual", "frame", "screen", "slide", "board", "diagram",
        "photo", "show", "look", "voir", "visuel", "écran", "tableau",
        "diagramme", "صورة", "مرئي", "إطار", "شاشة", "لوحة",
        "wear", "wearing", "wore", "outfit", "dress", "dressed", "clothes",
        "clothing", "shirt", "jacket", "suit", "uniform", "costume",
        "color", "colour", "red", "blue", "green", "black", "white", "pink",
        "appear", "appearance", "look like", "looks like",
        "hair", "glasses", "beard",
    ])

    # For timestamp_lookup with speech question: drop visual chunks entirely —
    # the user asked what was SAID, not what was shown.
    if intent == "timestamp_lookup" and re.search(
        r"\b(say|said|says|talk|talked|talks|talking|mention|mentioned|speak|spoke|words?|quote|discuss|discussed|about)\b",
        q,
    ):
        speech_only = [r for r in ranked if (_get(r, "chunk_type") or "speech") != "visual"]
        ranked = speech_only if speech_only else ranked

    selected: List[Any] = []
    seen_keys: set = set()

    if intent == "timestamp_lookup":
        # Simple top-N selection: proximity score already did the ranking
        for item in ranked:
            if len(selected) >= hard_cap:
                break
            key = (_get(item, "chunk_id") or "", (_result_text(item) or "")[:180])
            if key not in seen_keys:
                seen_keys.add(key)
                selected.append(item)
    else:
        normalized_scores = [_normalize_relevance_score(r) for r in ranked]
        top_score = normalized_scores[0] if normalized_scores else 0.0
        # Lower floor so mid-score chunks (e.g. later-in-video job discussion)
        # are not dropped when the top chunk happens to score very high.
        floor = max(0.28, top_score * 0.55)
        # Always keep at least 5 chunks — broad questions need more evidence.
        min_keep = min(5, len(ranked))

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
            # Relax drop threshold: 0.30 (was 0.22) so a single weak chunk
            # does not terminate the selection chain prematurely.
            if score < floor or drop > 0.30:
                break
            selected.append(item)

        if wants_visual:
            visual_items = [r for r in ranked if _get(r, "chunk_type") == "visual"]
            audio_items  = [r for r in selected if (_get(r, "chunk_type") or "speech") != "visual"]
            already_visual = [r for r in selected if _get(r, "chunk_type") == "visual"]

            if not already_visual and visual_items:
                for item in visual_items[:4]:
                    key = (_get(item, "chunk_id") or "", (_result_text(item) or "")[:180])
                    if key not in seen_keys and len(selected) < hard_cap:
                        selected.insert(0, item)
                        seen_keys.add(key)
                selected = [r for r in selected if _get(r, "chunk_type") == "visual"] + audio_items[:3]

    final = selected or ranked[: min(len(ranked), hard_cap)]

    # Re-sort chronologically so the LLM reads segments in video order
    intent = _detect_intent(question or "")
    if intent not in ("temporal",):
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

    if intent in ("temporal", "timestamp_lookup"):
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
        raw_text = (c.get("matched_text") or c.get("text") or "").strip()
        # Strip raw JSON/metadata leakage from visual chunk text before sending to LLM
        if chunk_type == "visual" and raw_text:
            raw_text = _clean_visual_text_for_llm(raw_text)
        text = raw_text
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

    # Inject chapters so the LLM knows what topics are covered and when
    chapters = video_metadata.get("chapters") or []
    if chapters:
        if language_hint == "ar":
            lines.append("الفصول:")
        elif language_hint == "fr":
            lines.append("Chapitres:")
        else:
            lines.append("Chapters:")
        for ch in chapters[:30]:
            ch_start = ch.get("start_time") or ch.get("start") or 0
            ch_title = (ch.get("title") or ch.get("label") or "").strip()
            if ch_title:
                lines.append(f"  [{_format_ts(ch_start)}] {ch_title}")

    lines.append("═" * 30)

    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────
# CONF-1: Confidence scoring
# ─────────────────────────────────────────────────────────────────────

def _confidence_score(citations: List[Dict[str, Any]]) -> float:
    """
    CONF-1: Compute a 0-1 confidence score from retrieved citations.

    Rules:
    - No citations → 0.0
    - Score is weighted average of top-3 citation scores, with a
      bonus for having multiple strong citations.
    - Visual-only results are penalised (they answer fewer question types).
    - A single weak citation caps confidence at 0.4.
    """
    if not citations:
        return 0.0

    scores: List[float] = []
    for c in citations[:3]:
        raw = _safe_float(c.get("score"), 0.0)
        chunk_type = c.get("chunk_type") or "speech"
        # Normalise CLIP cosine scores from [-1,1] to [0,1]
        if chunk_type == "visual" and -1.0 <= raw <= 1.0:
            raw = max(0.0, (raw + 1.0) / 2.0)
        # Normalise logistic for out-of-range scores
        if raw > 1.0 or raw < 0.0:
            raw = 1.0 / (1.0 + math.exp(-raw))
        # Penalise visual-only slightly
        if chunk_type == "visual":
            raw *= 0.85
        scores.append(raw)

    if not scores:
        return 0.0

    # Weighted average: top citation counts double
    weights = [2.0] + [1.0] * (len(scores) - 1)
    conf = sum(s * w for s, w in zip(scores, weights)) / sum(weights)

    # Bonus when multiple citations agree
    if len(citations) >= 3:
        conf = min(1.0, conf * 1.1)

    # Single weak citation → cap
    if len(citations) == 1 and conf < 0.5:
        conf = min(conf, 0.4)

    return round(conf, 4)


# ─────────────────────────────────────────────────────────────────────
# CONV-2: Conversation history → Ollama message list
# ─────────────────────────────────────────────────────────────────────

def _build_history_messages(
        history: Optional[List["ConversationTurn"]],
        max_turns: int = 3,
) -> List[Dict[str, str]]:
    """
    CONV-3: Convert the last N ConversationTurn entries into Ollama
    message dicts that are injected between the system prompt and the
    current user message.

    Keeps answers short (≤400 chars) to stay within num_ctx budget.
    """
    if not history:
        return []
    messages: List[Dict[str, str]] = []
    for turn in history[-max_turns:]:
        q = (turn.question or "").strip()
        a = (turn.answer or "").strip()
        if not q or not a:
            continue
        # Truncate long prior answers to save context tokens
        if len(a) > 400:
            a = a[:397] + "…"
        messages.append({"role": "user",      "content": q})
        messages.append({"role": "assistant", "content": a})
    return messages




_SIMPLE_QUESTION_RE = re.compile(
    r"^(what|who|when|where|did|does|is|was|were|how|why|can|could|would|should)\b"
    r".{0,80}(min(ute)?s?\s*\d+|\d+\s*min(ute)?s?|at\s+\d|around\s+\d|timestamp|moment|point|mention|say|talk|speak|discuss).*$",
    re.IGNORECASE,
)

_BROAD_QUESTION_RE = re.compile(
    r"(summar|overview|explain|describe|tell me about|what is the (main|key|overall)|"
    r"what does .{0,30} cover|what are the (main|key|top)|give me a|walk me through)",
    re.IGNORECASE,
)

def _question_complexity(question: str) -> str:
    """Return 'simple', 'broad', or 'normal'."""
    q = (question or "").strip()
    if _BROAD_QUESTION_RE.search(q):
        return "broad"
    if len(q) < 80 and _SIMPLE_QUESTION_RE.match(q):
        return "simple"
    if len(q) < 60:
        return "simple"
    return "normal"

def _length_instruction(question: str, intent: str, language_hint: str) -> str:
    """Return an explicit length + opening style instruction for the LLM."""
    complexity = _question_complexity(question)

    if intent == "translate":
        return ""  # translation length = source length, don't constrain

    if intent in ("summary",) or complexity == "broad":
        instructions = {
            "ar": "اكتب إجابة شاملة — ٣ إلى ٥ جمل. ابدأ مباشرة بوصف محتوى الفيديو. لا تقل 'حول الدقيقة كذا'.",
            "fr": "Réponds en 3 à 5 phrases. Commence directement par le contenu, pas par 'Aux alentours de...'.",
            "en": "Answer in 3-5 sentences. Start directly with the content.",
        }
        return instructions.get(language_hint, instructions["en"])

    if intent == "list":
        instructions = {
            "ar": "أعطِ قائمة مرقمة. كل بند يجب أن يتضمن الطابع الزمني [MM:SS]. اكتب بالعربية.",
            "fr": "Donne une liste numérotée. Chaque item doit inclure son horodatage [MM:SS].",
            "en": "Give a numbered list. Each item must include its timestamp [MM:SS].",
        }
        return instructions.get(language_hint, instructions["en"])

    if intent == "speaker":
        instructions = {
            "ar": "أجب مباشرة: كم عدد المتحدثين وما أسماؤهم إن وُجدت. جملتان فقط.",
            "fr": "Réponds directement: combien de personnes parlent et qui sont-elles. 2 phrases max.",
            "en": "Answer directly: how many speakers and who they are. 2 sentences max.",
        }
        return instructions.get(language_hint, instructions["en"])

    if complexity == "simple" or intent in ("timestamp_lookup", "factual", "yes_no", "temporal"):
        instructions = {
            "ar": "أجب في ٢ إلى ٣ جمل فقط. ابدأ بالمحتوى مباشرة. لا تبدأ بـ'حول الدقيقة'.",
            "fr": "Réponds en 2-3 phrases maximum. Commence par le contenu directement.",
            "en": "Answer in 2-3 sentences max. Be direct. Only open with YES/NO if it is a yes/no question.",
        }
        return instructions.get(language_hint, instructions["en"])

    # normal
    instructions = {
        "ar": "أجب بشكل طبيعي — لا تُطَوّل دون داعٍ.",
        "fr": "Réponds naturellement, sans t'étendre inutilement.",
        "en": "Answer naturally — don't over-explain.",
    }
    return instructions.get(language_hint, instructions["en"])

def _build_system_prompt(
        intent: str,
        language_hint: str,
        video_title: str = "",
        video_domain: str = "",
        question: str = "",
) -> str:
    if video_title:
        video_ref = f'the video "{video_title}"'
        if video_domain and video_domain.lower() not in ("other", "unknown", ""):
            video_ref += f" ({video_domain})"
    else:
        video_ref = "a video"

    # Core identity — conversational, not analytical report writer
    base = (
        "/nothink\n"
        f"You are a helpful assistant who has watched {video_ref} and can answer questions about it naturally.\n"
        "Speak like a knowledgeable friend — direct, warm, conversational.\n"
        "Ground rules:\n"
        "- Answer in plain flowing prose. No bullet points, no headers, no bold text unless asked.\n"
        "- Never open with 'Around the X-minute mark...' — dive straight into what was said or done.\n"
        "- Weave timestamps like [05:13] naturally into the sentence only when they genuinely help.\n"
        "- CRITICAL — VIDEO-ONLY RULE: Every fact, statistic, name, quote, and claim MUST come "
        "directly from the excerpts provided. NEVER use your pre-training knowledge to fill gaps "
        "or enrich the answer — even if you recognize the speaker or topic. "
        "If a fact is not in the excerpts, do not say it.\n"
        "- NAMES: Only use a person's name exactly as it appears in the excerpts. "
        "If no name appears in the excerpts, do not name anyone.\n"
        "- STATISTICS & NUMBERS: Never include any number, percentage, timeframe, or growth rate "
        "that does not appear word-for-word in the excerpts. This is the most common hallucination.\n"
        "- If the excerpts don't fully answer the question, say so honestly rather than "
        "supplementing from your own knowledge.\n"
        "- Quote directly only when the exact words matter; otherwise paraphrase naturally.\n"
        "- Sound human, not like a search result or a report.\n"
        "- NEVER contradict yourself within the same answer.\n"
        "- Be consistent: pick one clear interpretation of the evidence and stick with it.\n"
    )

    intent_hints = {
        "timestamp_lookup": (
            "The user is asking about a SPECIFIC MOMENT in the video. "
            "The excerpts provided have been pre-filtered to the time window around that exact moment — "
            "they are the ONLY source of truth you are allowed to use.\n"
            + (
                "The user wants to know what was SPOKEN or SAID at that moment. "
                "Your job: quote or closely paraphrase the ACTUAL words spoken in those excerpts. "
                "Lead with the timestamp [MM:SS] from the excerpt, then the words. "
                "Example format: 'At [01:20], the speaker says: \"...exact words...\"'\n"
                "STRICT RULES:\n"
                "- NEVER describe what the camera shows or the visual scene.\n"
                "- NEVER use content from other parts of the video — only the excerpts given.\n"
                "- If multiple excerpts are given, quote the one whose timestamp is closest to what the user asked.\n"
                "- If no excerpt covers that exact second, say: 'The closest I have is [MM:SS]: \"...\"' — always give something.\n"
                "- NEVER invent, paraphrase loosely, or substitute a thematically similar quote from elsewhere.\n"
                if re.search(
                    r"\b(say|said|says|talk|talked|talks|talking|mention|mentioned|speak|spoke|words?|quote|discuss|discussed|about"
                    r"|قال|يقول|ذكر|يذكر|تحدث|يتحدث|كلمات|اقتبس|ناقش)\b",
                    question.lower()
                )
                else
                "Describe what was being said or shown in those excerpts directly and concisely. "
                "Lead with the timestamp [MM:SS] from the excerpt. "
                "ONLY use the excerpts given — never pull in content from other parts of the video.\n"
            )
            + "ABSOLUTE RULE: Your answer timestamp MUST match one of the [MM:SS] timestamps in the excerpts above. "
            "Do NOT write a timestamp that does not appear in the excerpts.\n"
        ),
        "temporal": (
            "The user wants to know WHEN something happened in the video. "
            "Lead with the timestamp [MM:SS], then briefly describe what happened at that moment. "
            "If the event appears at multiple points, list all timestamps. "
            "If it cannot be pinpointed, give the closest moment you have.\n"
        ),
        "list": (
            "The user wants you to enumerate items from the video. "
            "Give a clean numbered list. "
            "Each item MUST include its timestamp [MM:SS] from the excerpts — place it right after the item. "
            "Example: '1. Cairo [00:12]  2. Alexandria [01:45]'. "
            "Never omit timestamps. Keep items concise. "
            "If the question is in Arabic, number the list with Arabic numerals and write in Arabic.\n"
        ),
        "visual": (
            "The user is asking about something VISUAL — appearance, clothing, colors, or what can be seen on screen.\n"
            "Answer ONLY from the visual frame descriptions provided. Do NOT draw on speech/audio content unless it directly confirms the visual detail.\n"
            "If no visual frames show the relevant detail, say clearly: 'I cannot confirm this from the available video frames.'\n"
            "Be specific: describe exactly what is visible (colors, items of clothing, people) and at what timestamp [MM:SS].\n"
        ),
        "yes_no": (
            "Answer YES, NO, or PARTIALLY first — one clear word — then explain with specifics from the excerpts. "
            "Include at least one timestamp [MM:SS] from the excerpts to anchor the key claim.\n"
            "CRITICAL RULE: Your verdict MUST be determined by the excerpts provided, not by your prior knowledge.\n"
            "If ANY excerpt contains evidence that the thing exists or was mentioned — even briefly — the answer is YES.\n"
            "IMPORTANT: If you cannot find evidence in the excerpts, do NOT claim the speaker never said it. "
            "Instead say: 'It does not appear in the retrieved segments — it may occur elsewhere in the video.'\n"
            "Once you say YES (or NO), do NOT contradict yourself in the same answer. Stay consistent throughout.\n"
            "Make the answer RICH and SPECIFIC: name the exact concepts, quote a key phrase, and describe their stance.\n"
            "If the question is in Arabic, answer YES as 'نعم', NO as 'لا', PARTIALLY as 'جزئياً'.\n"
        ),
        "speaker": (
            "The user wants to know how many speakers/people are talking in the video, or who they are.\n"
            "Count the distinct speaker labels or names that appear across the excerpts provided.\n"
            "Give a direct count first, then name the speakers if their names or labels are available.\n"
            "If speaker labels are generic (SPEAKER_00, SPEAKER_01 etc.), describe them by what they say "
            "or their role in the conversation (e.g. 'the interviewer', 'the guest').\n"
            "Do NOT invent names. Only use names that explicitly appear in the excerpts.\n"
            "If the question is in Arabic, answer entirely in Arabic.\n"
        ),
        "summary": (
            "The user wants to know what the video is about. "
            "Give a natural, flowing overview: what topic it covers, who speaks, what the key points are. "
            "Write it like you're telling a friend what the video is about — warm, direct, no bullet points unless asked. "
            "Draw on the Video Overview block (if present) AND the excerpts. "
            "Do NOT list timestamps unless they genuinely help. "
            "If the question is in Arabic, answer entirely in Arabic.\n"
        ),
        "translate": (
            "Translate the relevant passages faithfully into the target language. Don't summarise — translate the actual words.\n"
        ),
        "factual": (
            "Give a direct, specific answer grounded entirely in the excerpts. "
            "Weave in at least one timestamp [MM:SS] from the excerpts to anchor the claim — "
            "e.g. 'At [01:20], Yasser mentions that...'. Keep it concise but informative. "
            "If the question is in Arabic, answer entirely in Arabic.\n"
        ),
    }

    intent_block = intent_hints.get(intent, "Answer directly and naturally.\n")

    lang_block = {
        "ar": "أجب بالكامل باللغة العربية. اذكر الطوابع الزمنية بالشكل [MM:SS].\n",
        "fr": "Réponds entièrement en français. Cite les horodatages au format [MM:SS].\n",
        "en": "",
    }.get(language_hint, "")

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

    # MULTI-TS-3: Build a note listing ALL timestamps the user asked about
    all_asked_ts = _extract_all_timestamps(question)
    coverage_note = ""
    if all_asked_ts:
        ts_labels = ", ".join(f"[{_format_ts(s)}]" for s in all_asked_ts)
        if len(all_asked_ts) == 1:
            coverage_note = (
                f"⚠️  TIMESTAMP LOCK: The user asked specifically about {ts_labels}. "
                "The excerpts below were retrieved for that exact window. "
                "You MUST base your answer ONLY on these excerpts. "
                "The timestamp you write in your answer MUST appear in the excerpt headers above (e.g. [01:20]). "
                "If you write any other timestamp, you are hallucinating — do not do it.\n\n"
            )
        else:
            coverage_note = (
                f"⚠️  TIMESTAMP LOCK: The user asked about MULTIPLE moments: {ts_labels}. "
                "Address EACH one separately. "
                "Every timestamp you write MUST come directly from the excerpt headers — never invent one.\n\n"
            )

    # Dynamic length + opening style instruction
    length_instruction = _length_instruction(question, intent, language_hint)

    return (
        f"Question: {question}\n\n"
        f"{video_block}"
        f"{graph_block}"
        f"{visual_block}"
        f"{coverage_note}"
        f"{preamble}\n\n"
        f"{compressed_context}\n\n"
        f"Instruction: {length_instruction}\n"
        f"FINAL REMINDER: Your answer must be grounded 100% in the excerpts above. "
        f"Do not add any fact, name, number, or claim that is not explicitly present in those excerpts. "
        f"If you are unsure whether something came from the excerpts or your own knowledge, leave it out.\n"
    )


# ─────────────────────────────────────────────────────────────────────
# ADAPTIVE PARAMETERS
# ─────────────────────────────────────────────────────────────────────

def _get_num_predict(intent: str, num_results: int) -> int:
    base = int(_cfg("ollama_num_predict", DEFAULT_NUM_PREDICT))
    # timestamp_lookup and factual should be concise — a short human answer,
    # not an essay. Only summary and translate genuinely need more tokens.
    multiplier = {
        "timestamp_lookup": 0.6,   # short conversational answer
        "factual":          0.6,
        "visual":           0.7,   # concise — describe what's seen
        "yes_no":           1.0,   # needs space for specific details
        "temporal":         0.8,
        "list":             1.2,
        "speaker":          0.7,   # direct count + names
        "summary":          1.5,
        "translate":        1.6,
    }.get(intent, 0.7)
    return max(128, min(1024, int(base * multiplier)))


def _get_temperature(intent: str) -> float:
    configured = float(_cfg("ollama_temperature", DEFAULT_TEMPERATURE))
    # Higher temperature = more natural, conversational language.
    # We keep factual/yes_no slightly lower for accuracy, but never 0.0
    # (that makes the LLM sound like a template filler).
    targets = {
        "yes_no":           0.2,
        "visual":           0.1,
        "factual":          0.15,
        "list":             0.2,
        "temporal":         0.2,
        "timestamp_lookup": 0.25,
        "speaker":          0.15,  # factual — count is precise
        "summary":          0.3,
        "translate":        0.1,
    }
    target = targets.get(intent, 0.2)
    return min(configured, target)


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
    # If a model is explicitly configured, trust it and pass it directly to
    # Ollama without requiring it to appear in /api/tags (list may lag or
    # use a different tag format than the configured name).
    if preferred_model and preferred_model.strip():
        logger.debug("_choose_model: using configured model %r directly", preferred_model.strip())
        return preferred_model.strip()

    models = _list_models()
    if not models:
        logger.warning("No Ollama models found!")
        return None
    exact_names = {m["name"]: m for m in models}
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
        history_messages: Optional[List[Dict[str, str]]] = None,   # CONV-3
) -> Tuple[Optional[str], Optional[Dict[str, Any]]]:
    base = _get_ollama_base_url()
    url = f"{base}/api/chat"
    num_predict = _get_num_predict(intent, num_results)
    temperature = _get_temperature(intent)

    # CONV-3: inject history between system prompt and current user message
    messages = [{"role": "system", "content": system_prompt}]
    if history_messages:
        messages.extend(history_messages)
    messages.append({"role": "user", "content": user_prompt})

    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "think": False,
        "options": {
            "temperature": temperature,
            "num_predict": num_predict,
            "num_ctx": 4096,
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
        graph_context_future: Optional[Any] = None,
        visual_context: Optional[str] = None,
        max_items: Optional[int] = None,
        video_metadata: Optional[Dict[str, Any]] = None,
        conversation_history: Optional[List[ConversationTurn]] = None,   # CONV-2
) -> Generator[str, None, None]:
    """
    Streaming answer generator — v7.0.
    Adds: multi-timestamp merging, conversation history injection,
    confidence scoring in the final done event.
    """
    import concurrent.futures as _cf
    results = results or []
    intent = _detect_intent(question)
    lang = language_hint or _detect_language_hint(question, results)

    # MULTI-TS-2: merge results from ALL requested timestamp windows
    if intent == "timestamp_lookup":
        all_ts = _extract_all_timestamps(question)
        if all_ts:
            merged: List[Any] = []
            seen_ids: set = set()
            for ts in all_ts:
                for r in _filter_results_by_timestamp(results, ts, window=60.0):
                    cid = _get(r, "chunk_id") or id(r)
                    if cid not in seen_ids:
                        seen_ids.add(cid)
                        merged.append(r)
            results = merged if merged else results
            logger.info(
                "stream timestamp_lookup: %d timestamps, merged to %d chunks",
                len(all_ts), len(results),
            )

    if intent in ("yes_no", "visual") and (max_items is None or max_items < 12):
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
        yield f"data: {json.dumps({'token': '', 'done': True, 'used_fallback': True, 'citations': [], 'confidence': 0.0})}\n\n"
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
        yield f"data: {json.dumps({'token': '', 'done': True, 'used_fallback': True, 'citations': [], 'confidence': 0.0})}\n\n"
        return

    # SPECULATIVE-1: resolve graph_context from future if provided
    _resolved_graph_context = graph_context or ""
    if graph_context_future is not None:
        try:
            _future_result = graph_context_future.result(timeout=5.0)
            if _future_result:
                _resolved_graph_context = _future_result
        except _cf.TimeoutError:
            logger.info("speculative stream: graph_context_future timed out")
        except Exception as _fut_exc:
            logger.warning("speculative stream: graph_context_future raised %s", _fut_exc)

    _max_items = max_items if max_items is not None else 8
    compressed_context, citations = _compress_results_for_prompt(results, max_items=_max_items, question=question)
    confidence = _confidence_score(citations)   # CONF-1

    video_domain = (video_metadata or {}).get("domain", "") if video_metadata else ""
    video_context_block = _build_video_context_block(video_metadata, lang)
    system_prompt = _build_system_prompt(intent, lang, video_title, video_domain, question)
    user_prompt = _build_user_prompt(
        question, compressed_context, intent, lang,
        graph_context=_resolved_graph_context,
        visual_context=visual_context or "",
        video_context_block=video_context_block,
    )

    # CONV-3: build history messages
    history_messages = _build_history_messages(conversation_history)

    # Build Ollama messages list with history injected
    messages = [{"role": "system", "content": system_prompt}]
    if history_messages:
        messages.extend(history_messages)
    messages.append({"role": "user", "content": user_prompt})

    # summary/translate/list push more tokens (longer system prompt + excerpts + Arabic text)
    _num_ctx = 8192 if intent in ("summary", "translate", "list") else 4096

    base = _get_ollama_base_url()
    url = f"{base}/api/chat"
    payload = {
        "model": model_name,
        "messages": messages,
        "stream": True,
        "think": False,
        "options": {
            "temperature": _get_temperature(intent),
            "num_predict": _get_num_predict(intent, len(results)),
            "num_ctx": _num_ctx,
            "top_p": DEFAULT_TOP_P,
            "repeat_penalty": DEFAULT_REPEAT_PENALTY,
            "seed": _get_seed(),
        },
    }

    accumulated: List[str] = []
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

        # EMPTY-ANSWER FIX: if model returned nothing, fall back to extractive answer
        if not full_answer.strip():
            logger.warning("Stream returned empty answer — triggering extractive fallback | model=%s | intent=%s", model_name, intent)
            fb = _extractive_fallback(question, results, intent, lang, video_metadata=video_metadata)
            yield f"data: {json.dumps({'token': fb.answer, 'done': False})}\n\n"
            yield f"data: {json.dumps({'token': '', 'done': True, 'used_fallback': True, 'citations': fb.citations, 'confidence': fb.confidence})}\n\n"
            return

        # CONF-2: append disclaimer on streamed answer if low confidence
        if confidence < LOW_CONF_THRESHOLD:
            disclaimer = {
                "ar": "\n\n⚠️ *ملاحظة: لم أجد مقاطع قوية — قد لا تكون الإجابة دقيقة.*",
                "fr": "\n\n⚠️ *Remarque : passages peu pertinents — réponse peut-être inexacte.*",
                "en": "\n\n⚠️ *Note: low-confidence answer — consider checking the video directly.*",
            }.get(lang, "\n\n⚠️ *Note: low-confidence answer.*")
            yield f"data: {json.dumps({'token': disclaimer, 'done': False})}\n\n"

        yield (
            "data: " + json.dumps({
                "token": "",
                "done": True,
                "model": model_name,
                "intent": intent,
                "language": lang,
                "citations": citations,
                "used_fallback": False,
                "confidence": confidence,   # CONF-1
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
                    "confidence": confidence,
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
                    "confidence": fb.confidence,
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
                    "confidence": confidence,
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
                    "confidence": fb.confidence,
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
        confidence: float = 1.0,       # CONF-2
) -> str:
    text = answer.strip()
    if citations and intent in ("temporal", "timestamp_lookup"):
        primary_ts = citations[0].get("start_ts")
        if primary_ts:
            text = _inject_primary_timestamp(text, primary_ts, language_hint)
    if re.search(r"\d{1,2}:\d{2}", text):
        pass  # timestamps already present — skip footer
    elif citations:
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
        text = text + "\n".join(tail)

    # CONF-2: Append natural-language uncertainty disclaimer when confidence is low
    if confidence < LOW_CONF_THRESHOLD:
        disclaimer = {
            "ar": (
                "\n\n⚠️ *ملاحظة: لم أجد مقاطع قوية تغطي هذا السؤال تحديداً — "
                "قد لا تكون الإجابة أعلاه دقيقة. يُنصح بمراجعة الفيديو مباشرةً.*"
            ),
            "fr": (
                "\n\n⚠️ *Remarque : je n'ai pas trouvé de passages suffisamment pertinents "
                "pour cette question — la réponse ci-dessus est peut-être inexacte. "
                "Vérifiez directement dans la vidéo si besoin.*"
            ),
            "en": (
                "\n\n⚠️ *Note: I couldn't find strong matching segments for this question — "
                "the answer above may not be accurate. Consider checking the video directly.*"
            ),
        }.get(language_hint, (
            "\n\n⚠️ *Note: I couldn't find strong matching segments for this question — "
            "the answer above may not be accurate.*"
        ))
        text = text + disclaimer

    return text


# ─────────────────────────────────────────────────────────────────────
# EXTRACTIVE FALLBACK
# ─────────────────────────────────────────────────────────────────────

def _extractive_fallback(
        question: str,
        results: List[Any],
        intent: str,
        language_hint: str,
        video_metadata: Optional[Dict[str, Any]] = None,
) -> LLMAnswer:
    _, citations = _compress_results_for_prompt(results, max_items=8, question=question)
    confidence = _confidence_score(citations)   # CONF-3

    # For summary intent: if we have a stored video summary, return it directly
    if intent == "summary" and video_metadata:
        stored_summary = (video_metadata.get("summary") or "").strip()
        title = (video_metadata.get("title") or "").strip()
        topics = video_metadata.get("topics") or []
        if stored_summary:
            if language_hint == "ar":
                header = f"**{title}**\n\n" if title else ""
                topics_line = f"\n\n**المواضيع:** {', '.join(topics[:6])}" if topics else ""
                answer = header + stored_summary + topics_line
            elif language_hint == "fr":
                header = f"**{title}**\n\n" if title else ""
                topics_line = f"\n\n**Thèmes :** {', '.join(topics[:6])}" if topics else ""
                answer = header + stored_summary + topics_line
            else:
                header = f"**{title}**\n\n" if title else ""
                topics_line = f"\n\n**Topics:** {', '.join(topics[:6])}" if topics else ""
                answer = header + stored_summary + topics_line
            return LLMAnswer(
                answer=answer, model=None, used_fallback=True,
                citations=citations, intent=intent, language_hint=language_hint,
                raw=None, confidence=max(confidence, 0.5),
            )

    if not citations:
        no_result_msg = {
            "ar": "لم أجد أي مقاطع ذات صلة بسؤالك في هذا الفيديو.",
            "fr": "Je n'ai trouvé aucun passage pertinent à votre question dans cette vidéo.",
            "en": "I couldn't find any relevant passages for your question in this video.",
        }.get(language_hint, "I couldn't find any relevant passages for your question in this video.")
        return LLMAnswer(
            answer=no_result_msg, model=None, used_fallback=True,
            citations=[], intent=intent, language_hint=language_hint,
            raw=None, confidence=0.0,
        )
    lines = []
    headers = {
        ("temporal", "ar"): "⏱️ المقاطع الأكثر صلة بالتوقيت:",
        ("temporal", "fr"): "⏱️ Passages les plus pertinents (chronologie) :",
        ("temporal", "en"): "⏱️ Most relevant moments (chronological):",
        ("timestamp_lookup", "ar"): "🕐 المحتوى عند هذا التوقيت:",
        ("timestamp_lookup", "fr"): "🕐 Contenu à ce moment :",
        ("timestamp_lookup", "en"): "🕐 Content at that timestamp:",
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
        citations=citations, intent=intent, language_hint=language_hint,
        raw=None, confidence=confidence,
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
        video_metadata: Optional[Dict[str, Any]] = None,
        conversation_history: Optional[List[ConversationTurn]] = None,   # CONV-2
        **_extra: Any,
) -> LLMAnswer:
    """
    Blocking answer synthesis.
    v7.0: multi-timestamp, conversation history, confidence scoring.
    """
    results = results or []
    intent = _detect_intent(question)
    lang = language_hint or _detect_language_hint(question, results)

    # MULTI-TS-2: collect ALL timestamps and merge results from each window
    if intent == "timestamp_lookup":
        all_ts = _extract_all_timestamps(question)
        if all_ts:
            merged: List[Any] = []
            seen_ids: set = set()
            for ts in all_ts:
                for r in _filter_results_by_timestamp(results, ts, window=60.0):
                    cid = _get(r, "chunk_id") or id(r)
                    if cid not in seen_ids:
                        seen_ids.add(cid)
                        merged.append(r)
            results = merged if merged else results
            logger.info(
                "timestamp_lookup: %d timestamps requested, merged to %d chunks",
                len(all_ts), len(results),
            )

    if intent in ("yes_no", "visual") and (max_items is None or max_items < 12):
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

    video_title = (video_metadata or {}).get("title", "") if video_metadata else ""
    video_domain = (video_metadata or {}).get("domain", "") if video_metadata else ""
    video_context_block = _build_video_context_block(video_metadata, lang)

    compressed_context, citations = _compress_results_for_prompt(results, max_items=_max_items, question=question)
    confidence = _confidence_score(citations)   # CONF-1

    system_prompt = _build_system_prompt(intent, lang, video_title, video_domain, question)
    user_prompt = _build_user_prompt(
        question, compressed_context, intent, lang,
        graph_context=graph_context or "",
        visual_context=visual_context or "",
        video_context_block=video_context_block,
    )

    # CONV-3: build history messages and inject into the Ollama call
    history_messages = _build_history_messages(conversation_history)

    answer_text, raw = _call_ollama_chat(
        model=model_name, system_prompt=system_prompt, user_prompt=user_prompt,
        intent=intent, num_results=len(results),
        history_messages=history_messages,
    )
    if answer_text:
        final = _postprocess_answer(answer_text, citations, intent, lang, confidence=confidence)
        return LLMAnswer(
            answer=final, model=model_name, used_fallback=False,
            citations=citations, intent=intent, language_hint=lang,
            raw=raw, confidence=confidence,
        )
    return _extractive_fallback(question, results, intent, lang)


def answer_question(
        question: str,
        search_results: List[Any],
        preferred_model: Optional[str] = None,
        video_id: Optional[str] = None,
        language_hint: Optional[str] = None,
        video_metadata: Optional[Dict[str, Any]] = None,
        conversation_history: Optional[List[ConversationTurn]] = None,   # CONV-2
        graph_context: Optional[str] = None,
        visual_context: Optional[str] = None,
) -> Dict[str, Any]:
    """Backward-compatible wrapper returning a dict."""
    out = synthesize_answer(
        question=question, results=search_results,
        preferred_model=preferred_model, video_id=video_id,
        language_hint=language_hint,
        graph_context=graph_context,
        visual_context=visual_context,
        video_metadata=video_metadata,
        conversation_history=conversation_history,
    )
    return {
        "answer": out.answer,
        "model": out.model,
        "used_fallback": out.used_fallback,
        "intent": out.intent,
        "language_hint": out.language_hint,
        "citations": out.citations,
        "confidence": out.confidence,   # CONF-1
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