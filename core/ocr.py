"""
core/ocr.py — Unified OCR engine v3.0
=======================================
Corrections v2.0 → v3.0 :

 BUG-1  _try_init_paddleocr() : initialisait PaddleOCR avec lang="en"
        uniquement, ignorant self.languages. L'arabe et le français
        ne fonctionnaient jamais avec PaddleOCR.
        FIX : mapper les langues demandées vers les codes PaddleOCR
        (ar→arabic, fr→french, etc.) et créer un Reader par langue
        ou utiliser le mode multilingual quand disponible.

 BUG-2  _prepare_image_for_ocr() : le CLAHE dégradait les slides déjà
        bien contrastées (fond blanc, texte noir).
        FIX : mesurer le ratio de contraste L* fond/texte avant d'appliquer
        CLAHE. Si ratio > 4:1 → skip CLAHE (déjà assez contrasté).

 BONUS  Safe settings access. Meilleur logging. Gestion propre
        des backends multiples pour PaddleOCR multilingual.

Public API inchangée :
  extract_text(image_bgr) → OCRResult
  is_available → bool
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────
# Safe settings
# ──────────────────────────────────────────────────────────────────────

try:
    from config.settings import settings as _settings
except Exception:
    _settings = None


def _cfg(name: str, default: Any = None) -> Any:
    if _settings is None:
        return default
    return getattr(_settings, name, default)


def _cfg_float(name: str, default: float) -> float:
    try:
        return float(_cfg(name, default))
    except (TypeError, ValueError):
        return default


# ══════════════════════════════════════════════════════════════════════
# Data contracts
# ══════════════════════════════════════════════════════════════════════

@dataclass
class OCRLine:
    text: str
    confidence: float
    bbox: List[List[float]] = field(default_factory=list)
    language_hint: Optional[str] = None


@dataclass
class OCRResult:
    text: str
    lines: List[OCRLine]
    backend: str
    confidence: float


# ══════════════════════════════════════════════════════════════════════
# BUG-1 FIX : PaddleOCR language mapping
# ══════════════════════════════════════════════════════════════════════

# PaddleOCR uses its own language codes, different from ISO 639-1
# See: https://github.com/PaddlePaddle/PaddleOCR/blob/main/doc/doc_en/multi_languages_en.md
PADDLE_LANG_MAP: Dict[str, str] = {
    "ar": "ar",         # Arabic
    "fa": "fa",         # Farsi/Persian
    "ur": "ur",         # Urdu
    "ug": "ug",         # Uyghur
    "en": "en",         # English
    "fr": "fr",         # French
    "de": "german",     # German
    "es": "es",         # Spanish
    "it": "it",         # Italian
    "pt": "pt",         # Portuguese
    "nl": "nl",         # Dutch
    "ru": "ru",         # Russian
    "zh": "ch",         # Chinese (simplified)
    "ja": "japan",      # Japanese
    "ko": "korean",     # Korean
    "hi": "hi",         # Hindi
    "tr": "tr",         # Turkish
}

# PaddleOCR language groups that can work together
# Arabic-script languages need separate instances
PADDLE_ARABIC_SCRIPT = {"ar", "fa", "ur", "ug"}
PADDLE_LATIN_SCRIPT = {"en", "fr", "de", "es", "it", "pt", "nl", "tr"}
PADDLE_CYRILLIC_SCRIPT = {"ru"}

# BUG-2 FIX : Contrast ratio threshold
CLAHE_SKIP_CONTRAST_RATIO = 4.0  # Skip CLAHE if L* contrast ratio > this


# ══════════════════════════════════════════════════════════════════════
# UnifiedOCREngine
# ══════════════════════════════════════════════════════════════════════

class UnifiedOCREngine:
    """
    Unified OCR engine v3.0 with backend priority:
    1. PaddleOCR (with correct multilingual support)
    2. EasyOCR (with Arabic+English fix)
    3. Disabled fallback

    BUG-1 FIX: PaddleOCR now uses the correct language codes.
    BUG-2 FIX: CLAHE skipped on already well-contrasted images.
    """

    def __init__(
        self,
        preferred_backend: Optional[str] = None,
        languages: Optional[List[str]] = None,
        min_confidence: Optional[float] = None,
    ):
        self.preferred_backend = (
            (preferred_backend or _cfg("ocr_backend", "paddleocr"))
            .strip().lower()
        )
        self.languages = languages or _cfg("ocr_languages", ["ar", "en", "fr"])
        self.min_confidence = float(
            min_confidence if min_confidence is not None
            else _cfg_float("ocr_min_confidence", 0.35)
        )

        self.backend: str = "none"
        self._engine: Any = None

        # BUG-1 FIX : pour PaddleOCR multilingual, on peut avoir
        # plusieurs instances (une par groupe de langues)
        self._paddle_engines: Dict[str, Any] = {}

        self._init_backend()

    # ==================================================================
    # Public API
    # ==================================================================

    @property
    def is_available(self) -> bool:
        return self.backend != "none"

    def extract_text(self, image_bgr: np.ndarray) -> OCRResult:
        """Extract text from a BGR image."""
        if image_bgr is None or image_bgr.size == 0:
            return OCRResult(text="", lines=[], backend=self.backend, confidence=0.0)

        if self.backend == "paddleocr":
            return self._extract_paddleocr(image_bgr)
        if self.backend == "easyocr":
            return self._extract_easyocr(image_bgr)

        return OCRResult(text="", lines=[], backend="none", confidence=0.0)

    # ==================================================================
    # Backend initialization
    # ==================================================================

    def _init_backend(self) -> None:
        if self.preferred_backend == "paddleocr" and self._try_init_paddleocr():
            return
        if self._try_init_easyocr():
            return
        # Fallback: try the other backend
        if self.preferred_backend != "paddleocr" and self._try_init_paddleocr():
            return

        logger.warning("⚠️  No OCR backend available. OCR disabled.")

    # ------------------------------------------------------------------
    # BUG-1 FIX : PaddleOCR with correct language mapping
    # ------------------------------------------------------------------

    def _try_init_paddleocr(self) -> bool:
        try:
            from paddleocr import PaddleOCR  # type: ignore
        except ImportError:
            logger.debug("PaddleOCR not installed")
            return False

        try:
            # BUG-1 FIX : determine which PaddleOCR languages to initialize
            # PaddleOCR supports one script family per instance.
            # We create one instance per script group that the user requested.

            requested = set(self.languages)
            initialized_any = False

            # Arabic-script languages
            arabic_requested = requested & PADDLE_ARABIC_SCRIPT
            if arabic_requested:
                # PaddleOCR: use the primary Arabic-script language
                # (PaddleOCR handles one lang per instance)
                for lang in sorted(arabic_requested):
                    paddle_lang = PADDLE_LANG_MAP.get(lang, lang)
                    try:
                        engine = PaddleOCR(
                            use_angle_cls=True,
                            lang=paddle_lang,
                            show_log=False,
                        )
                        self._paddle_engines[lang] = engine
                        initialized_any = True
                        logger.info(
                            "  PaddleOCR engine: lang=%s (paddle=%s)",
                            lang, paddle_lang,
                        )
                        break  # one Arabic engine is enough
                    except Exception as exc:
                        logger.debug("PaddleOCR %s failed: %s", lang, exc)

            # Latin-script languages (en, fr, de, es, etc.)
            latin_requested = requested & PADDLE_LATIN_SCRIPT
            if latin_requested:
                # PaddleOCR latin langs: "en" covers most Latin-script
                # but "fr" specifically helps with accented chars
                primary_latin = "en"
                if "fr" in latin_requested:
                    primary_latin = "fr"

                paddle_lang = PADDLE_LANG_MAP.get(primary_latin, primary_latin)
                try:
                    engine = PaddleOCR(
                        use_angle_cls=True,
                        lang=paddle_lang,
                        show_log=False,
                    )
                    self._paddle_engines[primary_latin] = engine
                    initialized_any = True
                    logger.info(
                        "  PaddleOCR engine: lang=%s (paddle=%s)",
                        primary_latin, paddle_lang,
                    )
                except Exception as exc:
                    logger.debug("PaddleOCR %s failed: %s", primary_latin, exc)

            # If no specific language matched, fall back to English
            if not initialized_any:
                try:
                    engine = PaddleOCR(
                        use_angle_cls=True,
                        lang="en",
                        show_log=False,
                    )
                    self._paddle_engines["en"] = engine
                    initialized_any = True
                    logger.info("  PaddleOCR engine: lang=en (fallback)")
                except Exception as exc:
                    logger.warning("PaddleOCR en fallback failed: %s", exc)

            if initialized_any:
                self._engine = next(iter(self._paddle_engines.values()))
                self.backend = "paddleocr"
                langs = list(self._paddle_engines.keys())
                logger.info(
                    "✅ OCR backend: PaddleOCR (engines=%s)", langs,
                )
                return True

            return False

        except Exception as exc:
            logger.warning("PaddleOCR init failed: %s", exc)
            return False

    # ------------------------------------------------------------------
    # EasyOCR (with Arabic+English fix)
    # ------------------------------------------------------------------

    def _try_init_easyocr(self) -> bool:
        try:
            import easyocr  # type: ignore
        except ImportError:
            logger.debug("EasyOCR not installed")
            return False

        try:
            # EasyOCR: Arabic requires English in the lang list
            rtl_langs = {"ar", "fa", "ur", "ug"}
            requested = set(self.languages)

            lang_list: List[str] = []
            # Supported EasyOCR languages
            easyocr_supported = {
                "en", "fr", "de", "es", "it", "pt", "nl", "pl",
                "ru", "ar", "fa", "ur", "ug",
            }

            for lang in self.languages:
                if lang in easyocr_supported:
                    lang_list.append(lang)

            # If any RTL language → must include "en", remove conflicting Latin
            if requested & rtl_langs:
                if "en" not in lang_list:
                    lang_list.append("en")
                safe_with_arabic = rtl_langs | {"en"}
                lang_list = [l for l in lang_list if l in safe_with_arabic]

            lang_list = sorted(set(lang_list)) or ["en"]

            self._engine = easyocr.Reader(lang_list, gpu=False, verbose=False)
            self.backend = "easyocr"
            logger.info("✅ OCR backend: EasyOCR (langs=%s)", lang_list)
            return True

        except Exception as exc:
            logger.warning("EasyOCR init failed: %s", exc)
            return False

    # ==================================================================
    # PaddleOCR extraction (BUG-1 FIX: multi-engine)
    # ==================================================================

    def _extract_paddleocr(self, image_bgr: np.ndarray) -> OCRResult:
        """
        BUG-1 FIX : run OCR with ALL initialized PaddleOCR engines
        (e.g. Arabic + French), then merge and deduplicate results.
        """
        enhanced = self._prepare_image_for_ocr(image_bgr)
        all_lines: List[OCRLine] = []

        for lang, engine in self._paddle_engines.items():
            try:
                raw = engine.ocr(enhanced, cls=True)
            except Exception as exc:
                logger.warning("PaddleOCR inference failed (lang=%s): %s", lang, exc)
                continue

            if not raw:
                continue

            for page in raw:
                if not page:
                    continue
                for item in page:
                    try:
                        bbox = item[0]
                        text = str(item[1][0]).strip()
                        confidence = float(item[1][1])
                    except Exception:
                        continue

                    if not text or confidence < self.min_confidence:
                        continue

                    all_lines.append(
                        OCRLine(
                            text=text,
                            confidence=confidence,
                            bbox=[[float(x), float(y)] for x, y in bbox],
                            language_hint=lang,
                        )
                    )

        # Deduplicate lines from multiple engines (same bbox → keep highest conf)
        all_lines = self._deduplicate_lines(all_lines)

        return self._finalize(lines=all_lines, backend="paddleocr")

    # ==================================================================
    # EasyOCR extraction
    # ==================================================================

    def _extract_easyocr(self, image_bgr: np.ndarray) -> OCRResult:
        try:
            enhanced = self._prepare_image_for_ocr(image_bgr)
            rgb = cv2.cvtColor(enhanced, cv2.COLOR_BGR2RGB)
            raw = self._engine.readtext(rgb)
        except Exception as exc:
            logger.warning("EasyOCR inference failed: %s", exc)
            return OCRResult(text="", lines=[], backend="easyocr", confidence=0.0)

        lines: List[OCRLine] = []
        for item in raw:
            try:
                bbox = item[0]
                text = str(item[1]).strip()
                confidence = float(item[2])
            except Exception:
                continue

            if not text or confidence < self.min_confidence:
                continue

            lines.append(
                OCRLine(
                    text=text,
                    confidence=confidence,
                    bbox=[[float(x), float(y)] for x, y in bbox],
                )
            )

        return self._finalize(lines=lines, backend="easyocr")

    # ==================================================================
    # BUG-2 FIX : Image preparation with smart CLAHE
    # ==================================================================

    def _prepare_image_for_ocr(self, image_bgr: np.ndarray) -> np.ndarray:
        """
        Prepare image for OCR:
        1. Upscale small images to >= 1280px (long side)
        2. Bilateral filter for noise reduction
        3. BUG-2 FIX: CLAHE only if contrast ratio < 4:1

        If the image is already well-contrasted (e.g. slides with white
        background and black text), CLAHE can DEGRADE quality by amplifying
        noise in uniform areas. We skip it when L* contrast is already high.
        """
        image = image_bgr.copy()

        # 1) Upscale small images
        h, w = image.shape[:2]
        if max(h, w) < 1280:
            scale = 1280.0 / max(h, w)
            new_w = int(w * scale)
            new_h = int(h * scale)
            image = cv2.resize(
                image, (new_w, new_h), interpolation=cv2.INTER_CUBIC,
            )

        # 2) Bilateral filter (mild noise reduction, preserves edges)
        image = cv2.bilateralFilter(image, 5, 50, 50)

        # 3) BUG-2 FIX: measure contrast before applying CLAHE
        needs_clahe = self._needs_contrast_enhancement(image)

        if needs_clahe:
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            l_channel, a_channel, b_channel = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            l_channel = clahe.apply(l_channel)
            lab = cv2.merge((l_channel, a_channel, b_channel))
            image = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
            logger.debug("CLAHE applied (low contrast detected)")
        else:
            logger.debug("CLAHE skipped (contrast ratio > %.1f:1)", CLAHE_SKIP_CONTRAST_RATIO)

        return image

    @staticmethod
    def _needs_contrast_enhancement(image_bgr: np.ndarray) -> bool:
        """
        BUG-2 FIX : Measure the contrast ratio between text (dark) and
        background (light) regions using L* channel from LAB color space.

        Method:
        - Convert to LAB
        - Compute Otsu threshold on L* to separate foreground/background
        - Calculate mean L* of foreground and background
        - If ratio >= CLAHE_SKIP_CONTRAST_RATIO → skip CLAHE

        Returns True if CLAHE is needed (low contrast), False if not.
        """
        try:
            lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
            l_channel = lab[:, :, 0]  # L* channel (0-255 in OpenCV)

            # Otsu threshold to split foreground/background
            _, mask = cv2.threshold(
                l_channel, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU,
            )

            # Background = bright pixels (mask == 255)
            # Foreground = dark pixels (mask == 0)
            bg_pixels = l_channel[mask == 255]
            fg_pixels = l_channel[mask == 0]

            if len(bg_pixels) == 0 or len(fg_pixels) == 0:
                return True  # Can't determine → apply CLAHE

            mean_bg = float(np.mean(bg_pixels))
            mean_fg = float(np.mean(fg_pixels))

            # Avoid division by zero
            if mean_fg < 1.0:
                mean_fg = 1.0

            contrast_ratio = mean_bg / mean_fg

            logger.debug(
                "Contrast check: bg_L*=%.1f fg_L*=%.1f ratio=%.2f:1",
                mean_bg, mean_fg, contrast_ratio,
            )

            # High contrast → no need for CLAHE
            return contrast_ratio < CLAHE_SKIP_CONTRAST_RATIO

        except Exception as exc:
            logger.debug("Contrast measurement failed: %s — applying CLAHE", exc)
            return True  # Fail-safe: apply CLAHE

    # ==================================================================
    # Deduplication (for multi-engine PaddleOCR)
    # ==================================================================

    @staticmethod
    def _deduplicate_lines(lines: List[OCRLine]) -> List[OCRLine]:
        """
        When running multiple PaddleOCR engines (e.g. Arabic + English),
        the same text region may be detected by both. Keep the one with
        higher confidence, matching by bbox center proximity.
        """
        if len(lines) <= 1:
            return lines

        def _bbox_center(bbox: List[List[float]]) -> tuple:
            if not bbox:
                return (0.0, 0.0)
            xs = [p[0] for p in bbox]
            ys = [p[1] for p in bbox]
            return (sum(xs) / len(xs), sum(ys) / len(ys))

        # Sort by confidence descending
        lines_sorted = sorted(lines, key=lambda l: l.confidence, reverse=True)
        kept: List[OCRLine] = []
        used_centers: List[tuple] = []

        for line in lines_sorted:
            center = _bbox_center(line.bbox)
            is_dup = False
            for existing_center in used_centers:
                dx = abs(center[0] - existing_center[0])
                dy = abs(center[1] - existing_center[1])
                if dx < 30 and dy < 15:
                    is_dup = True
                    break

            if not is_dup:
                kept.append(line)
                used_centers.append(center)

        return kept

    # ==================================================================
    # Finalize
    # ==================================================================

    def _finalize(self, lines: List[OCRLine], backend: str) -> OCRResult:
        if not lines:
            return OCRResult(text="", lines=[], backend=backend, confidence=0.0)

        def sort_key(line: OCRLine) -> tuple:
            if not line.bbox:
                return (0.0, 0.0)
            x = min(p[0] for p in line.bbox)
            y = min(p[1] for p in line.bbox)
            return (y, x)

        lines = sorted(lines, key=sort_key)
        merged_text = "\n".join(
            line.text for line in lines if line.text.strip()
        )
        avg_conf = sum(line.confidence for line in lines) / max(1, len(lines))

        return OCRResult(
            text=merged_text.strip(),
            lines=lines,
            backend=backend,
            confidence=float(avg_conf),
        )
