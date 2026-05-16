"""
core/vlm_client.py
==================

Unified Vision-Language Model client.

Supports four backends with automatic fallback:
    1. Ollama            — local, recommended (`ollama pull qwen2.5vl:7b`)
    2. HuggingFace Transformers — direct GPU inference
    3. OpenAI-compatible — vLLM, LMStudio, OpenRouter, etc.
    4. Mock              — deterministic stub for CI/tests

IMPROVED v2.0:
    - board_text(image_path)  — dedicated prompt for whiteboard / slide / screen
    - content_type(image_path) -> str  — classify frame content (whiteboard/slide/…)
    - temporal_vqa(image_paths, question, timestamp_s)  — VQA with timestamp context
    - describe_keyframe() now populates board_text, content_type, scene_change_score
    - Better OCR for handwriting (Arabic / Latin / equations)

Public API:
    VLMClient(config)
        .is_available() -> bool
        .caption(image_path, prompt=None) -> str
        .short_caption(image_path) -> str
        .tags(image_path) -> List[str]
        .ocr(image_path) -> str
        .board_text(image_path) -> str            NEW
        .content_type(image_path) -> str          NEW
        .vqa(image_path_or_paths, question) -> VQAResult
        .temporal_vqa(paths, question, ts) -> VQAResult  NEW
        .describe_keyframe(...)  -> KeyframeDescription  (full pipeline)

Author: GraphRAG Team
"""

from __future__ import annotations

import base64
import io
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from .vlm_contracts import (
    VLMBackend,
    VLMModel,
    VLMConfig,
    KeyframeDescription,
    VQAResult,
    FrameKind,
    FrameContentType,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _read_image_bytes(path: Union[str, Path]) -> bytes:
    with open(path, "rb") as f:
        return f.read()


def _to_base64(path: Union[str, Path]) -> str:
    return base64.b64encode(_read_image_bytes(path)).decode("utf-8")


def _parse_json_array(text: str) -> List[str]:
    """Best-effort extraction of a JSON array of strings from LLM output."""
    if not text:
        return []
    try:
        v = json.loads(text.strip())
        if isinstance(v, list):
            return [str(x).strip() for x in v if str(x).strip()]
    except Exception:
        pass
    m = re.search(r"\[[^\[\]]*\]", text, re.DOTALL)
    if m:
        try:
            v = json.loads(m.group(0))
            if isinstance(v, list):
                return [str(x).strip() for x in v if str(x).strip()]
        except Exception:
            pass
    cleaned = re.sub(r"[\[\]\"']", "", text)
    parts = re.split(r"[,;\n]", cleaned)
    return [p.strip() for p in parts if p.strip()][:12]


def _fmt_ts(seconds: float) -> str:
    """Format seconds as MM:SS."""
    s = int(seconds)
    return f"{s // 60:02d}:{s % 60:02d}"


# ---------------------------------------------------------------------------
# Backend interface
# ---------------------------------------------------------------------------


class _BaseVLMBackend:
    name: str = "base"

    def __init__(self, config: VLMConfig):
        self.config = config

    def is_available(self) -> bool:
        return False

    def generate(self, image_paths: Sequence[Union[str, Path]], prompt: str,
                 *, model: Optional[str] = None, max_tokens: int = 512,
                 temperature: float = 0.1) -> str:
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Ollama backend
# ---------------------------------------------------------------------------


class OllamaVLMBackend(_BaseVLMBackend):
    name = "ollama"

    def __init__(self, config: VLMConfig):
        super().__init__(config)
        self._session = None
        try:
            import requests  # type: ignore
            self._requests = requests
            self._session = requests.Session()
        except ImportError:
            self._requests = None

    def is_available(self) -> bool:
        if self._requests is None:
            return False
        try:
            r = self._session.get(f"{self.config.ollama_base_url}/api/tags",
                                  timeout=3.0)
            if r.status_code != 200:
                logger.warning("Ollama is not reachable at %s — is it running?",
                               self.config.ollama_base_url)
                return False
            # Also verify the primary model is actually pulled
            pulled = [m.get("name", "") for m in r.json().get("models", [])]
            primary = self.config.primary_model
            if pulled and primary not in pulled:
                logger.warning(
                    "Ollama is running but model '%s' is not pulled. "
                    "Available models: %s. Run: ollama pull %s",
                    primary, pulled, primary,
                )
                # Still return True — Ollama can serve fallback models that are pulled
            return True
        except Exception as e:
            logger.warning("Ollama health check failed: %s — is Ollama running?", e)
            return False

    def list_models(self) -> List[str]:
        if self._requests is None:
            return []
        try:
            r = self._session.get(f"{self.config.ollama_base_url}/api/tags",
                                  timeout=5.0)
            r.raise_for_status()
            data = r.json()
            return [m.get("name", "") for m in data.get("models", [])]
        except Exception:
            return []

    def generate(self, image_paths, prompt, *, model=None,
                 max_tokens=512, temperature=0.1):
        if self._requests is None:
            raise RuntimeError("`requests` library not installed — `pip install requests`")

        model_name = model or self.config.primary_model
        images_b64 = [_to_base64(p) for p in image_paths]

        payload = {
            "model": model_name,
            "prompt": prompt,
            "images": images_b64,
            "stream": False,
            "options": {
                "num_predict": int(max_tokens),
                "temperature": float(temperature),
            },
        }

        url = f"{self.config.ollama_base_url}/api/generate"
        last_err: Optional[Exception] = None
        for attempt in range(self.config.max_retries + 1):
            try:
                r = self._session.post(
                    url, json=payload, timeout=self.config.request_timeout_s
                )
                r.raise_for_status()
                data = r.json()
                return (data.get("response") or "").strip()
            except Exception as e:
                last_err = e
                logger.warning("Ollama generate retry %d/%d: %s",
                               attempt + 1, self.config.max_retries + 1, e)
                time.sleep(0.8 * (attempt + 1))
        raise RuntimeError(f"Ollama call failed: {last_err}")


# ---------------------------------------------------------------------------
# Transformers backend (HuggingFace)
# ---------------------------------------------------------------------------


class TransformersVLMBackend(_BaseVLMBackend):
    """
    Thin adapter around HuggingFace Transformers VLMs.

    Models supported out of the box:
      - Qwen/Qwen2.5-VL-7B-Instruct
      - HuggingFaceTB/SmolVLM-2.2B-Instruct
      - vikhyatk/moondream2
    """

    name = "transformers"

    _HF_REPO_MAP = {
        "qwen2.5vl:7b":     "Qwen/Qwen2.5-VL-7B-Instruct",
        "qwen2.5vl:3b":     "Qwen/Qwen2.5-VL-3B-Instruct",
        "smolvlm:2.2b":     "HuggingFaceTB/SmolVLM-2.2B-Instruct",
        "moondream:latest": "vikhyatk/moondream2",
        "internvl3:8b":     "OpenGVLab/InternVL3-8B",
        "minicpm-v:2.6":    "openbmb/MiniCPM-V-2_6",
    }

    def __init__(self, config: VLMConfig):
        super().__init__(config)
        self._loaded_model: Any = None
        self._loaded_processor: Any = None
        self._loaded_name: Optional[str] = None
        self._torch = None
        try:
            import torch
            self._torch = torch
        except ImportError:
            logger.debug("PyTorch not available — Transformers backend disabled")

    def is_available(self) -> bool:
        return self._torch is not None

    def _resolve_repo(self, model_name: str) -> str:
        return self._HF_REPO_MAP.get(model_name, model_name)

    def _load(self, model_name: str):
        if self._loaded_name == model_name:
            return
        repo = self._resolve_repo(model_name)
        logger.info("Loading VLM from HuggingFace: %s", repo)
        from transformers import AutoProcessor, AutoModelForVision2Seq  # type: ignore
        device = self.config.transformers_device
        if device == "auto":
            device = "cuda" if self._torch.cuda.is_available() else "cpu"
        dtype = self._torch.float16 if device == "cuda" else self._torch.float32
        self._loaded_processor = AutoProcessor.from_pretrained(
            repo, trust_remote_code=True
        )
        self._loaded_model = AutoModelForVision2Seq.from_pretrained(
            repo, torch_dtype=dtype,
            device_map="auto" if device == "cuda" else None,
            trust_remote_code=True,
        )
        if device == "cpu":
            self._loaded_model = self._loaded_model.to(device)
        self._loaded_name = model_name

    def generate(self, image_paths, prompt, *, model=None,
                 max_tokens=512, temperature=0.1):
        if self._torch is None:
            raise RuntimeError("PyTorch not available")
        model_name = model or self.config.primary_model
        self._load(model_name)

        from PIL import Image  # type: ignore
        images = [Image.open(p).convert("RGB") for p in image_paths]

        inputs = self._loaded_processor(
            text=prompt, images=images, return_tensors="pt"
        )
        device = next(self._loaded_model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with self._torch.no_grad():
            ids = self._loaded_model.generate(
                **inputs,
                max_new_tokens=int(max_tokens),
                do_sample=(temperature > 0.01),
                temperature=float(temperature) if temperature > 0.01 else 1.0,
            )
        out = self._loaded_processor.decode(ids[0], skip_special_tokens=True)
        # Strip prompt echo
        if prompt in out:
            out = out[len(prompt):].strip()
        return out.strip()


# ---------------------------------------------------------------------------
# OpenAI-compatible backend
# ---------------------------------------------------------------------------


class OpenAIVLMBackend(_BaseVLMBackend):
    """Works with vLLM, LMStudio, OpenRouter, and real OpenAI Vision."""

    name = "openai"

    def __init__(self, config: VLMConfig):
        super().__init__(config)
        self._client = None
        try:
            import openai  # type: ignore
            base = config.openai_base_url or None
            key = config.openai_api_key or "sk-local"
            self._client = openai.OpenAI(api_key=key, base_url=base)
        except ImportError:
            logger.debug("openai library not installed")

    def is_available(self) -> bool:
        if self._client is None:
            return False
        try:
            self._client.models.list()
            return True
        except Exception:
            return False

    def generate(self, image_paths, prompt, *, model=None,
                 max_tokens=512, temperature=0.1):
        if self._client is None:
            raise RuntimeError("openai library not installed")
        model_name = model or self.config.primary_model

        content: List[Dict] = [{"type": "text", "text": prompt}]
        for p in image_paths:
            b64 = _to_base64(p)
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
            })

        resp = self._client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": content}],
            max_tokens=int(max_tokens),
            temperature=float(temperature),
        )
        return (resp.choices[0].message.content or "").strip()


# ---------------------------------------------------------------------------
# Mock backend
# ---------------------------------------------------------------------------


class MockVLMBackend(_BaseVLMBackend):
    """Deterministic stub — safe for CI, tests, and offline demos."""
    name = "mock"

    def is_available(self) -> bool:
        return True

    def generate(self, image_paths, prompt, *, model=None,
                 max_tokens=512, temperature=0.1):
        n = len(image_paths)
        p = str(image_paths[0]) if image_paths else "unknown"
        if "board" in prompt.lower() or "whiteboard" in prompt.lower():
            return "MOCK BOARD TEXT: Example equation y = mx + b\nFormula: E = mc²"
        if "type" in prompt.lower() or "classify" in prompt.lower():
            return "general"
        if "tag" in prompt.lower():
            return '["mock", "frame", "test"]'
        if "ocr" in prompt.lower() or "text" in prompt.lower():
            return "MOCK OCR TEXT"
        if "short" in prompt.lower() or "sentence" in prompt.lower():
            return "Mock frame showing a scene."
        return f"Mock description of {n} frame(s) at path {p}."


# ---------------------------------------------------------------------------
# VLMClient — public high-level API
# ---------------------------------------------------------------------------


class VLMClient:
    """
    Unified VLM client with backend auto-selection and graceful fallback.

    IMPROVED v2.0 new methods:
        board_text(image_path)                 — whiteboard/slide/screen text
        content_type(image_path) -> str        — classify frame content
        temporal_vqa(paths, question, ts)      — VQA with timestamp context
    """

    def __init__(self, config: VLMConfig):
        self.config = config
        self._active_model = config.primary_model
        self._backend: _BaseVLMBackend = self._pick_backend()
        logger.info(
            "VLMClient ready: backend=%s model=%s",
            self._backend.name, self._active_model,
        )

    # ---------- backend selection -------------------------------------------

    def _pick_backend(self) -> _BaseVLMBackend:
        preferred = self.config.backend
        candidates: List[_BaseVLMBackend] = []

        if preferred == VLMBackend.MOCK.value or os.environ.get("VLM_FORCE_MOCK"):
            return MockVLMBackend(self.config)

        order: List[str] = []
        if preferred == VLMBackend.OLLAMA.value:
            order = ["ollama", "transformers", "openai"]
        elif preferred == VLMBackend.TRANSFORMERS.value:
            order = ["transformers", "ollama", "openai"]
        elif preferred == VLMBackend.OPENAI.value:
            order = ["openai", "ollama", "transformers"]
        else:
            order = ["ollama", "transformers", "openai"]

        mapping = {
            "ollama": OllamaVLMBackend,
            "transformers": TransformersVLMBackend,
            "openai": OpenAIVLMBackend,
        }

        # For Ollama (preferred backend), retry a few times to handle the
        # case where the app starts before Ollama HTTP server is fully ready.
        if preferred == VLMBackend.OLLAMA.value:
            ollama_retries = 3
            for attempt in range(ollama_retries):
                try:
                    b = OllamaVLMBackend(self.config)
                    if b.is_available():
                        logger.info("Ollama backend ready (attempt %d/%d)", attempt + 1, ollama_retries)
                        return b
                    if attempt < ollama_retries - 1:
                        logger.warning(
                            "Ollama not ready yet (attempt %d/%d), retrying in 2s...",
                            attempt + 1, ollama_retries,
                        )
                        time.sleep(2.0)
                except Exception as e:
                    logger.warning("Ollama init attempt %d/%d failed: %s", attempt + 1, ollama_retries, e)
                    if attempt < ollama_retries - 1:
                        time.sleep(2.0)
            logger.warning(
                "Ollama not reachable after %d attempts at %s. "
                "Make sure Ollama is running BEFORE starting this app (`ollama serve`). "
                "Falling back to next available backend.",
                ollama_retries, self.config.ollama_base_url,
            )

        for kind in order:
            if kind == "ollama" and preferred == VLMBackend.OLLAMA.value:
                continue  # already tried above with retries
            try:
                b = mapping[kind](self.config)
                if b.is_available():
                    return b
                candidates.append(b)
            except Exception as e:
                logger.debug("Backend %s init failed: %s", kind, e)

        logger.warning(
            "No VLM backend available (tried: %s) — falling back to MOCK. "
            "Make sure Ollama is running: `ollama serve`",
            ", ".join(order),
        )
        return MockVLMBackend(self.config)

    # ---------- public info --------------------------------------------------

    def is_available(self) -> bool:
        return self._backend.is_available()

    @property
    def backend_name(self) -> str:
        return self._backend.name

    @property
    def model_name(self) -> str:
        return self._active_model

    # ---------- core generate with fallback ---------------------------------

    def _generate_with_fallback(self, image_paths, prompt: str,
                                max_tokens: int = 512,
                                temperature: float = 0.1) -> str:
        """Try primary model, then each fallback if it fails."""
        models_to_try = [self.config.primary_model] + list(self.config.fallback_models)
        seen: set = set()
        last_err: Optional[Exception] = None

        for m in models_to_try:
            if m in seen:
                continue
            seen.add(m)
            try:
                out = self._backend.generate(
                    image_paths, prompt, model=m,
                    max_tokens=max_tokens, temperature=temperature,
                )
                self._active_model = m
                return out
            except Exception as e:
                logger.warning("VLM model '%s' failed, trying fallback: %s", m, e)
                last_err = e
        raise RuntimeError(f"All VLM models failed. Last error: {last_err}")

    # ---- basic captioning ---------------------------------------------------

    def caption(self, image_path, prompt: Optional[str] = None) -> str:
        p = prompt or self.config.caption_prompt
        return self._generate_with_fallback([image_path], p,
                                            max_tokens=300, temperature=0.1)

    def short_caption(self, image_path) -> str:
        out = self._generate_with_fallback(
            [image_path], self.config.short_caption_prompt,
            max_tokens=50, temperature=0.1,
        )
        out = re.split(r"[\n\.!?]", out, maxsplit=1)[0].strip()
        return out[:200]

    def tags(self, image_path) -> List[str]:
        raw = self._generate_with_fallback(
            [image_path], self.config.tags_prompt,
            max_tokens=120, temperature=0.1,
        )
        return _parse_json_array(raw)[:12]

    def ocr(self, image_path) -> str:
        return self._generate_with_fallback(
            [image_path], self.config.ocr_prompt,
            max_tokens=600, temperature=0.0,
        ).strip()

    # ---- NEW: whiteboard / slide / screen text extraction ------------------

    def board_text(self, image_path) -> str:
        """
        Extract ALL written text from a whiteboard, blackboard, slide, or screen.

        Uses a dedicated prompt that asks the VLM to preserve formatting,
        equations, bullet points, etc.  Returns an empty string if no
        text is detected.
        """
        result = self._generate_with_fallback(
            [image_path], self.config.board_text_prompt,
            max_tokens=800, temperature=0.0,
        ).strip()

        # Strip refusals / empty signals
        lower = result.lower()
        if any(neg in lower for neg in [
            "no text", "no visible text", "there is no text",
            "no written", "empty string", "nothing written",
        ]):
            return ""
        return result

    # ---- NEW: content type classification ----------------------------------

    def content_type(self, image_path) -> str:
        """
        Classify the primary content of this frame.

        Returns one of: whiteboard, slide, screen, diagram, lecture, mixed, general
        """
        raw = self._generate_with_fallback(
            [image_path], self.config.content_type_prompt,
            max_tokens=10, temperature=0.0,
        ).strip().lower()

        valid = {ct.value for ct in FrameContentType}
        # Match first valid word found
        for word in re.split(r"[\s,.\-]+", raw):
            if word in valid:
                return word
        return FrameContentType.GENERAL.value

    # ---- VQA ---------------------------------------------------------------

    def vqa(self,
            image_paths: Union[str, Path, Sequence[Union[str, Path]]],
            question: str,
            *,
            video_id: Optional[str] = None,
            timestamps: Optional[Sequence[float]] = None) -> VQAResult:
        """Standard VQA: answer a question about one or more frames."""
        if isinstance(image_paths, (str, Path)):
            paths = [image_paths]
        else:
            paths = list(image_paths)
        if not paths:
            return VQAResult(
                question=question,
                answer="No frames provided.",
                video_id=video_id,
                confidence=0.0,
                model_name=self._active_model,
                backend=self._backend.name,
            )

        prompt = self.config.vqa_prompt_template.format(question=question)
        t0 = time.time()
        try:
            answer = self._generate_with_fallback(
                paths, prompt, max_tokens=500, temperature=0.1,
            )
        except Exception as e:
            logger.error("VQA failed: %s", e)
            return VQAResult(
                question=question,
                answer=f"VQA error: {e}",
                video_id=video_id,
                confidence=0.0,
                model_name=self._active_model,
                backend=self._backend.name,
                elapsed_s=time.time() - t0,
            )

        ts_list = list(timestamps) if timestamps else [0.0] * len(paths)
        frames_used = [(str(p), float(t)) for p, t in zip(paths, ts_list)]

        return VQAResult(
            question=question,
            answer=answer.strip(),
            video_id=video_id,
            frames_used=frames_used,
            timestamps_examined=ts_list,
            confidence=0.9 if self._backend.name != "mock" else 0.3,
            model_name=self._active_model,
            backend=self._backend.name,
            elapsed_s=time.time() - t0,
        )

    # ---- NEW: temporal VQA (with explicit timestamp context) ---------------

    def temporal_vqa(self,
                     image_paths: Union[str, Path, Sequence[Union[str, Path]]],
                     question: str,
                     timestamp_s: float,
                     *,
                     video_id: Optional[str] = None) -> VQAResult:
        """
        Answer a question about what was happening at a specific timestamp.

        Uses a richer prompt that mentions the timestamp and instructs the VLM
        to describe *everything* visible — particularly useful for questions like
        "what was written on the board at 05:30?".
        """
        if isinstance(image_paths, (str, Path)):
            paths = [image_paths]
        else:
            paths = list(image_paths)
        if not paths:
            return VQAResult(
                question=question,
                answer=f"No frame available at timestamp {_fmt_ts(timestamp_s)}.",
                video_id=video_id,
                confidence=0.0,
                model_name=self._active_model,
                backend=self._backend.name,
                is_temporal_query=True,
            )

        ts_fmt = _fmt_ts(timestamp_s)
        prompt = self.config.temporal_vqa_prompt_template.format(
            timestamp=ts_fmt,
            question=question,
        )

        t0 = time.time()
        try:
            answer = self._generate_with_fallback(
                paths, prompt, max_tokens=600, temperature=0.1,
            )
        except Exception as e:
            logger.error("Temporal VQA failed at ts=%.1f: %s", timestamp_s, e)
            return VQAResult(
                question=question,
                answer=f"Could not process frame at {ts_fmt}: {e}",
                video_id=video_id,
                confidence=0.0,
                model_name=self._active_model,
                backend=self._backend.name,
                elapsed_s=time.time() - t0,
                is_temporal_query=True,
            )

        frames_used = [(str(p), timestamp_s) for p in paths]
        return VQAResult(
            question=question,
            answer=answer.strip(),
            video_id=video_id,
            frames_used=frames_used,
            timestamps_examined=[timestamp_s],
            confidence=0.9 if self._backend.name != "mock" else 0.3,
            model_name=self._active_model,
            backend=self._backend.name,
            elapsed_s=time.time() - t0,
            is_temporal_query=True,
        )

    # ---- full keyframe pipeline -------------------------------------------

    def describe_keyframe(self,
                          image_path: Union[str, Path],
                          *,
                          video_id: str,
                          timestamp: float,
                          frame_index: int,
                          frame_kind: FrameKind = FrameKind.INTERVAL,
                          extract_tags: bool = True,
                          extract_ocr: bool = True,
                          language_hint: Optional[str] = None,
                          scene_change_score: float = 0.0,
                          is_major_change: bool = False,
                          ) -> KeyframeDescription:
        """
        Produce a full KeyframeDescription:
          caption + short + tags + OCR + board_text + content_type.

        IMPROVED v2.0:
          - scene_change_score / is_major_change stored on the description
          - board_text extracted with dedicated prompt when content_type
            is whiteboard / slide / screen / diagram
          - content_type detected first to decide which prompts to run
        """
        t0 = time.time()
        caption = ""
        short = ""
        tags: List[str] = []
        ocr_text = ""
        board = ""
        ctype = FrameContentType.GENERAL.value

        # 1. Content type classification (cheap, guides later prompts)
        if self.config.content_type_detection:
            try:
                ctype = self.content_type(image_path)
            except Exception as e:
                logger.warning("content_type failed: %s", e)

        # 2. Caption
        try:
            caption = self.caption(image_path)
        except Exception as e:
            logger.warning("caption failed for %s: %s", image_path, e)

        # 3. Short caption
        try:
            short = self.short_caption(image_path)
        except Exception as e:
            logger.warning("short_caption failed: %s", e)
            if caption:
                short = re.split(r"[\.\n!?]", caption, maxsplit=1)[0][:180]

        # 4. Tags
        if extract_tags:
            try:
                tags = self.tags(image_path)
            except Exception as e:
                logger.warning("tags failed: %s", e)

        # 5. Board text — run when content type suggests text-heavy frame
        text_heavy_types = {
            FrameContentType.WHITEBOARD.value,
            FrameContentType.SLIDE.value,
            FrameContentType.SCREEN.value,
            FrameContentType.DIAGRAM.value,
            FrameContentType.MIXED.value,
        }
        should_extract_board = (
            self.config.board_text_enabled
            and extract_ocr
            and (ctype in text_heavy_types or is_major_change)
        )
        if should_extract_board:
            try:
                board = self.board_text(image_path)
            except Exception as e:
                logger.warning("board_text failed: %s", e)

        # 6. General OCR (always run if enabled, as safety net)
        if extract_ocr and self.config.ocr_fallback_enabled:
            try:
                ocr_text = self.ocr(image_path)
            except Exception as e:
                logger.warning("ocr failed: %s", e)

        # 7. Image dimensions
        w = h = None
        try:
            from PIL import Image  # type: ignore
            with Image.open(image_path) as im:
                w, h = im.size
        except Exception:
            pass

        kd = KeyframeDescription(
            video_id=video_id,
            timestamp=float(timestamp),
            frame_index=int(frame_index),
            frame_kind=frame_kind,
            caption=caption,
            short_caption=short,
            tags=tags,
            detected_text=ocr_text,
            board_text=board,
            text_confidence=0.9 if self._backend.name != "mock" else 0.3,
            content_type=ctype,
            language_hint=language_hint,
            scene_change_score=float(scene_change_score),
            is_major_change=bool(is_major_change),
            model_name=self._active_model,
            backend=self._backend.name,
            frame_path=str(image_path),
            width=w,
            height=h,
            confidence=0.9 if self._backend.name != "mock" else 0.3,
        )
        kd.extra["describe_elapsed_s"] = round(time.time() - t0, 3)
        kd.extra["board_text_extracted"] = bool(board)
        kd.extra["content_type"] = ctype
        return kd


__all__ = [
    "VLMClient",
    "OllamaVLMBackend",
    "TransformersVLMBackend",
    "OpenAIVLMBackend",
    "MockVLMBackend",
]