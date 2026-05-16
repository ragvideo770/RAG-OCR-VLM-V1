"""
core/vlm_contracts.py
=====================

Dataclasses & type contracts for the Vision-Language Model (VLM) subsystem.

Replaces the legacy PaddleOCR-only flow with a richer representation:
    - Natural-language keyframe descriptions
    - CLIP-style multimodal embeddings
    - VQA (Visual Question Answering) results
    - OCR text as a PRIMARY signal for whiteboard/screen frames
    - scene_change_score per frame for timeline navigation

IMPROVED v2.0:
    - KeyframeDescription.scene_change_score  (float 0→1)
    - KeyframeDescription.is_major_change     (bool)
    - KeyframeDescription.board_text          (str) — dedicated field for
      whiteboard / slide / screen text, separate from caption
    - KeyframeDescription.text_confidence     (float) — OCR / board text confidence
    - TimestampIndex — global timestamp→frame_path lookup exported with video
    - VQAResult.source_frames_timestamps improved

Author: GraphRAG Team
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class VLMBackend(str, Enum):
    """Supported VLM execution backends."""
    OLLAMA = "ollama"              # local via Ollama daemon (recommended)
    TRANSFORMERS = "transformers"  # direct HuggingFace Transformers
    OPENAI = "openai"              # OpenAI-compatible API (vLLM, LMStudio...)
    MOCK = "mock"                  # no-op backend for CI/tests


class VLMModel(str, Enum):
    """Canonical names of supported VLMs with known VRAM envelopes."""
    QWEN25_VL_7B = "qwen2.5vl:7b"         # ~12 GB fp16, ~8 GB int4 — best quality
    QWEN25_VL_3B = "qwen2.5vl:3b"         # ~6 GB — good multilingual
    INTERNVL3_8B = "internvl3:8b"         # strong VQA
    SMOLVLM_22B  = "smolvlm:2.2b"         # ~4 GB — fast fallback
    MOONDREAM2   = "moondream:latest"           # ~2 GB — CPU-friendly
    MINICPM_V_26 = "minicpm-v:2.6"        # ~8 GB — strong at text extraction


class FrameKind(str, Enum):
    """How a keyframe was selected from the video timeline."""
    INTERVAL = "interval"                    # fixed interval sampling
    SCENE_CHANGE = "scene_change"            # small scene change
    MAJOR_SCENE_CHANGE = "major_scene_change"  # NEW: big/significant change
    MOTION_PEAK = "motion_peak"              # high-motion moment
    CUSTOM = "custom"                        # caller-provided timestamp


class FrameContentType(str, Enum):
    """What kind of visual content this frame primarily contains."""
    LECTURE = "lecture"           # person talking / presenting
    WHITEBOARD = "whiteboard"     # handwritten content on board
    SLIDE = "slide"               # slide / PowerPoint / presentation
    SCREEN = "screen"             # computer screen / code / UI
    DIAGRAM = "diagram"           # chart / graph / schema
    MIXED = "mixed"               # mix of the above
    GENERAL = "general"           # none of the above


# ---------------------------------------------------------------------------
# Timestamp index — exported from VisionIndexer alongside chunks
# ---------------------------------------------------------------------------


@dataclass
class TimestampEntry:
    """One entry in the timestamp index."""
    timestamp_s: float
    frame_index: int
    frame_path: str
    chunk_id: str         # corresponding VisualChunk.chunk_id
    kind: str             # FrameKind value
    scene_change_score: float = 0.0
    is_major_change: bool = False
    content_type: str = FrameContentType.GENERAL.value
    caption: str = ""


@dataclass
class VideoTimestampIndex:
    """
    Dense mapping: timestamp_s → TimestampEntry.

    This is stored in the vision JSON and in memory so the search layer
    can answer "what was shown at MM:SS?" without re-running the VLM.
    """
    video_id: str
    fps: float
    total_frames: int
    duration_s: float
    entries: List[TimestampEntry] = field(default_factory=list)

    # ---- lookup helpers -----------------------------------------------

    def at(self, timestamp_s: float, tolerance_s: float = 2.0) -> Optional[TimestampEntry]:
        """
        Return the nearest TimestampEntry within tolerance_s of timestamp_s.
        Returns None if no entry is within tolerance.
        """
        if not self.entries:
            return None
        best = min(self.entries, key=lambda e: abs(e.timestamp_s - timestamp_s))
        if abs(best.timestamp_s - timestamp_s) <= tolerance_s:
            return best
        return None

    def in_range(self, start_s: float, end_s: float) -> List[TimestampEntry]:
        """Return all entries in [start_s, end_s]."""
        return [e for e in self.entries if start_s <= e.timestamp_s <= end_s]

    def major_changes(self) -> List[TimestampEntry]:
        """Return only major scene change entries."""
        return [e for e in self.entries if e.is_major_change]

    def by_content_type(self, ct: str) -> List[TimestampEntry]:
        return [e for e in self.entries if e.content_type == ct]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "video_id": self.video_id,
            "fps": self.fps,
            "total_frames": self.total_frames,
            "duration_s": self.duration_s,
            "entries": [asdict(e) for e in self.entries],
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "VideoTimestampIndex":
        entries = [TimestampEntry(**e) for e in d.get("entries", [])]
        return cls(
            video_id=d["video_id"],
            fps=d.get("fps", 25.0),
            total_frames=d.get("total_frames", 0),
            duration_s=d.get("duration_s", 0.0),
            entries=entries,
        )


# ---------------------------------------------------------------------------
# Keyframe descriptions
# ---------------------------------------------------------------------------


@dataclass
class KeyframeDescription:
    """
    Rich description of a single video keyframe produced by a VLM.

    IMPROVED v2.0:
        - board_text          : text extracted from whiteboard/slide/screen
                                (dedicated field, separate from caption OCR)
        - text_confidence     : confidence of board_text / detected_text
        - content_type        : FrameContentType enum value
        - scene_change_score  : Bhattacharyya distance from previous frame
        - is_major_change     : True when scene_change_score > threshold
        - all_visible_text    : combined board_text + detected_text deduplicated
    """
    video_id: str
    timestamp: float                           # seconds from video start
    frame_index: int                           # integer frame position
    frame_kind: FrameKind = FrameKind.INTERVAL
    caption: str = ""                          # free-form natural language
    short_caption: str = ""                    # <=15 words summary
    tags: List[str] = field(default_factory=list)
    detected_objects: List[str] = field(default_factory=list)
    detected_text: str = ""                    # OCR / VLM-extracted raw text
    board_text: str = ""                       # NEW: text on whiteboard/slide/screen
    text_confidence: float = 1.0               # NEW: confidence of board_text
    content_type: str = FrameContentType.GENERAL.value  # NEW: FrameContentType value
    language_hint: Optional[str] = None
    scene_summary: str = ""
    scene_change_score: float = 0.0            # NEW: 0→1, Bhattacharyya distance
    is_major_change: bool = False              # NEW
    embedding: Optional[List[float]] = None
    embedding_dim: Optional[int] = None
    model_name: str = ""
    backend: str = ""
    confidence: float = 1.0
    frame_path: Optional[str] = None
    width: Optional[int] = None
    height: Optional[int] = None
    extra: Dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)

    # ---------- helpers ------------------------------------------------------

    @property
    def doc_id(self) -> str:
        """Stable identifier used for FAISS / graph nodes."""
        key = f"{self.video_id}::{self.frame_index}::{self.timestamp:.3f}"
        return hashlib.md5(key.encode("utf-8")).hexdigest()[:16]

    @property
    def all_visible_text(self) -> str:
        """
        Combine board_text and detected_text, deduplicated.
        board_text is given priority (it is the primary OCR/VLM text source).
        """
        seen: set = set()
        parts: List[str] = []
        for chunk in [self.board_text, self.detected_text]:
            if chunk and chunk.strip() not in seen:
                seen.add(chunk.strip())
                parts.append(chunk.strip())
        return "\n".join(parts)

    @property
    def searchable_text(self) -> str:
        """
        Concatenation used for BM25 / full-text indexing.
        Board/screen text is given high priority so retrieval works well
        for "what is written at time XX:XX?" style questions.
        """
        parts: List[str] = []

        # Priority 1: text content (whiteboard / slide / screen)
        if self.board_text:
            parts.append(self.board_text)

        # Priority 2: short caption
        if self.short_caption:
            parts.append(self.short_caption)

        # Priority 3: full caption
        if self.caption and self.caption != self.short_caption:
            parts.append(self.caption)

        # Priority 4: tags & objects
        if self.tags:
            parts.append(" ".join(self.tags))
        if self.detected_objects:
            parts.append(" ".join(self.detected_objects))

        # Priority 5: other detected text (OCR fallback)
        if self.detected_text and self.detected_text != self.board_text:
            parts.append(self.detected_text)

        return "\n".join(p.strip() for p in parts if p.strip())

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["frame_kind"] = (
            self.frame_kind.value
            if isinstance(self.frame_kind, FrameKind)
            else self.frame_kind
        )
        return data

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "KeyframeDescription":
        d = dict(d)
        fk = d.get("frame_kind", "interval")
        try:
            d["frame_kind"] = FrameKind(fk)
        except Exception:
            d["frame_kind"] = FrameKind.INTERVAL
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


# ---------------------------------------------------------------------------
# Visual Question Answering
# ---------------------------------------------------------------------------


@dataclass
class VQAResult:
    """Answer from the VLM about one or more frames."""
    question: str
    answer: str
    video_id: Optional[str] = None
    frames_used: List[Tuple[str, float]] = field(default_factory=list)
    # ^^ list of (frame_path, timestamp_s)
    confidence: float = 1.0
    model_name: str = ""
    backend: str = ""
    elapsed_s: float = 0.0
    rationale: str = ""
    # NEW: which timestamps were examined
    timestamps_examined: List[float] = field(default_factory=list)
    # NEW: whether this was a temporal query ("at 01:30")
    is_temporal_query: bool = False
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class VLMConfig:
    """
    Runtime configuration for the VLM subsystem.

    IMPROVED v2.0:
        - major_scene_threshold  : score above which a change is "major"
        - board_text_enabled     : whether to run dedicated whiteboard/slide OCR
        - content_type_detection : whether to classify frame content type
        - temporal_vqa_window_s  : seconds around a timestamp to include
                                   when answering temporal questions
    """
    enabled: bool = True

    # Primary & fallback models
    primary_model: str = VLMModel.QWEN25_VL_7B.value
    fallback_models: List[str] = field(default_factory=lambda: [
        VLMModel.SMOLVLM_22B.value,
        VLMModel.MOONDREAM2.value,
    ])

    # Backend wiring
    backend: str = VLMBackend.OLLAMA.value
    ollama_base_url: str = "http://localhost:11434"
    transformers_device: str = "auto"
    transformers_dtype: str = "auto"
    openai_base_url: str = ""
    openai_api_key: str = ""

    # ---- Prompts -----------------------------------------------------------

    caption_prompt: str = (
        "Describe this video frame in detail. "
        "Mention visible people, objects, text, charts, diagrams, actions, "
        "and the likely scene or topic. Be concise (2-4 sentences)."
    )
    short_caption_prompt: str = (
        "Give ONE concise sentence (<=15 words) describing this video frame."
    )
    tags_prompt: str = (
        "List 5-10 short tags (single words or 2-word phrases) that describe "
        "this frame. Output a JSON array of strings, nothing else."
    )
    ocr_prompt: str = (
        "Extract ALL visible text from this image exactly as it appears. "
        "Preserve line breaks and formatting. "
        "If no text is visible, reply with an empty string."
    )

    # NEW: dedicated prompt for whiteboard / slide / screen content
    board_text_prompt: str = (
        "This frame may show a whiteboard, blackboard, slide, screen, or projected image. "
        "Extract EVERY piece of text visible — including handwriting, typed text, "
        "formulas, equations, bullet points, titles, and any other written content. "
        "Transcribe it exactly as written, preserving layout and line breaks. "
        "If no written text is visible at all, reply with an empty string."
    )

    # NEW: content type classification prompt
    content_type_prompt: str = (
        "Classify this video frame into exactly ONE of these categories: "
        "whiteboard, slide, screen, diagram, lecture, mixed, general. "
        "Reply with the single category word only."
    )

    vqa_prompt_template: str = (
        "You are analyzing a video frame.\n"
        "Answer the user's question using ONLY what is visible in the frame.\n"
        "If the frame does not contain the answer, say so explicitly.\n\n"
        "Question: {question}"
    )

    # NEW: temporal VQA prompt (used when a timestamp is specified)
    temporal_vqa_prompt_template: str = (
        "You are analyzing a video frame captured at timestamp {timestamp}.\n"
        "The user wants to know what was happening or visible at this specific moment.\n"
        "Describe EVERYTHING visible in this frame: people, objects, text on whiteboards "
        "or slides, diagrams, actions, and any other relevant details.\n"
        "Be thorough and precise.\n\n"
        "Question: {question}"
    )

    # ---- Keyframe extraction -----------------------------------------------
    frame_interval_s: float = 3.0
    max_frames_per_video: int = 200
    scene_threshold: float = 0.30
    major_scene_threshold: float = 0.55        # NEW: threshold for "big" changes
    dedup_phash_distance: int = 5
    min_frame_size_px: int = 64

    # ---- New v2.0 features -------------------------------------------------
    board_text_enabled: bool = True            # run dedicated whiteboard/slide OCR
    content_type_detection: bool = True        # classify each frame's content type
    temporal_vqa_window_s: float = 5.0         # seconds around a timestamp for VQA
    scene_change_threshold: float = 0.30       # alias kept for back-compat

    # ---- CLIP embedder -----------------------------------------------------
    clip_enabled: bool = True
    clip_model: str = "sentence-transformers/clip-ViT-B-32"
    clip_embedding_dim: int = 512
    clip_device: str = "auto"

    # ---- Retry / concurrency -----------------------------------------------
    max_retries: int = 2
    request_timeout_s: float = 60.0
    max_concurrency: int = 2

    # ---- OCR fallback ------------------------------------------------------
    ocr_fallback_enabled: bool = True
    ocr_languages: List[str] = field(default_factory=lambda: ["en", "fr", "ar"])

    # ---------- factory ------------------------------------------------------

    @classmethod
    def from_settings(cls, settings: Any) -> "VLMConfig":
        """Build a VLMConfig from the global `settings` object (duck-typed)."""
        def g(name: str, default: Any) -> Any:
            return getattr(settings, name, default)

        return cls(
            enabled=bool(g("vision_model_enabled", True)),
            primary_model=str(g("vlm_primary_model", VLMModel.QWEN25_VL_7B.value)),
            fallback_models=list(g("vlm_fallback_models",
                                   [VLMModel.SMOLVLM_22B.value, VLMModel.MOONDREAM2.value])),
            backend=str(g("vlm_backend", VLMBackend.OLLAMA.value)),
            ollama_base_url=str(g("vlm_ollama_url", "http://localhost:11434")),
            transformers_device=str(g("vlm_device", "auto")),
            transformers_dtype=str(g("vlm_dtype", "auto")),
            openai_base_url=str(g("vlm_openai_base_url", "")),
            openai_api_key=str(g("vlm_openai_api_key", "")),
            frame_interval_s=float(g("vision_frame_interval_s", 3.0)),
            max_frames_per_video=int(g("vision_max_frames", 200)),
            scene_threshold=float(g("vision_scene_threshold", 0.30)),
            major_scene_threshold=float(g("vision_major_scene_threshold", 0.55)),
            board_text_enabled=bool(g("vlm_board_text_enabled", True)),
            content_type_detection=bool(g("vlm_content_type_detection", True)),
            temporal_vqa_window_s=float(g("vlm_temporal_vqa_window_s", 5.0)),
            clip_enabled=bool(g("vlm_clip_enabled", True)),
            clip_model=str(g("vlm_clip_model", "sentence-transformers/clip-ViT-B-32")),
            clip_embedding_dim=int(g("vlm_clip_dim", 512)),
            clip_device=str(g("vlm_clip_device", "auto")),
            max_retries=int(g("vlm_max_retries", 2)),
            request_timeout_s=float(g("vlm_timeout_s", 60.0)),
            max_concurrency=int(g("vlm_max_concurrency", 2)),
            ocr_fallback_enabled=bool(g("ocr_enabled", True)),
            ocr_languages=list(g("ocr_languages", ["en", "fr", "ar"])),
        )


__all__ = [
    "VLMBackend", "VLMModel", "FrameKind", "FrameContentType",
    "KeyframeDescription", "VQAResult", "VLMConfig",
    "TimestampEntry", "VideoTimestampIndex",
]
