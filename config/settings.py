from __future__ import annotations
from typing import List, Optional
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8",
        case_sensitive=False, extra="ignore",
    )

    # ── Application ───────────────────────────────────────────────────
    app_name: str = "Agentic Video Search"
    app_version: str = "3.0.0"
    environment: str = "development"
    debug: bool = True

    # ── API / CORS ────────────────────────────────────────────────────
    cors_origins: List[str] = Field(default_factory=lambda: ["*"])

    # ── Transcription / WhisperX ─────────────────────────────────────
    whisper_model: str = "medium"
    whisper_device: str = "cpu"
    whisper_compute_type: str = "int8"
    audio_dir: str = "data/audio"

    # ── Diarization / Pyannote ────────────────────────────────────────
    # BUG-3 FIX: disabled by default — it was taking 32 MINUTES on a 55s video.
    # Enable only when torchcodec is properly installed and you have GPU.
    # To re-enable: set PYANNOTE_ENABLED=true in your .env file.
    pyannote_enabled: bool = True
    pyannote_min_speakers: int = 1
    pyannote_max_speakers: int = 5           # reduced from 10 — more realistic
    hf_token: Optional[str] = None
    huggingface_token: Optional[str] = None

    # ── Storage (FAISS + BM25) ────────────────────────────────────────
    storage_dir: str = "data/faiss_store"
    faiss_index_type: str = "hnsw"
    faiss_hnsw_m: int = 32
    faiss_hnsw_ef_construction: int = 200
    faiss_hnsw_ef_search: int = 128
    faiss_nprobe: int = 10
    bge_dense_dim: int = 1024

    # Language-specific indexes
    faiss_language_indexes: List[str] = Field(
        default_factory=lambda: ["ar", "en", "fr"]
    )

    # BM25
    bm25_enabled: bool = True
    bm25_k1: float = 1.5
    bm25_b: float = 0.75

    # Score fusion
    rrf_k: int = 60
    fusion_ar_dense: float = 0.35
    fusion_ar_sparse: float = 0.65
    fusion_en_dense: float = 0.65
    fusion_en_sparse: float = 0.35
    fusion_fr_dense: float = 0.50
    fusion_fr_sparse: float = 0.50
    fusion_default_dense: float = 0.50
    fusion_default_sparse: float = 0.50

    # Score cache
    score_cache_size: int = 500
    score_cache_ttl: float = 1800.0

    # Snapshot
    snapshot_auto_save: bool = True
    snapshot_interval_chunks: int = 50

    # Embedding cache TTL
    # BUG ISSUE-6 FIX: was too short (0 valid, 420 expired in your log).
    # Embeddings of a video never change — 30 days is safe.
    embedding_cache_ttl_seconds: float = 2592000.0   # 30 days

    # ── Semantic Query Cache ──────────────────────────────────────────
    # Caches (video_id, question → answer) pairs using cosine similarity
    # so semantically-similar questions are answered instantly.
    query_cache_enabled: bool = True
    query_cache_similarity: float = 0.92   # cosine threshold (0-1)
    query_cache_max_entries: int = 10_000  # max entries before LRU eviction
    query_cache_ttl_days: float = 30.0     # 0 = never expire
    # If cosine score falls in [llm_fallback_threshold, similarity_threshold),
    # the LLM is asked to confirm semantic equivalence before returning a cache hit.
    # Set to 0.0 to disable LLM fallback entirely.
    query_cache_llm_fallback_threshold: float = 0.75

    # ── Qdrant (kept for backward compat, unused with FAISS) ─────────
    qdrant_mode: str = "local"
    qdrant_path: str = "data/qdrant"
    qdrant_host: str = "localhost"
    qdrant_port: int = 6333
    qdrant_collection: str = "video_chunks"
    qdrant_timeout: float = 30.0
    qdrant_prefer_grpc: bool = False

    # ── Embeddings / Search ───────────────────────────────────────────
    nomic_dense_dim: int = 768
    nomic_enabled: bool = True
    colbert_enabled: bool = True
    hyde_enabled: bool = True
    embedding_cache_enabled: bool = True

    # ── Chunking ──────────────────────────────────────────────────────
    chunking_semantic_enabled: bool = True
    chunking_max_words: int = 220
    chunking_min_words: int = 40
    chunking_overlap_seconds: float = 3.0
    chunking_max_duration_seconds: float = 35.0
    chunking_min_duration_seconds: float = 8.0
    chunking_split_on_speaker_change: bool = True
    chunking_merge_short_segments: bool = True
    chunking_max_gap_seconds: float = 1.5

    # ── Languages ─────────────────────────────────────────────────────
    supported_languages: List[str] = Field(
        default_factory=lambda: ["ar", "en", "fr", "es", "de", "it", "pt"]
    )
    default_language: str = "en"

    # ── Vision / OCR ──────────────────────────────────────────────────
    vision_enabled: bool = True
    vision_frame_interval_seconds: float = 3.0
    vision_max_frames: int = 200
    ocr_enabled: bool = True
    ocr_backend: str = "paddleocr"
    ocr_languages: List[str] = Field(default_factory=lambda: ["ar", "en", "fr"])

    # ── Vision-Language Model (VLM) ───────────────────────────────────
    # BUG-2 FIX: was "mock" effectively because vlm_backend was "ollama"
    # but moondream2 was not pulled. Now explicitly set + clear instructions.
    #
    # BEFORE RUNNING: execute this once in your terminal:
    #   ollama pull moondream2
    # moondream2 uses only ~2GB RAM, runs on CPU, no VRAM needed.
    vision_model_enabled: bool = True

    # Primary model: moondream2 — CPU-friendly, ~2GB, no VRAM needed.
    # Fallback: smolvlm:2.2b (also CPU-friendly, ~4GB RAM)
    vlm_primary_model: str = "moondream:latest"
    vlm_fallback_models: list = ["moondream:latest"]
    #vlm_fallback_models: List[str] = Field(
      #  default_factory=lambda: ["smolvlm:2.2b"]
    #)

    # BUG-2 FIX: "ollama" is the correct backend — NOT "mock".
    # The mock was triggered because Ollama had no vision model pulled.
    # Now that you set vlm_primary_model=moondream2, pull it first (see above).
    vlm_backend: str = "ollama"
    vlm_ollama_url: str = "http://localhost:11434"
    vlm_device: str = "auto"
    vlm_dtype: str = "auto"
    vlm_openai_base_url: str = ""
    vlm_openai_api_key: str = ""
    vlm_max_retries: int = 2
    vlm_timeout_s: float = 90.0     # moondream2 on CPU can be slow — give it time
    vlm_max_concurrency: int = 1    # CPU: process one frame at a time

    # Keyframe extraction
    vision_frame_interval_s: float = 5.0    # increased from 3s → fewer frames
    vision_scene_threshold: float = 0.30
    # Reduced max frames for CPU — 200 frames * moondream2 = very long
    # Set to 60 for CPU. Increase when you have GPU.
    vision_max_frames: int = 60

    # ── CLIP (multimodal embeddings) ──────────────────────────────────
    # BUG-2 FIX: CLIP_FORCE_MOCK must NOT be set in your .env file.
    # After running: pip install sentence-transformers
    # CLIP will load automatically. It is ~600MB, runs fine on CPU.
    #
    # IMPORTANT: make sure your .env file does NOT have:
    #   CLIP_FORCE_MOCK=true   ← DELETE THIS LINE from .env if it exists
    vlm_clip_enabled: bool = True
    vlm_clip_model: str = "sentence-transformers/clip-ViT-B-32"
    vlm_clip_dim: int = 512
    vlm_clip_device: str = "cpu"   # explicit cpu — no auto ambiguity

    # ── Visual CLIP persistent index ─────────────────────────────────
    visual_clip_collection_name: str = "visual_clip"
    visual_clip_store_dir: str = "data/faiss_store/visual_clip"
    visual_clip_faiss_index_type: str = "flat"
    visual_clip_rebuild_threshold: int = 100
    vision_batch_vqa_max_questions: int = 8

    # ── LLM ───────────────────────────────────────────────────────────
    ollama_base_url: str = "http://localhost:11434"
    ollama_chat_model: str = "qwen3.5:2b"
    ollama_vision_model: str = "moondream:latest"   # now properly set

    # ── Answering ─────────────────────────────────────────────────────
    answer_max_evidence: int = 4
    answer_max_context_chunks: int = 8
    answer_require_citations: bool = True

    # ── GraphRAG ─────────────────────────────────────────────────────
    graph_enabled: bool = True
    graph_store_dir: str = "data/graph_store"

    # BUG-1 FIX: reduced timeouts + split calls in graph_extractor.py v2.0
    graph_extraction_model: Optional[str] = None   # falls back to ollama_chat_model
    graph_extract_max_text_chars: int = 900         # FIX: reduced from 1500
    graph_extract_temperature: float = 0.1
    graph_extract_num_predict: int = 300            # FIX: reduced from 512
    graph_extract_timeout_s: int = 45               # FIX: entity timeout (was 90)
    graph_extract_relation_timeout_s: int = 60      # FIX: new — relation timeout
    graph_extract_use_heuristic_fallback: bool = True
    graph_max_entities_per_chunk: int = 10          # FIX: reduced from 12
    graph_max_relations_per_chunk: int = 8          # FIX: reduced from 10

    # Community detection
    # ISSUE-7 FIX: min_size=2 so communities work even on small graphs.
    graph_run_communities: bool = True
    graph_community_summarize: bool = True
    graph_max_communities: int = 50
    graph_community_min_size: int = 2              # FIX: was likely too high
    graph_extractor_max_workers: int = 1  # 3-4 sur CPU, plus si tu as un GPU costaud

    # Search
    graph_local_hops: int = 1
    graph_local_max_nodes: int = 25
    graph_global_top_k: int = 3
    graph_default_mode: str = "auto"

    # ── Properties ────────────────────────────────────────────────────

    @property
    def qdrant_url(self) -> str:
        if self.qdrant_mode == "local":
            return f"local://{self.qdrant_path}"
        return f"http://{self.qdrant_host}:{self.qdrant_port}"

    @property
    def effective_hf_token(self) -> Optional[str]:
        return self.hf_token or self.huggingface_token

    def get_fusion_weights(self, language: str) -> tuple:
        lang = language.lower()[:2]
        if lang == "ar":
            return self.fusion_ar_dense, self.fusion_ar_sparse
        elif lang == "en":
            return self.fusion_en_dense, self.fusion_en_sparse
        elif lang == "fr":
            return self.fusion_fr_dense, self.fusion_fr_sparse
        return self.fusion_default_dense, self.fusion_default_sparse


settings = Settings()
