"""
core/keyframe_extractor.py
==========================

Smart keyframe extraction from video files.

Strategies (applied in sequence then merged & deduplicated):
    1. Fixed-interval sampling  (every N seconds)
    2. Scene-change detection   (histogram / frame-diff)
    3. Motion peaks             (optional, via frame diff)

IMPROVED v2.0:
    - scene_change_score stored on each frame (0.0 → 1.0)
    - "major" vs "minor" scene changes classified by threshold
    - Every extracted frame stores a precise timestamp_s (float)
    - Configurable major_scene_threshold for "big" changes
    - Frame index → timestamp mapping exported for downstream use

Deduplication:
    - perceptual hash (aHash) distance
    - optional SSIM distance (if scikit-image available)

Returns a list of ExtractedFrame with precise (frame_index, timestamp_s,
output_path, kind, scene_change_score).

This module has only OpenCV as a hard dependency; everything else is optional.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

try:
    import cv2  # type: ignore
    import numpy as np  # type: ignore
    _CV2_OK = True
except ImportError:
    cv2 = None  # type: ignore
    np = None   # type: ignore
    _CV2_OK = False


# ---------------------------------------------------------------------------
# Public dataclass
# ---------------------------------------------------------------------------


@dataclass
class ExtractedFrame:
    index: int
    timestamp_s: float
    path: str
    kind: str               # "interval" | "scene_change" | "major_scene_change" | "motion_peak"
    width: int = 0
    height: int = 0
    scene_change_score: float = 0.0   # NEW: Bhattacharyya distance 0→1 (higher = more different)
    is_major_change: bool = False      # NEW: True when scene_change_score > major_scene_threshold
    prev_timestamp_s: Optional[float] = None  # NEW: timestamp of previous frame for delta calc


# ---------------------------------------------------------------------------
# Timestamp index — maps frame_index → timestamp_s for all video frames
# ---------------------------------------------------------------------------


@dataclass
class VideoTimestampIndex:
    """
    Lightweight index: frame_index → timestamp_s.
    Produced alongside keyframe extraction so the rest of the pipeline
    can always answer "what is the exact timestamp of frame N?"
    """
    video_id: str
    fps: float
    total_frames: int
    duration_s: float
    keyframe_timestamps: Dict[float, str] = field(default_factory=dict)
    # timestamp_s → kind ("interval" | "scene_change" | "major_scene_change")

    def frame_to_ts(self, frame_index: int) -> float:
        """Convert a frame index to a timestamp in seconds."""
        return frame_index / max(self.fps, 1.0)

    def ts_to_frame(self, timestamp_s: float) -> int:
        """Convert a timestamp in seconds to the nearest frame index."""
        return int(round(timestamp_s * self.fps))

    def nearest_keyframe_ts(self, timestamp_s: float) -> Optional[float]:
        """Return the nearest keyframe timestamp to the given time."""
        if not self.keyframe_timestamps:
            return None
        return min(self.keyframe_timestamps.keys(), key=lambda t: abs(t - timestamp_s))

    def keyframes_in_range(self, start_s: float, end_s: float) -> List[Tuple[float, str]]:
        """Return all keyframe (timestamp, kind) pairs in [start_s, end_s]."""
        return [
            (ts, kind)
            for ts, kind in sorted(self.keyframe_timestamps.items())
            if start_s <= ts <= end_s
        ]


# ---------------------------------------------------------------------------
# Perceptual hash
# ---------------------------------------------------------------------------


def _ahash(img_bgr, hash_size: int = 8) -> int:
    """Average hash. Returns integer bit vector."""
    if not _CV2_OK:
        return 0
    small = cv2.resize(img_bgr, (hash_size, hash_size),
                       interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    mean = gray.mean()
    bits = (gray > mean).flatten()
    h = 0
    for b in bits:
        h = (h << 1) | int(b)
    return h


def _hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


# ---------------------------------------------------------------------------
# Histogram comparison
# ---------------------------------------------------------------------------


def _compute_hist(frame_bgr) -> Optional[object]:
    """Compute 8x8x8 normalised BGR histogram."""
    if not _CV2_OK or frame_bgr is None:
        return None
    hist = cv2.calcHist(
        [frame_bgr], [0, 1, 2], None,
        [8, 8, 8], [0, 256, 0, 256, 0, 256]
    )
    cv2.normalize(hist, hist)
    return hist


def _hist_diff(h1, h2) -> float:
    """Bhattacharyya distance in [0, 1]. Higher = more different."""
    if h1 is None or h2 is None:
        return 0.0
    return float(cv2.compareHist(h1, h2, cv2.HISTCMP_BHATTACHARYYA))


# ---------------------------------------------------------------------------
# Main extractor
# ---------------------------------------------------------------------------


class KeyframeExtractor:
    """
    Extract keyframes from a video to individual JPG files.

    Usage:
        kex = KeyframeExtractor(output_dir="data/frames",
                                interval_s=3.0, max_frames=200)
        frames, ts_index = kex.extract("video.mp4", video_id="abc123")

    New in v2.0:
        - Returns (List[ExtractedFrame], VideoTimestampIndex)
        - ExtractedFrame has scene_change_score and is_major_change
        - major_scene_threshold controls what counts as a "big" change
          (default 0.55 — well above typical camera-cut threshold of 0.30)
        - Every extracted frame stores a float timestamp_s (not just int index)
    """

    def __init__(self,
                 output_dir: str = "data/frames",
                 interval_s: float = 3.0,
                 max_frames: int = 200,
                 scene_threshold: float = 0.30,
                 major_scene_threshold: float = 0.55,
                 dedup_phash_distance: int = 5,
                 min_frame_size_px: int = 64,
                 detect_scene_changes: bool = True,
                 jpeg_quality: int = 90):
        self.output_dir = output_dir
        self.interval_s = float(max(0.25, interval_s))
        self.max_frames = int(max(1, max_frames))
        self.scene_threshold = float(scene_threshold)
        self.major_scene_threshold = float(major_scene_threshold)
        self.dedup_phash_distance = int(dedup_phash_distance)
        self.min_frame_size_px = int(min_frame_size_px)
        self.detect_scene_changes = bool(detect_scene_changes)
        self.jpeg_quality = int(jpeg_quality)

        Path(self.output_dir).mkdir(parents=True, exist_ok=True)

    # ---------- public API --------------------------------------------------

    def extract(
        self,
        video_path: str,
        *,
        video_id: str,
    ) -> Tuple[List[ExtractedFrame], VideoTimestampIndex]:
        """
        Extract keyframes from video_path.

        Returns
        -------
        (frames, ts_index)
            frames    : List[ExtractedFrame] — one entry per saved keyframe
            ts_index  : VideoTimestampIndex  — lookup helpers for the whole video
        """
        if not _CV2_OK:
            raise RuntimeError(
                "OpenCV not available. Install with: `pip install opencv-python-headless`"
            )
        if not os.path.exists(video_path):
            raise FileNotFoundError(video_path)

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"cannot open video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration = total_frames / fps if fps > 0 else 0.0

        logger.info(
            "Extracting keyframes from %s (fps=%.2f, total=%d, dur=%.1fs)",
            video_path, fps, total_frames, duration,
        )

        step_frames = max(1, int(round(self.interval_s * fps)))

        out_dir = Path(self.output_dir) / video_id
        out_dir.mkdir(parents=True, exist_ok=True)

        extracted: List[ExtractedFrame] = []
        seen_hashes: List[int] = []
        ts_index = VideoTimestampIndex(
            video_id=video_id,
            fps=fps,
            total_frames=total_frames,
            duration_s=duration,
        )

        prev_hist = None
        prev_ts: Optional[float] = None
        frame_idx = -1
        next_interval_frame = 0
        kept = 0

        while kept < self.max_frames:
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            frame_idx += 1

            if (frame.shape[0] < self.min_frame_size_px
                    or frame.shape[1] < self.min_frame_size_px):
                continue

            ts = frame_idx / fps if fps > 0 else 0.0

            is_interval = (frame_idx >= next_interval_frame)
            is_scene_change = False
            is_major_change = False
            scene_score = 0.0

            # ---- Scene-change detection ------------------------------------
            curr_hist = _compute_hist(frame)
            if self.detect_scene_changes and prev_hist is not None:
                scene_score = _hist_diff(prev_hist, curr_hist)
                if scene_score > self.scene_threshold:
                    is_scene_change = True
                if scene_score > self.major_scene_threshold:
                    is_major_change = True

            prev_hist = curr_hist

            if not (is_interval or is_scene_change):
                continue

            # ---- Perceptual dedup -----------------------------------------
            h = _ahash(frame)
            if any(_hamming(h, seen) <= self.dedup_phash_distance
                   for seen in seen_hashes):
                if is_interval:
                    next_interval_frame = frame_idx + step_frames
                continue
            seen_hashes.append(h)

            # ---- Classify kind --------------------------------------------
            if is_major_change:
                kind = "major_scene_change"
            elif is_scene_change and not is_interval:
                kind = "scene_change"
            else:
                kind = "interval"

            # ---- Write to disk --------------------------------------------
            fname = (
                f"{video_id}"
                f"_f{frame_idx:07d}"
                f"_t{ts:010.3f}"
                f"_sc{scene_score:.3f}"
                f"_{kind}.jpg"
            )
            fpath = out_dir / fname
            cv2.imwrite(
                str(fpath), frame,
                [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality]
            )

            ef = ExtractedFrame(
                index=frame_idx,
                timestamp_s=ts,
                path=str(fpath.resolve()),   # ← always absolute: survives CWD changes
                kind=kind,
                width=int(frame.shape[1]),
                height=int(frame.shape[0]),
                scene_change_score=round(scene_score, 4),
                is_major_change=is_major_change,
                prev_timestamp_s=prev_ts,
            )
            extracted.append(ef)
            ts_index.keyframe_timestamps[ts] = kind
            kept += 1
            prev_ts = ts

            if is_interval:
                next_interval_frame = frame_idx + step_frames

        cap.release()

        n_major = sum(1 for f in extracted if f.is_major_change)
        n_scene = sum(1 for f in extracted if f.kind == "scene_change")
        n_interval = sum(1 for f in extracted if f.kind == "interval")

        logger.info(
            "Extracted %d keyframes: %d major_scene_change, %d scene_change, "
            "%d interval → %s",
            len(extracted), n_major, n_scene, n_interval, out_dir,
        )
        return extracted, ts_index


__all__ = ["KeyframeExtractor", "ExtractedFrame", "VideoTimestampIndex"]