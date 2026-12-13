"""Cached image/video creative review using Gemini's OpenAI-compatible endpoint."""
from __future__ import annotations

import base64
import hashlib
import json
import mimetypes
import threading
from pathlib import Path
from typing import Any

import cv2

from config import CACHE_DIR, DATASET_DIR, MODEL_CONFIG


class MediaIndexer:
    def __init__(self, router, cache_dir: Path = CACHE_DIR, dataset_dir: Path = DATASET_DIR):
        self.router = router
        self.cache_dir = Path(cache_dir)
        self.dataset_dir = Path(dataset_dir)
        self._cache_lock = threading.Lock()
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _video_frames(self, path: Path, segments: list[dict[str, Any]] | None = None) -> list[tuple[str, bytes]]:
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            return []
        fps = cap.get(cv2.CAP_PROP_FPS) or 1.0
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration_ms = int(frame_count / fps * 1000) if frame_count else 0
        selected = []
        segs = segments or []
        if segs:
            # Inspect the start of each high-retention segment, prioritizing segments with CTA events.
            ranked = sorted(segs, key=lambda s: ((s.get("cta_clicks") or 0), (s.get("playbacks_at_end") or 0)), reverse=True)
            for seg in ranked[:4]:
                start, end = int(seg["segment_start_ms"]), int(seg["segment_end_ms"])
                selected.append((min((start + end) // 2, max(duration_ms - 1, 0)), f"{start / 1000:.2f}s–{end / 1000:.2f}s"))
        if not selected:
            for ms in sorted(set([0, duration_ms // 3, (2 * duration_ms) // 3])):
                selected.append((ms, f"{ms / 1000:.2f}s"))
        frames: list[tuple[str, bytes]] = []
        seen = set()
        for ms, label in selected:
            if ms in seen:
                continue
            seen.add(ms)
            cap.set(cv2.CAP_PROP_POS_MSEC, ms)
            ok, frame = cap.read()
            if ok:
                ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 78])
                if ok:
                    frames.append((label, encoded.tobytes()))
        cap.release()
        return frames

    def inspect(self, media_path: str, ad_copy: str = "", cta: str = "", segments: list[dict[str, Any]] | None = None, case_id: str | None = None) -> dict[str, Any]:
        local = (self.dataset_dir / media_path).resolve()
        if not local.is_relative_to(self.dataset_dir.resolve()) or not local.exists():
            return {"status": "unavailable", "media_path": media_path, "detail": "Media file is missing or outside dataset/media."}
        is_video = local.suffix.lower() in {".mp4", ".mov", ".webm", ".avi"}
        frames = self._video_frames(local, segments) if is_video else [("image", local.read_bytes())]
        if not frames:
            return {"status": "unavailable", "media_path": media_path, "detail": "No frames could be decoded."}
        digest = hashlib.sha256(local.read_bytes() + json.dumps(segments or [], sort_keys=True).encode()).hexdigest()
        cache_file = self.cache_dir / f"media_{digest}.json"
        with self._cache_lock:
            if cache_file.exists():
                return json.loads(cache_file.read_text(encoding="utf-8"))
        if not MODEL_CONFIG["gemini"]["api_key"]:
            return {"status": "not_run", "media_path": media_path, "detail": "Set GEMINI_API_KEY before VLM inspection."}
        content: list[dict[str, Any]] = [{"type": "text", "text": f"Review this { 'video' if is_video else 'image' } creative for a marketing campaign. Identify visible product, opening scene/visual hierarchy, legible on-image copy, likely audience/placement fit, and an actionable test idea. Do not infer performance from appearance. Creative caption: {ad_copy}\nCTA label: {cta}. Frames are labeled with linked-video timestamps."}]
        for label, raw in frames:
            data = base64.b64encode(raw).decode("ascii")
            content.append({"type": "text", "text": f"Frame at {label}"})
            content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{data}"}})
        response = self.router.chat([{"role": "user", "content": content}], case_id=case_id, purpose="vision")
        text = response.choices[0].message.content or ""
        result = {"status": "inspected", "media_path": media_path, "media_type": "video" if is_video else "image", "frames": [label for label, _ in frames], "analysis": text}
        with self._cache_lock:
            temp = cache_file.with_suffix(".tmp")
            temp.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
            temp.replace(cache_file)
        return result
