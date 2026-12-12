"""On-demand lightweight FastAPI server for EmbeddingGemma 2 (OpenAI + Multimodal API)."""

from __future__ import annotations

import asyncio
import base64
import time
from contextlib import asynccontextmanager
from typing import Any, Literal, Optional, Union

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .engine import (
    BACKEND,
    DEFAULT_MODEL_ID,
    NATIVE_DIM,
    EmbeddingEngine,
    ModalityMode,
    MultimodalItem,
)
from .watch_v2 import InteractiveGPUGate, default_interactive_lock_path


class OpenAIEmbeddingRequest(BaseModel):
    input: Union[str, list[str], dict[str, Any], list[dict[str, Any]]]
    model: Optional[str] = None
    dimensions: Optional[int] = Field(default=None, ge=1, le=NATIVE_DIM)
    encoding_format: Literal["float", "base64"] = "float"
    task: Optional[str] = None
    titles: Optional[list[Optional[str]]] = None


class MultimodalItemPayload(BaseModel):
    text: Optional[str] = None
    images: list[str] = Field(default_factory=list)
    audio: list[str] = Field(default_factory=list)
    videos: list[str] = Field(default_factory=list)
    task: Optional[str] = None
    title: Optional[str] = None
    with_video_audio: bool = False


class MultimodalEmbeddingRequest(BaseModel):
    items: list[MultimodalItemPayload]
    dimensions: Optional[int] = Field(default=None, ge=1, le=NATIVE_DIM)
    encoding_format: Literal["float", "base64"] = "float"
    max_soft_tokens: Optional[int] = None
    fps: int = Field(default=1, ge=1, le=30)
    max_frames: int = Field(default=32, ge=1, le=128)
    add_timestamps: bool = False


class AudioProbeRequest(BaseModel):
    audio: Union[str, list[str]]
    en_threshold: Optional[float] = Field(default=None, ge=0.0, le=1.0)


class TextProbeRequest(BaseModel):
    text: Union[str, list[str]]
    en_threshold: Optional[float] = Field(default=None, ge=0.0, le=1.0)


def _encode_vector(vec: np.ndarray, fmt: str) -> Union[list[float], str]:
    arr = np.ascontiguousarray(vec, dtype=np.float32)
    if fmt == "base64":
        return base64.b64encode(arr.tobytes()).decode("ascii")
    return [float(x) for x in arr.tolist()]


def _parse_openai_item(raw: Any, default_task: Optional[str], title: Optional[str]) -> MultimodalItem:
    if isinstance(raw, str):
        return MultimodalItem(text=raw, task=default_task, title=title)
    if isinstance(raw, dict):
        # Support either our MultimodalItem schema or OpenAI content-part lists
        if "content" in raw and isinstance(raw["content"], list):
            texts: list[str] = []
            images: list[str] = []
            audio: list[str] = []
            videos: list[str] = []
            for part in raw["content"]:
                if not isinstance(part, dict):
                    continue
                ptype = part.get("type")
                if ptype == "text" and part.get("text"):
                    texts.append(str(part["text"]))
                elif ptype in ("image", "image_url"):
                    img = part.get("image") or part.get("path") or part.get("url")
                    if isinstance(part.get("image_url"), dict):
                        img = part["image_url"].get("url")
                    elif isinstance(part.get("image_url"), str):
                        img = part["image_url"]
                    if img:
                        images.append(str(img))
                        texts.append("<|image|>")
                elif ptype in ("audio", "input_audio"):
                    aud = part.get("audio") or part.get("path") or part.get("url")
                    if aud:
                        audio.append(str(aud))
                        texts.append("<|audio|>")
                elif ptype in ("video", "video_url"):
                    vid = part.get("video") or part.get("path") or part.get("url")
                    if vid:
                        videos.append(str(vid))
                        texts.append("<|video|>")
            return MultimodalItem(
                text=" ".join(texts) if texts else None,
                images=images,
                audio=audio,
                videos=videos,
                task=raw.get("task", default_task),
                title=raw.get("title", title),
                with_video_audio=bool(raw.get("with_video_audio", False)),
            )
        return MultimodalItem(
            text=raw.get("text"),
            images=list(raw.get("images") or ([] if not raw.get("image") else [raw["image"]])),
            audio=list(raw.get("audio") or []),
            videos=list(raw.get("videos") or ([] if not raw.get("video") else [raw["video"]])),
            task=raw.get("task", default_task),
            title=raw.get("title", title),
            with_video_audio=bool(raw.get("with_video_audio", False)),
        )
    raise ValueError(f"Unsupported embedding input type: {type(raw).__name__}")


def create_app(
    *,
    model_id: Optional[str] = None,
    mode: Optional[ModalityMode] = None,
    preload: bool = False,
    idle_timeout: int = 300,
    auto_upgrade: bool = True,
    gpu_gate: Optional[InteractiveGPUGate] = None,
) -> FastAPI:
    """Create the FastAPI app for local EmbeddingGemma 2 inference."""
    engine = EmbeddingEngine(
        model_id=model_id or DEFAULT_MODEL_ID,
        mode=mode if preload else None,
        auto_upgrade=auto_upgrade,
    )
    gate = gpu_gate if gpu_gate is not None else InteractiveGPUGate(default_interactive_lock_path())

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        stop_event = asyncio.Event()

        async def idle_watcher() -> None:
            while not stop_event.is_set():
                try:
                    await asyncio.wait_for(stop_event.wait(), timeout=15.0)
                except asyncio.TimeoutError:
                    pass
                if (
                    idle_timeout > 0
                    and engine.is_loaded
                    and engine.last_used_at > 0
                    and (time.monotonic() - engine.last_used_at) >= idle_timeout
                ):
                    engine.unload(keep_tokenizer=True)

        watcher_task = asyncio.create_task(idle_watcher()) if idle_timeout > 0 else None
        try:
            yield
        finally:
            stop_event.set()
            if watcher_task is not None:
                watcher_task.cancel()
            engine.unload()

    app = FastAPI(
        title="egemma2-engine",
        description="Local multimodal embeddings server powered by EmbeddingGemma 2 (MLX or PyTorch backend)",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.engine = engine
    app.state.gpu_gate = gate

    @app.get("/health")
    async def health() -> dict[str, Any]:
        stats = engine.memory_stats()
        stats["status"] = "ok"
        stats["idle_timeout_seconds"] = idle_timeout
        return stats

    @app.get("/v1/models")
    async def list_models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [
                {
                    "id": engine.model_id,
                    "object": "model",
                    "owned_by": f"local-{BACKEND}",
                    "capabilities": ["text", "code", "image", "audio", "video", "multimodal"],
                    "dimensions": [128, 256, 512, 768],
                }
            ],
        }

    @app.post("/v1/unload")
    async def unload_model() -> dict[str, Any]:
        engine.unload(keep_tokenizer=True)
        return {"status": "unloaded", **engine.memory_stats()}

    @app.post("/v1/embeddings")
    async def openai_embeddings(req: OpenAIEmbeddingRequest) -> dict[str, Any]:
        t0 = time.perf_counter()
        raw_inputs = req.input if isinstance(req.input, list) else [req.input]
        if not raw_inputs:
            raise HTTPException(status_code=400, detail="`input` must not be empty.")

        try:
            with gate.interactive():
                if all(isinstance(x, str) for x in raw_inputs):
                    vecs = await asyncio.to_thread(
                        engine.embed_texts,
                        raw_inputs,  # type: ignore[arg-type]
                        task=req.task,
                        titles=req.titles,
                        dim=req.dimensions,
                    )
                else:
                    items = [
                        _parse_openai_item(
                            raw,
                            default_task=req.task,
                            title=req.titles[i] if req.titles and i < len(req.titles) else None,
                        )
                        for i, raw in enumerate(raw_inputs)
                    ]
                    vecs = await asyncio.to_thread(
                        engine.embed_items,
                        items,
                        dim=req.dimensions,
                    )
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        return {
            "object": "list",
            "data": [
                {
                    "object": "embedding",
                    "index": idx,
                    "embedding": _encode_vector(vecs[idx], req.encoding_format),
                }
                for idx in range(vecs.shape[0])
            ],
            "model": req.model or engine.model_id,
            "dimensions": int(vecs.shape[1]),
            "active_mode": engine.active_mode,
            "elapsed_ms": elapsed_ms,
            "usage": {"prompt_tokens": 0, "total_tokens": 0},
        }

    @app.post("/v1/embeddings/multimodal")
    async def multimodal_embeddings(req: MultimodalEmbeddingRequest) -> dict[str, Any]:
        t0 = time.perf_counter()
        if not req.items:
            raise HTTPException(status_code=400, detail="`items` must not be empty.")

        items = [
            MultimodalItem(
                text=it.text,
                images=it.images,
                audio=it.audio,
                videos=it.videos,
                task=it.task,
                title=it.title,
                with_video_audio=it.with_video_audio,
            )
            for it in req.items
        ]
        try:
            with gate.interactive():
                vecs = await asyncio.to_thread(
                    engine.embed_items,
                    items,
                    dim=req.dimensions,
                    max_soft_tokens=req.max_soft_tokens,
                    fps=req.fps,
                    max_frames=req.max_frames,
                    add_timestamps=req.add_timestamps,
                )
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        item_probes = engine.last_item_audio_probes
        item_text_probes = engine.last_item_text_probes
        data_rows: list[dict[str, Any]] = []
        for idx in range(vecs.shape[0]):
            row: dict[str, Any] = {
                "object": "embedding",
                "index": idx,
                "embedding": _encode_vector(vecs[idx], req.encoding_format),
            }
            if idx < len(item_probes) and item_probes[idx]:
                row["audio_probe"] = (
                    item_probes[idx][0].to_dict()
                    if len(item_probes[idx]) == 1
                    else [p.to_dict() for p in item_probes[idx]]
                )
            if idx < len(item_text_probes) and item_text_probes[idx] is not None:
                row["text_probe"] = item_text_probes[idx].to_dict()
            data_rows.append(row)

        return {
            "object": "list",
            "data": data_rows,
            "model": engine.model_id,
            "dimensions": int(vecs.shape[1]),
            "active_mode": engine.active_mode,
            "elapsed_ms": elapsed_ms,
        }

    @app.post("/v1/audio/probe")
    async def audio_probe(req: AudioProbeRequest) -> dict[str, Any]:
        t0 = time.perf_counter()
        sources = req.audio if isinstance(req.audio, list) else [req.audio]
        if not sources:
            raise HTTPException(status_code=400, detail="`audio` must not be empty.")
        try:
            with gate.interactive():
                probes = await asyncio.to_thread(
                    engine.classify_audio,
                    sources,
                    en_threshold=req.en_threshold,
                )
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        return {
            "object": "list",
            "data": [{"index": idx, **p.to_dict()} for idx, p in enumerate(probes)],
            "model": engine.model_id,
            "active_mode": engine.active_mode,
            "elapsed_ms": elapsed_ms,
        }

    @app.post("/v1/text/probe")
    async def text_probe(req: TextProbeRequest) -> dict[str, Any]:
        t0 = time.perf_counter()
        texts = req.text if isinstance(req.text, list) else [req.text]
        if not texts:
            raise HTTPException(status_code=400, detail="`text` must not be empty.")
        try:
            with gate.interactive():
                probes = await asyncio.to_thread(
                    engine.classify_text,
                    texts,
                    en_threshold=req.en_threshold,
                )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        return {
            "object": "list",
            "data": [{"index": idx, **p.to_dict()} for idx, p in enumerate(probes)],
            "model": engine.model_id,
            "active_mode": engine.active_mode,
            "elapsed_ms": elapsed_ms,
        }

    return app
