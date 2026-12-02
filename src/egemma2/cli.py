"""Command-line interface for the ultralight EmbeddingGemma 2 multimodal engine."""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Optional, Sequence

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

import numpy as np

from .engine import (
    DEFAULT_MODEL_ID,
    MODEL_ALIASES,
    MRL_DIMS,
    NATIVE_DIM,
    TASK_PROMPTS,
    EmbeddingEngine,
    ModalityMode,
    MultimodalItem,
    resolve_model_id,
)
from .store import DEFAULT_DB_PATH, VectorStore, discover_files, file_sha256


def _add_common_model_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL_ID,
        help=f"HF model ID, local path, or alias ({', '.join(MODEL_ALIASES)}). Default: {DEFAULT_MODEL_ID}",
    )
    parser.add_argument(
        "--dim",
        type=int,
        default=NATIVE_DIM,
        help=f"Matryoshka output dimension (recommended: {', '.join(map(str, MRL_DIMS))}). Default: {NATIVE_DIM}",
    )


def _add_media_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--max-soft-tokens",
        type=int,
        default=None,
        choices=[70, 140, 280, 560, 1120],
        help="Vision soft-token budget per image/frame (default: 280 image / 140 video).",
    )
    parser.add_argument("--fps", type=int, default=1, help="Video sampling FPS (default: 1).")
    parser.add_argument(
        "--max-frames", type=int, default=32, help="Max sampled frames per video (default: 32)."
    )
    parser.add_argument(
        "--add-timestamps",
        action="store_true",
        help="Include frame timestamps when embedding video.",
    )
    parser.add_argument(
        "--with-audio",
        action="store_true",
        help="Also embed the audio track when embedding a video file.",
    )


def _cmd_pull(args: argparse.Namespace) -> int:
    from mlx_vlm.utils import get_model_path

    model_id = resolve_model_id(args.model)
    t0 = time.perf_counter()
    print(f"Downloading / verifying {model_id} ...", file=sys.stderr)
    path = get_model_path(model_id)
    total_bytes = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    elapsed = time.perf_counter() - t0
    print(
        json.dumps(
            {
                "model_id": model_id,
                "local_path": str(path),
                "size_mb": round(total_bytes / (1024 * 1024), 2),
                "elapsed_seconds": round(elapsed, 2),
            },
            indent=2,
        )
    )
    return 0


def _cmd_info(args: argparse.Namespace) -> int:
    import mlx.core as mx

    model_id = resolve_model_id(args.model)
    hf_cache = Path.home() / ".cache" / "huggingface" / "hub"
    repo_slug = "models--" + model_id.replace("/", "--")
    cached_dir = hf_cache / repo_slug
    cached = cached_dir.exists()
    cached_mb = (
        round(
            sum(
                p.stat().st_size
                for p in cached_dir.rglob("*")
                if p.is_file() and not p.is_symlink()
            )
            / (1024 * 1024),
            2,
        )
        if cached
        else 0.0
    )

    db_path = Path(args.db).expanduser().resolve()
    index_stats = None
    if db_path.exists():
        with VectorStore(db_path) as store:
            index_stats = store.stats()

    payload = {
        "engine": "egemma2-engine",
        "backend": f"Apple MLX ({mx.default_device()})",
        "platform": f"{platform.system()} {platform.machine()}",
        "ffmpeg": shutil.which("ffmpeg"),
        "default_model": model_id,
        "model_cached": cached,
        "cached_size_mb": cached_mb,
        "model_aliases": MODEL_ALIASES,
        "mrl_dimensions": list(MRL_DIMS),
        "modality_modes": {
            "text_probe_only": "Early-exit L02 text classifier only (~158 MB RAM in 8-bit)",
            "text": "Text & code only (~280 MB RAM in 8-bit)",
            "vision": "Text + images + video (~620 MB RAM in 8-bit)",
            "audio": "Text + audio (~880 MB RAM in 8-bit)",
            "all": "Full multimodal: text, code, image, video, audio (~1.23 GB RAM in 8-bit)",
        },
        "tasks": sorted(TASK_PROMPTS.keys()),
        "index": index_stats,
    }
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_embed(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    engine = EmbeddingEngine(model_id=args.model)

    try:
        has_media = bool(args.image or args.audio or args.video)
        if args.file:
            vecs_list: list[np.ndarray] = []
            meta_list: list[dict[str, Any]] = []
            for fpath in args.file:
                vec, modality, preview = engine.embed_file(
                    fpath,
                    task=args.task,
                    dim=args.dim,
                    max_soft_tokens=args.max_soft_tokens,
                    fps=args.fps,
                    max_frames=args.max_frames,
                    with_audio=args.with_audio,
                )
                vecs_list.append(vec)
                entry: dict[str, Any] = {
                    "file": str(Path(fpath).expanduser().resolve()),
                    "modality": modality,
                    "preview": preview,
                }
                if engine.last_audio_probes:
                    entry["audio_probe"] = (
                        engine.last_audio_probes[0].to_dict()
                        if len(engine.last_audio_probes) == 1
                        else [p.to_dict() for p in engine.last_audio_probes]
                    )
                if engine.last_text_probes:
                    entry["text_probe"] = engine.last_text_probes[0].to_dict()
                meta_list.append(entry)
            vecs = np.vstack(vecs_list)
        elif has_media:
            text_val = " ".join(args.text) if args.text else None
            item = MultimodalItem(
                text=text_val,
                images=args.image or [],
                audio=args.audio or [],
                videos=args.video or [],
                task=args.task,
                title=args.title,
                with_video_audio=args.with_audio,
            )
            vecs = engine.embed_items(
                [item],
                dim=args.dim,
                max_soft_tokens=args.max_soft_tokens,
                fps=args.fps,
                max_frames=args.max_frames,
                add_timestamps=args.add_timestamps,
            )
            item_meta: dict[str, Any] = {"modality": "multimodal" if text_val else item.required_mode()}
            if engine.last_audio_probes:
                item_meta["audio_probe"] = (
                    engine.last_audio_probes[0].to_dict()
                    if len(engine.last_audio_probes) == 1
                    else [p.to_dict() for p in engine.last_audio_probes]
                )
            if engine.last_text_probes:
                item_meta["text_probe"] = engine.last_text_probes[0].to_dict()
            meta_list = [item_meta]
        else:
            texts = list(args.text or [])
            if not texts and not sys.stdin.isatty():
                stdin_text = sys.stdin.read().strip()
                if stdin_text:
                    texts = [stdin_text]
            if not texts:
                print("Error: provide text, --file, --image, --audio, or --video.", file=sys.stderr)
                return 2
            titles = [args.title] * len(texts) if args.title is not None else None
            vecs = engine.embed_texts(texts, task=args.task, titles=titles, dim=args.dim)
            text_probes = engine.last_text_probes
            meta_list = []
            for idx_t, t in enumerate(texts):
                row_meta: dict[str, Any] = {"modality": "text", "chars": len(t)}
                if idx_t < len(text_probes):
                    row_meta["text_probe"] = text_probes[idx_t].to_dict()
                meta_list.append(row_meta)

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        mem = engine.memory_stats()

        if args.out:
            out_path = Path(args.out).expanduser()
            np.save(out_path, vecs)
            print(
                json.dumps(
                    {
                        "saved": str(out_path.resolve()),
                        "shape": list(vecs.shape),
                        "dtype": str(vecs.dtype),
                        "model": engine.model_id,
                        "active_mode": engine.active_mode,
                        "elapsed_ms": elapsed_ms,
                        "mlx_peak_mb": mem["mlx_peak_mb"],
                    },
                    indent=2,
                )
            )
            return 0

        if args.summary:
            output = {
                "model": engine.model_id,
                "active_mode": engine.active_mode,
                "shape": list(vecs.shape),
                "elapsed_ms": elapsed_ms,
                "mlx_peak_mb": mem["mlx_peak_mb"],
                "norms": [round(float(np.linalg.norm(v)), 6) for v in vecs],
                "preview_first_8": [[round(float(x), 5) for x in v[:8]] for v in vecs],
                "items": meta_list,
            }
        else:
            output = {
                "model": engine.model_id,
                "active_mode": engine.active_mode,
                "dimensions": int(vecs.shape[1]),
                "elapsed_ms": elapsed_ms,
                "embeddings": vecs.tolist(),
                "items": meta_list,
            }
        print(json.dumps(output, indent=2 if args.pretty else None))
        return 0
    finally:
        engine.unload()


def _cmd_similarity(args: argparse.Namespace) -> int:
    queries: list[tuple[str, MultimodalItem]] = []
    for q in args.query or []:
        queries.append((f"text:{q[:40]}", MultimodalItem(text=q, task=args.query_task)))
    for img in args.query_image or []:
        queries.append((f"image:{Path(img).name}", MultimodalItem(images=[img])))
    for aud in args.query_audio or []:
        queries.append((f"audio:{Path(aud).name}", MultimodalItem(audio=[aud])))
    for vid in args.query_video or []:
        queries.append((f"video:{Path(vid).name}", MultimodalItem(videos=[vid], with_video_audio=args.with_audio)))

    candidates: list[tuple[str, MultimodalItem]] = []
    for doc in args.doc or []:
        candidates.append((f"doc:{doc[:40]}", MultimodalItem(text=doc, task=args.doc_task)))
    for img in args.image or []:
        candidates.append((f"image:{Path(img).name}", MultimodalItem(images=[img])))
    for aud in args.audio or []:
        candidates.append((f"audio:{Path(aud).name}", MultimodalItem(audio=[aud])))
    for vid in args.video or []:
        candidates.append((f"video:{Path(vid).name}", MultimodalItem(videos=[vid], with_video_audio=args.with_audio)))

    if not queries or not candidates:
        print("Error: provide at least one query (-q/--query-image/...) and one candidate (-d/--image/--audio/--video).", file=sys.stderr)
        return 2

    engine = EmbeddingEngine(model_id=args.model)
    try:
        t0 = time.perf_counter()
        all_items = [it for _, it in queries] + [it for _, it in candidates]
        vecs = engine.embed_items(
            all_items,
            dim=args.dim,
            max_soft_tokens=args.max_soft_tokens,
            fps=args.fps,
            max_frames=args.max_frames,
            add_timestamps=args.add_timestamps,
        )
        q_vecs = vecs[: len(queries)]
        c_vecs = vecs[len(queries) :]
        matrix = (q_vecs @ c_vecs.T).tolist()
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)

        if args.json:
            print(
                json.dumps(
                    {
                        "model": engine.model_id,
                        "dimensions": args.dim,
                        "active_mode": engine.active_mode,
                        "elapsed_ms": elapsed_ms,
                        "queries": [lbl for lbl, _ in queries],
                        "candidates": [lbl for lbl, _ in candidates],
                        "scores": [[round(s, 4) for s in row] for row in matrix],
                    },
                    indent=2,
                )
            )
            return 0

        print(f"Model: {engine.model_id} | dim={args.dim} | mode={engine.active_mode} | {elapsed_ms} ms\n")
        for qi, (qlbl, _) in enumerate(queries):
            print(f"Query: {qlbl}")
            ranked = sorted(
                [(matrix[qi][ci], clbl) for ci, (clbl, _) in enumerate(candidates)],
                reverse=True,
            )
            for score, clbl in ranked:
                print(f"  {score:+.4f}  {clbl}")
            print()
        return 0
    finally:
        engine.unload()


def _cmd_index(args: argparse.Namespace) -> int:
    mod_filter = (
        {m.strip().lower() for m in args.modalities.split(",") if m.strip()}
        if args.modalities
        else None
    )
    files = discover_files(
        [Path(p) for p in args.paths],
        recursive=not args.no_recursive,
        modalities=mod_filter,
    )
    if not files:
        print("No supported files found.", file=sys.stderr)
        return 1

    model_id = resolve_model_id(args.model)

    # Determine minimal modality mode required for files that actually need embedding
    with VectorStore(args.db) as store:
        store.ensure_compatible(model_id, args.dim)

        to_embed: list[tuple[Path, str, str]] = []
        skipped = 0
        for path, modality in files:
            digest = file_sha256(path)
            if not args.force and store.get_hash(str(path)) == digest:
                skipped += 1
                continue
            to_embed.append((path, modality, digest))

        if not to_embed:
            print(json.dumps({"indexed": 0, "skipped_unchanged": skipped, **store.stats()}, indent=2))
            return 0

        mods_needed = {m for _, m, _ in to_embed}
        needs_vision = bool(mods_needed & {"image", "video"})
        needs_audio = bool(mods_needed & {"audio"}) or (args.with_audio and "video" in mods_needed)
        if needs_vision and needs_audio:
            initial_mode: ModalityMode = "all"
        elif needs_vision:
            initial_mode = "vision"
        elif needs_audio:
            initial_mode = "audio"
        else:
            initial_mode = "text"

        t0 = time.perf_counter()
        engine = EmbeddingEngine(model_id=model_id, mode=initial_mode)
        indexed = 0
        errors: list[dict[str, str]] = []
        try:
            for i, (path, modality, digest) in enumerate(to_embed, start=1):
                try:
                    vec, detected_mod, preview = engine.embed_file(
                        path,
                        dim=args.dim,
                        max_soft_tokens=args.max_soft_tokens,
                        fps=args.fps,
                        max_frames=args.max_frames,
                        with_audio=args.with_audio,
                    )
                    file_meta: dict[str, Any] = {
                        "size_bytes": path.stat().st_size,
                        "mtime": path.stat().st_mtime,
                    }
                    if detected_mod in ("text", "code") and engine.last_text_probes:
                        file_meta["text_probe"] = engine.last_text_probes[0].to_dict()
                    if detected_mod in ("audio", "video") and engine.last_audio_probes:
                        file_meta["audio_probe"] = (
                            engine.last_audio_probes[0].to_dict()
                            if len(engine.last_audio_probes) == 1
                            else [p.to_dict() for p in engine.last_audio_probes]
                        )
                    store.upsert(
                        item_id=str(path),
                        embedding=vec,
                        modality=detected_mod,
                        source_path=str(path),
                        title=path.name,
                        preview=preview,
                        sha256=digest,
                        metadata=file_meta,
                        storage_dtype=args.storage_dtype,
                    )
                    indexed += 1
                    if not args.quiet:
                        print(f"[{i}/{len(to_embed)}] {detected_mod:6s} {path.name}", file=sys.stderr)
                except Exception as exc:
                    errors.append({"file": str(path), "error": str(exc)})
                    print(f"[{i}/{len(to_embed)}] ERROR  {path.name}: {exc}", file=sys.stderr)

            elapsed = round(time.perf_counter() - t0, 2)
            mem = engine.memory_stats()
        finally:
            engine.unload()

        result = {
            "indexed": indexed,
            "skipped_unchanged": skipped,
            "errors": errors,
            "elapsed_seconds": elapsed,
            "mlx_peak_mb": mem["mlx_peak_mb"],
            **store.stats(),
        }
        print(json.dumps(result, indent=2))
        return 0 if not errors else 1


def _cmd_search(args: argparse.Namespace) -> int:
    db_path = Path(args.db).expanduser().resolve()
    if not db_path.exists():
        print(f"Error: index database not found at {db_path}. Run `egemma2 index <paths>` first.", file=sys.stderr)
        return 2

    with VectorStore(db_path) as store:
        meta = store.get_meta()
        model_id = args.model or meta.get("model_id") or DEFAULT_MODEL_ID
        dim = args.dim or (int(meta["dim"]) if "dim" in meta else NATIVE_DIM)

        query_text = " ".join(args.query) if args.query else None
        has_media = bool(args.image or args.audio or args.video)
        if not query_text and not has_media:
            print("Error: provide a query string or --image / --audio / --video.", file=sys.stderr)
            return 2

        t0 = time.perf_counter()
        engine = EmbeddingEngine(model_id=model_id)
        try:
            if has_media:
                item = MultimodalItem(
                    text=query_text,
                    images=[args.image] if args.image else [],
                    audio=[args.audio] if args.audio else [],
                    videos=[args.video] if args.video else [],
                    task=args.task,
                    with_video_audio=args.with_audio,
                )
                q_vec = engine.embed_items(
                    [item],
                    dim=dim,
                    max_soft_tokens=args.max_soft_tokens,
                    fps=args.fps,
                    max_frames=args.max_frames,
                )[0]
            else:
                q_vec = engine.embed_texts(
                    [query_text or ""],
                    task=args.task or "SearchQuery",
                    dim=dim,
                )[0]
        finally:
            engine.unload()

        mod_filter = (
            [m.strip().lower() for m in args.modality.split(",") if m.strip()]
            if args.modality
            else None
        )
        lang_filter = (
            [lg.strip().lower() for lg in args.lang.split(",") if lg.strip()]
            if args.lang
            else None
        )
        role_filter = (
            [r.strip().lower() for r in args.role.split(",") if r.strip()]
            if args.role
            else None
        )
        hits = store.search(
            q_vec,
            top_k=args.top_k,
            modalities=mod_filter,
            languages=lang_filter,
            roles=role_filter,
            exclude_noise=args.exclude_noise,
            confident_only=args.confident_only,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)

        def _hit_json(rank_idx: int, hit: Any) -> dict[str, Any]:
            row: dict[str, Any] = {
                "rank": rank_idx,
                "score": round(hit.score, 4),
                "modality": hit.modality,
                "title": hit.title,
                "source_path": hit.source_path,
                "preview": hit.preview,
            }
            if "text_probe" in hit.metadata:
                row["text_probe"] = hit.metadata["text_probe"]
            if "audio_probe" in hit.metadata:
                row["audio_probe"] = hit.metadata["audio_probe"]
            return row

        if args.json:
            print(
                json.dumps(
                    {
                        "elapsed_ms": elapsed_ms,
                        "dim": dim,
                        "hits": [_hit_json(idx, h) for idx, h in enumerate(hits, start=1)],
                    },
                    indent=2,
                )
            )
            return 0

        if not hits:
            print("No matching items found.")
            return 0

        print(f"Top {len(hits)} matches ({elapsed_ms} ms, dim={dim}):\n")
        for idx, h in enumerate(hits, start=1):
            tag = h.modality
            tp = h.metadata.get("text_probe")
            ap = h.metadata.get("audio_probe")
            if isinstance(tp, dict):
                parts = [tp.get("label") or "?"]
                if tp.get("content_role"):
                    parts.append(str(tp["content_role"]))
                tag = f"{h.modality} | {', '.join(parts)}"
            elif isinstance(ap, dict) and ap.get("label"):
                tag = f"{h.modality} | {ap['label']}"
            print(f"{idx:2d}. [{h.score:+.4f}] ({tag}) {h.source_path or h.id}")
            if h.preview:
                print(f"    {h.preview[:120]}")
        return 0


def _cmd_probe_audio(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    engine = EmbeddingEngine(model_id=args.model)
    try:
        probes = engine.classify_audio(args.audio, en_threshold=args.threshold)
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        mem = engine.memory_stats()
    finally:
        engine.unload()

    items = [
        {"audio": str(Path(src).expanduser().resolve()) if Path(src).expanduser().exists() else str(src), **pr.to_dict()}
        for src, pr in zip(args.audio, probes)
    ]
    if args.json:
        print(
            json.dumps(
                {
                    "model": engine.model_id,
                    "elapsed_ms": elapsed_ms,
                    "mlx_peak_mb": mem["mlx_peak_mb"],
                    "items": items,
                },
                indent=2,
            )
        )
        return 0

    print(f"Audio Probe ({engine.model_id}::audio_tower | {elapsed_ms} ms | peak {mem['mlx_peak_mb']} MB)\n")
    for row in items:
        gate_str = "EN_ONLY" if row["is_pure_english_speech"] else (
            "HAS_EN" if row["has_english_speech"] else "NO_EN"
        )
        notes = []
        if row["is_silence"]:
            notes.append("silence")
        if row["has_speech"] and not row["language_confident"]:
            notes.append("language unsure")
        if row["has_music"]:
            notes.append("music")
        note_str = f" ({', '.join(notes)})" if notes else ""
        name = Path(row["audio"]).name
        print(
            f"  {row['label']:13s} [{gate_str:7s}] "
            f"p_en={row['p_en_speech']:.3f} p_other={row['p_other_speech']:.3f} p_non={row['p_non_speech']:.3f}"
            f" p_music={row['p_music']:.3f}{note_str}  {name}"
        )
    return 0


def _cmd_probe_text(args: argparse.Namespace) -> int:
    sources: list[tuple[str, str]] = []
    for t in args.text or []:
        sources.append((repr(t[:48]), t))
    for fp in args.file or []:
        p = Path(fp).expanduser().resolve()
        if not p.is_file():
            print(f"Error: file not found: {fp}", file=sys.stderr)
            return 2
        sources.append((p.name, p.read_text(encoding="utf-8", errors="replace")[: args.max_chars]))
    if not sources and not sys.stdin.isatty():
        stdin_text = sys.stdin.read()
        if stdin_text:
            sources.append(("stdin", stdin_text[: args.max_chars]))
    if not sources:
        print("Error: provide text strings, --file paths, or stdin.", file=sys.stderr)
        return 2

    t0 = time.perf_counter()
    engine = EmbeddingEngine(model_id=args.model)
    try:
        probes = engine.classify_text(
            [txt for _, txt in sources],
            en_threshold=args.threshold,
            mask_social_wrappers=args.mask_social,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        mem = engine.memory_stats()
    finally:
        engine.unload()

    items = [
        {"input": lbl, **pr.to_dict()}
        for (lbl, _), pr in zip(sources, probes, strict=True)
    ]
    if args.json:
        print(
            json.dumps(
                {
                    "model": engine.model_id,
                    "active_mode": mem["active_mode"],
                    "elapsed_ms": elapsed_ms,
                    "mlx_peak_mb": mem["mlx_peak_mb"],
                    "items": items,
                },
                indent=2,
            )
        )
        return 0

    print(f"Text Probe ({engine.model_id}::L02 | {elapsed_ms} ms | peak {mem['mlx_peak_mb']} MB)\n")
    for row in items:
        gate_str = "EN_ONLY" if row["is_pure_english_prose"] else (
            "HAS_EN" if row["has_english_prose"] else "NO_EN"
        )
        role_str = row.get("content_role") or "-"
        notes = []
        if row["is_empty"]:
            notes.append("empty")
        if row["has_prose"] and row["label"] not in ("code", "noise") and not row["language_confident"]:
            notes.append("language unsure")
        if row["is_bilingual"]:
            notes.append("bilingual:" + ",".join(row["detected_languages"]))
        if row["has_code"] and row["label"] != "code":
            notes.append("has_code")
        note_str = f" ({', '.join(notes)})" if notes else ""
        print(
            f"  {row['label']:11s} {role_str:11s} [{gate_str:7s}] "
            f"p_en={row['p_en']:.3f} p_other={row['p_other_lang']:.3f} "
            f"p_code={row['p_code']:.3f} p_noise={row['p_noise']:.3f}{note_str}  {row['input']}"
        )
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn
    from .server import create_app

    app = create_app(
        model_id=args.model,
        mode=args.mode,
        preload=args.preload,
        idle_timeout=args.idle_timeout,
        auto_upgrade=not args.strict_mode,
    )
    print(
        f"Starting egemma2 server on http://{args.host}:{args.port} "
        f"(model={resolve_model_id(args.model)}, preload={args.preload}, "
        f"idle_timeout={args.idle_timeout}s)",
        file=sys.stderr,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="egemma2",
        description="Ultralight local Apple Silicon (MLX) multimodal embeddings engine powered by EmbeddingGemma 2.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # pull
    p_pull = sub.add_parser("pull", help="Pre-download EmbeddingGemma 2 weights into local cache.")
    p_pull.add_argument("--model", default=DEFAULT_MODEL_ID, help="Model ID or alias (8bit, bf16, 6bit, ...).")
    p_pull.set_defaults(func=_cmd_pull)

    # info
    p_info = sub.add_parser("info", help="Show hardware backend, cached model status, and index stats.")
    p_info.add_argument("--model", default=DEFAULT_MODEL_ID)
    p_info.add_argument("--db", default=str(DEFAULT_DB_PATH))
    p_info.set_defaults(func=_cmd_info)

    # embed
    p_embed = sub.add_parser("embed", help="Embed text, code, images, audio, video, or interleaved inputs.")
    _add_common_model_args(p_embed)
    _add_media_args(p_embed)
    p_embed.add_argument("text", nargs="*", help="Text or code string(s) to embed.")
    p_embed.add_argument("--task", default=None, help="Task prefix (SearchQuery, Document, CodeRetrieval, ...).")
    p_embed.add_argument("--title", default=None, help="Document title (`title: {title} | text: ...`).")
    p_embed.add_argument("--image", action="append", help="Image path/URL (repeatable for interleaved input).")
    p_embed.add_argument("--audio", action="append", help="Audio path/URL (repeatable).")
    p_embed.add_argument("--video", action="append", help="Video path/URL (repeatable).")
    p_embed.add_argument("--file", action="append", help="Auto-detect and embed local file(s) by extension.")
    p_embed.add_argument("--out", default=None, help="Save resulting embeddings matrix as a .npy file.")
    p_embed.add_argument("--summary", action="store_true", help="Print compact metadata + preview instead of full vector.")
    p_embed.add_argument("--pretty", action="store_true", help="Pretty-print JSON output.")
    p_embed.set_defaults(func=_cmd_embed)

    # similarity
    p_sim = sub.add_parser("similarity", help="Compute cross-modal cosine similarity between queries and candidates.")
    _add_common_model_args(p_sim)
    _add_media_args(p_sim)
    p_sim.add_argument("-q", "--query", action="append", help="Text query (repeatable).")
    p_sim.add_argument("--query-image", action="append", help="Image query.")
    p_sim.add_argument("--query-audio", action="append", help="Audio query.")
    p_sim.add_argument("--query-video", action="append", help="Video query.")
    p_sim.add_argument("--query-task", default="SearchQuery", help="Task prefix for text queries (default: SearchQuery).")
    p_sim.add_argument("-d", "--doc", action="append", help="Text candidate document (repeatable).")
    p_sim.add_argument("--doc-task", default="Document", help="Task prefix for text documents (default: Document).")
    p_sim.add_argument("--image", action="append", help="Image candidate.")
    p_sim.add_argument("--audio", action="append", help="Audio candidate.")
    p_sim.add_argument("--video", action="append", help="Video candidate.")
    p_sim.add_argument("--json", action="store_true", help="Emit JSON matrix.")
    p_sim.set_defaults(func=_cmd_similarity)

    # index
    p_idx = sub.add_parser("index", help="Index local files/folders (text, code, image, audio, video) into SQLite.")
    _add_common_model_args(p_idx)
    _add_media_args(p_idx)
    p_idx.add_argument("paths", nargs="+", help="Files or directories to index.")
    p_idx.add_argument("--db", default=str(DEFAULT_DB_PATH), help=f"SQLite index path (default: {DEFAULT_DB_PATH}).")
    p_idx.add_argument("--modalities", default=None, help="Comma-separated filter: text,code,image,audio,video.")
    p_idx.add_argument("--storage-dtype", choices=["float32", "float16"], default="float32", help="Vector storage dtype in SQLite.")
    p_idx.add_argument("--no-recursive", action="store_true", help="Do not recurse into subdirectories.")
    p_idx.add_argument("--force", action="store_true", help="Re-embed files even if SHA-256 hash is unchanged.")
    p_idx.add_argument("--quiet", action="store_true", help="Suppress per-file progress output.")
    p_idx.set_defaults(func=_cmd_index)

    # search
    p_search = sub.add_parser("search", help="Cross-modal semantic search over a local SQLite index.")
    _add_media_args(p_search)
    p_search.add_argument("query", nargs="*", help="Text search query.")
    p_search.add_argument("--image", default=None, help="Query by image file.")
    p_search.add_argument("--audio", default=None, help="Query by audio file.")
    p_search.add_argument("--video", default=None, help="Query by video file.")
    p_search.add_argument("--db", default=str(DEFAULT_DB_PATH), help=f"SQLite index path (default: {DEFAULT_DB_PATH}).")
    p_search.add_argument("--model", default=None, help="Override model ID (defaults to index metadata).")
    p_search.add_argument("--dim", type=int, default=None, help="Override dim (defaults to index metadata).")
    p_search.add_argument("--task", default=None, help="Task prefix for text query (default: SearchQuery).")
    p_search.add_argument("--modality", default=None, help="Filter hits by modality (comma-separated).")
    p_search.add_argument("--lang", default=None, help="Filter hits by written/spoken language (comma-separated, e.g. pt,en).")
    p_search.add_argument("--role", default=None, help="Filter text hits by content role (comma-separated, e.g. prose,source_code).")
    p_search.add_argument("--exclude-noise", action="store_true", help="Exclude text noise/empty and audio non_speech/silence hits.")
    p_search.add_argument("--confident-only", action="store_true", help="Require language_confident=True on matched language probes.")
    p_search.add_argument("-k", "--top-k", type=int, default=10, help="Number of results (default: 10).")
    p_search.add_argument("--json", action="store_true", help="Emit JSON results.")
    p_search.set_defaults(func=_cmd_search)

    # probe-audio
    p_probe = sub.add_parser(
        "probe-audio",
        help="Detect spoken languages, speech and music with the bundled audio-tower probe.",
    )
    p_probe.add_argument("audio", nargs="+", help="Audio file path(s) or URL(s) to classify.")
    p_probe.add_argument("--model", default=DEFAULT_MODEL_ID, help=f"Model ID or alias. Default: {DEFAULT_MODEL_ID}")
    p_probe.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Override the strict English-only gate threshold (0 to 1).",
    )
    p_probe.add_argument("--json", action="store_true", help="Emit JSON results.")
    p_probe.set_defaults(func=_cmd_probe_audio)

    # probe-text
    p_tprobe = sub.add_parser(
        "probe-text",
        help="Detect written language, code/noise, and content role with the bundled L02 text probes.",
    )
    p_tprobe.add_argument("text", nargs="*", help="Text string(s) to classify.")
    p_tprobe.add_argument("--file", action="append", help="Local text/code file path(s) to classify.")
    p_tprobe.add_argument("--model", default=DEFAULT_MODEL_ID, help=f"Model ID or alias. Default: {DEFAULT_MODEL_ID}")
    p_tprobe.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Override the strict English-only gate threshold (0 to 1).",
    )
    p_tprobe.add_argument("--max-chars", type=int, default=8000, help="Max characters read per --file.")
    p_tprobe.add_argument(
        "--mask-social",
        action="store_true",
        help="Ignore RT/@mention/URL/#hashtag tokens during Layer 2 pooling.",
    )
    p_tprobe.add_argument("--json", action="store_true", help="Emit JSON results.")
    p_tprobe.set_defaults(func=_cmd_probe_text)

    # serve
    p_srv = sub.add_parser("serve", help="Start an on-demand OpenAI-compatible + multimodal local HTTP server.")
    p_srv.add_argument("--model", default=DEFAULT_MODEL_ID)
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8174)
    p_srv.add_argument("--mode", choices=["text", "vision", "audio", "all"], default="all", help="Modality profile when --preload is set.")
    p_srv.add_argument("--preload", action="store_true", help="Load weights immediately on startup instead of lazily on first request.")
    p_srv.add_argument("--idle-timeout", type=int, default=300, help="Seconds of inactivity before unloading weights from RAM (0=never). Default: 300.")
    p_srv.add_argument("--strict-mode", action="store_true", help="Disable automatic modality tower upgrade.")
    p_srv.add_argument("--log-level", default="info")
    p_srv.set_defaults(func=_cmd_serve)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
