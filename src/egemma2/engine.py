"""Core native Apple Silicon (MLX) multimodal engine for Google EmbeddingGemma 2."""

from __future__ import annotations

import base64
import gc
import io
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal, Optional, Sequence, Union

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from PIL import Image

from .audio_probe import (
    DEFAULT_PROBE_PATH,
    FRAME_RATE_HZ,
    SILENCE_RMS_THRESHOLD,
    AudioLinearProbe,
    AudioProbeResult,
    get_audio_probe,
    trim_silence_and_chunk,
    valid_frame_lengths,
    waveform_rms,
)
from .store import classify_file
from .text_probe import (
    DEFAULT_TEXT_LID_PROBE_PATH,
    DEFAULT_TEXT_ROLE_PROBE_PATH,
    TEXT_TAP_LAYER,
    TextLinearProbe,
    TextProbeResult,
    apply_social_wrapper_mask,
    build_body_token_mask,
    get_text_lid_probe,
    get_text_role_probe,
    is_empty_text,
    normalize_text_nfc,
    pool_text_windows,
    prefix_token_count,
    split_task_prefix,
)

DEFAULT_MODEL_ID = os.environ.get("EGEMMA2_MODEL", "mlx-community/embeddinggemma-2-8bit")
NATIVE_DIM = 768
MRL_DIMS = (128, 256, 512, 768)
VALID_SOFT_TOKENS = (70, 140, 280, 560, 1120)
AUDIO_SAMPLE_RATE = 16000

MODEL_ALIASES: dict[str, str] = {
    "8bit": "mlx-community/embeddinggemma-2-8bit",
    "bf16": "mlx-community/embeddinggemma-2-bf16",
    "6bit": "mlx-community/embeddinggemma-2-6bit",
    "5bit": "mlx-community/embeddinggemma-2-5bit",
    "4bit": "mlx-community/embeddinggemma-2-4bit",
    "mxfp8": "mlx-community/embeddinggemma-2-mxfp8",
    "google": "google/embeddinggemma-2",
}

ModalityMode = Literal["text_probe_only", "text", "vision", "audio_only", "audio", "all"]

# Official EmbeddingGemma 2 task prefixes (from config_sentence_transformers.json)
TASK_PROMPTS: dict[str, str] = {
    "SearchQuery": "task: search result | query: ",
    "Document": "title: none | text: ",
    "CodeRetrieval": "task: code retrieval | query: ",
    "QuestionAnswering": "task: question answering | query: ",
    "FactChecking": "task: fact checking | query: ",
    "Classification": "task: classification | query: ",
    "Clustering": "task: clustering | query: ",
    "SentenceSimilarity": "task: sentence similarity | query: ",
    "Retrieval-query": "task: search result | query: ",
    "Retrieval-document": "title: none | text: ",
    "BitextMining": "task: search result | query: ",
    "Reranking": "task: search result | query: ",
    "STS": "task: sentence similarity | query: ",
}

_TASK_ALIASES: dict[str, Optional[str]] = {
    "none": None,
    "raw": None,
    "query": "SearchQuery",
    "search": "SearchQuery",
    "searchquery": "SearchQuery",
    "retrieval": "SearchQuery",
    "retrieval-query": "SearchQuery",
    "doc": "Document",
    "document": "Document",
    "passage": "Document",
    "retrieval-document": "Document",
    "code": "CodeRetrieval",
    "coderetrieval": "CodeRetrieval",
    "qa": "QuestionAnswering",
    "questionanswering": "QuestionAnswering",
    "fact": "FactChecking",
    "factchecking": "FactChecking",
    "classify": "Classification",
    "classification": "Classification",
    "cluster": "Clustering",
    "clustering": "Clustering",
    "similarity": "SentenceSimilarity",
    "sts": "SentenceSimilarity",
    "sentencesimilarity": "SentenceSimilarity",
    "rerank": "Reranking",
    "reranking": "Reranking",
}

_FFMPEG_AUDIO_EXTS = {".m4a", ".aac", ".opus", ".mp4", ".mov", ".mkv", ".webm", ".aiff", ".wma"}


def resolve_model_id(model_id: Optional[str] = None) -> str:
    """Resolve short aliases like '8bit' or 'bf16' to full Hugging Face repo IDs."""
    raw = (model_id or DEFAULT_MODEL_ID).strip()
    return MODEL_ALIASES.get(raw.lower(), raw)


def resolve_task_prefix(task: Optional[str]) -> Optional[str]:
    """Resolve a task name or alias into its EmbeddingGemma 2 prefix string."""
    if not task:
        return None
    if task in TASK_PROMPTS:
        return TASK_PROMPTS[task]
    canonical = _TASK_ALIASES.get(task.strip().lower())
    if canonical is None:
        if task.strip().lower() in ("none", "raw"):
            return None
        valid = ", ".join(sorted(TASK_PROMPTS.keys()))
        raise ValueError(f"Unknown task {task!r}. Supported tasks: {valid} (or 'none').")
    return TASK_PROMPTS[canonical]


def format_text_with_task(
    text: str,
    *,
    task: Optional[str] = None,
    title: Optional[str] = None,
) -> str:
    """Apply EmbeddingGemma 2 task instruction prefix without double-prefixing."""
    stripped = text.lstrip()
    if stripped.startswith(("task: ", "title: ")):
        return text
    if title is not None:
        clean_title = title.strip() or "none"
        return f"title: {clean_title} | text: {text}"
    prefix = resolve_task_prefix(task)
    if not prefix:
        return text
    return f"{prefix}{text}"


def truncate_and_normalize(embeddings: np.ndarray, dim: Optional[int] = None) -> np.ndarray:
    """Apply optional Matryoshka dimension truncation and L2 re-normalization in float32."""
    vecs = np.asarray(embeddings, dtype=np.float32)
    single = vecs.ndim == 1
    if single:
        vecs = vecs[None, :]
    if dim is not None:
        if dim < 1 or dim > vecs.shape[-1]:
            raise ValueError(f"dim must be between 1 and {vecs.shape[-1]}, got {dim}.")
        vecs = vecs[:, :dim]
    norms = np.linalg.norm(vecs, axis=-1, keepdims=True)
    vecs = vecs / np.maximum(norms, 1e-12)
    return vecs[0] if single else vecs


def _merge_modes(current: Optional[ModalityMode], needed: ModalityMode) -> ModalityMode:
    if current is None or current == needed:
        return needed
    if current == "all" or needed == "all":
        return "all"
    if current == "text_probe_only":
        return needed
    if needed == "text_probe_only":
        return "audio" if current == "audio_only" else current
    if current == "audio_only" or needed == "audio_only":
        other = needed if current == "audio_only" else current
        return "all" if other == "vision" else "audio"
    if current == "text":
        return needed
    if needed == "text":
        return current
    # current and needed are {"vision", "audio"}
    return "all"


def _mode_satisfies(active: Optional[ModalityMode], needed: ModalityMode) -> bool:
    if active is None:
        return False
    if active == "all":
        return True
    if needed == "audio_only":
        return active in ("audio", "audio_only")
    if needed == "text_probe_only":
        return active != "audio_only"
    if needed == "text":
        return active not in ("audio_only", "text_probe_only")
    return active == needed


def _decode_data_uri(uri: str) -> bytes:
    header, b64 = uri.split(",", 1)
    return base64.b64decode(b64)


def load_image_input(source: Union[str, Path, Image.Image, bytes]) -> Image.Image:
    """Load an image from PIL.Image, local path, data URI, raw bytes, or HTTP URL."""
    if isinstance(source, Image.Image):
        return source.convert("RGB")
    if isinstance(source, bytes):
        with Image.open(io.BytesIO(source)) as im:
            return im.convert("RGB")
    if isinstance(source, Path):
        with Image.open(source.expanduser()) as im:
            return im.convert("RGB")
    s = str(source).strip()
    if s.startswith("data:"):
        with Image.open(io.BytesIO(_decode_data_uri(s))) as im:
            return im.convert("RGB")
    if s.startswith(("http://", "https://")):
        import urllib.request

        with urllib.request.urlopen(s, timeout=30) as resp:
            with Image.open(io.BytesIO(resp.read())) as im:
                return im.convert("RGB")
    with Image.open(Path(s).expanduser()) as im:
        return im.convert("RGB")


def _decode_audio_ffmpeg(
    source: Union[str, Path, bytes],
    *,
    sr: int = AUDIO_SAMPLE_RATE,
) -> np.ndarray:
    """Decode any ffmpeg-supported audio/video container to mono float32 PCM at sr Hz."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError(
            "ffmpeg is required to decode this audio format (install via `brew install ffmpeg`)."
        )
    if isinstance(source, bytes):
        cmd = [
            ffmpeg_bin, "-v", "error", "-i", "pipe:0",
            "-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "pipe:1",
        ]
        proc = subprocess.run(cmd, input=source, capture_output=True, check=False)
    else:
        cmd = [
            ffmpeg_bin, "-v", "error", "-i", str(source),
            "-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "pipe:1",
        ]
        proc = subprocess.run(cmd, capture_output=True, check=False)

    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg failed decoding audio: {err or f'exit code {proc.returncode}'}")
    pcm = np.frombuffer(proc.stdout, dtype=np.float32).copy()
    if pcm.size == 0:
        raise ValueError("Decoded audio contains 0 samples (no audio stream found).")
    return pcm


def load_audio_input(
    source: Union[str, Path, np.ndarray, bytes],
    *,
    sr: int = AUDIO_SAMPLE_RATE,
) -> np.ndarray:
    """Load audio into a 1-D mono float32 NumPy waveform at 16 kHz."""
    if isinstance(source, np.ndarray):
        arr = np.asarray(source, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=-1)
        return arr
    if isinstance(source, bytes):
        return _decode_audio_ffmpeg(source, sr=sr)

    s = str(source).strip()
    if s.startswith("data:"):
        return _decode_audio_ffmpeg(_decode_data_uri(s), sr=sr)
    if s.startswith(("http://", "https://")):
        return _decode_audio_ffmpeg(s, sr=sr)

    path = Path(s).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {source}")

    if path.suffix.lower() not in _FFMPEG_AUDIO_EXTS:
        try:
            from mlx_vlm.utils import load_audio as mlx_load_audio

            return np.asarray(mlx_load_audio(str(path), sr=sr), dtype=np.float32)
        except Exception:
            pass
    return _decode_audio_ffmpeg(path, sr=sr)


def has_audio_stream(video_path: Union[str, Path]) -> bool:
    """Return True if video_path has an audio track according to ffprobe."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return False
    proc = subprocess.run(
        [
            ffprobe, "-v", "error", "-select_streams", "a:0",
            "-show_entries", "stream=codec_type", "-of", "csv=p=0",
            str(video_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode == 0 and "audio" in proc.stdout


@dataclass
class MultimodalItem:
    """A single (possibly interleaved) multimodal embedding request."""

    text: Optional[str] = None
    images: list[Union[str, Path, Image.Image, bytes]] = field(default_factory=list)
    audio: list[Union[str, Path, np.ndarray, bytes]] = field(default_factory=list)
    videos: list[Union[str, Path, bytes]] = field(default_factory=list)
    task: Optional[str] = None
    title: Optional[str] = None
    with_video_audio: bool = False

    def required_mode(self) -> ModalityMode:
        needs_vision = bool(self.images or self.videos)
        needs_audio = bool(self.audio or (self.videos and self.with_video_audio))
        if needs_vision and needs_audio:
            return "all"
        if needs_vision:
            return "vision"
        if needs_audio:
            return "audio"
        return "text"


def _patch_embedding_gemma2_processor() -> None:
    """Fix mlx-vlm 0.8.1 compatibility with transformers >= 5.24."""
    from mlx_vlm.models.embedding_gemma2.processing_embedding_gemma2 import (
        EmbeddingGemma2Processor,
    )
    from transformers.processing_utils import ProcessorMixin

    if getattr(EmbeddingGemma2Processor, "_egemma2_patched", False):
        return

    def _compat_merge_kwargs(
        self: Any,
        ModelProcessorKwargs: Any = None,
        tokenizer_init_kwargs: Optional[dict[str, Any]] = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        cleaned = {k: v for k, v in (tokenizer_init_kwargs or {}).items() if v is not None}
        return ProcessorMixin._merge_kwargs(
            self,
            ModelProcessorKwargs,
            tokenizer_init_kwargs=cleaned,
            **kwargs,
        )

    def _compat_validate_inputs(
        self: Any,
        images: Any = None,
        text: Any = None,
        videos: Any = None,
        audio: Any = None,
        **kwargs: Any,
    ) -> None:
        # transformers >= 5.24 checks <|audio|>/<|video|> placeholders inside base validate_inputs,
        # so forward videos and audio explicitly (mlx-vlm 0.8.1 omitted them in super() call).
        ProcessorMixin.validate_inputs(
            self,
            images=images,
            text=text,
            videos=videos,
            audio=audio,
            **kwargs,
        )
        if text is None and images is None and videos is None and audio is None:
            raise ValueError(
                "You must provide at least one of `text`, `images`, `videos`, or `audio`."
            )
        if audio is not None and (
            self.audio_token is None or self.boa_token is None or self.eoa_token is None
        ):
            raise ValueError(
                "Audio inputs were provided, but the tokenizer does not have an `audio_token` defined."
            )

    EmbeddingGemma2Processor._merge_kwargs = _compat_merge_kwargs  # type: ignore[method-assign]
    EmbeddingGemma2Processor.validate_inputs = _compat_validate_inputs  # type: ignore[method-assign]
    EmbeddingGemma2Processor._egemma2_patched = True  # type: ignore[attr-defined]


_TOKENIZER_IGNORED_CONFIG_KEYS = frozenset({
    "tokenizer_class",
    "extra_special_tokens",
    "model_specific_special_tokens",
    "backend",
    "is_local",
    "local_files_only",
    "processor_class",
})


def _load_fast_tokenizer(path: Path) -> Any:
    """Load the Rust tokenizers backend directly without slow Python BPE table rebuilds."""
    tok_json = path / "tokenizer.json"
    tok_cfg = path / "tokenizer_config.json"
    if tok_json.is_file() and tok_cfg.is_file():
        tcfg = json.loads(tok_cfg.read_text(encoding="utf-8"))
        if tcfg.get("tokenizer_class") == "GemmaTokenizer" and tcfg.get("backend") == "tokenizers":
            from transformers import TokenizersBackend

            init_kwargs = {k: v for k, v in tcfg.items() if k not in _TOKENIZER_IGNORED_CONFIG_KEYS}
            init_kwargs.setdefault("padding_side", "left")
            tok = TokenizersBackend(tokenizer_file=str(tok_json), **init_kwargs)
            for key, val in (tcfg.get("model_specific_special_tokens") or {}).items():
                if not hasattr(tok, key):
                    setattr(tok, key, val)
            extra = tcfg.get("extra_special_tokens")
            if extra:
                extras = list(extra.values()) if isinstance(extra, dict) else list(extra)
                if extras:
                    tok.add_special_tokens({"additional_special_tokens": extras})
            return tok

    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(path)


def _load_fast_processor(path: Path, tokenizer: Any) -> Any:
    """Assemble EmbeddingGemma2Processor around an existing tokenizer when available."""
    proc_cfg = path / "processor_config.json"
    if proc_cfg.is_file():
        pcfg = json.loads(proc_cfg.read_text(encoding="utf-8"))
        if pcfg.get("processor_class") == "EmbeddingGemma2Processor":
            from mlx_vlm.models.embedding_gemma2.image_processing_embedding_gemma2 import (
                EmbeddingGemma2ImageProcessor,
            )
            from mlx_vlm.models.embedding_gemma2.processing_embedding_gemma2 import (
                EmbeddingGemma2Processor,
            )
            from mlx_vlm.models.embedding_gemma2.video_processing_embedding_gemma2 import (
                EmbeddingGemma2VideoProcessor,
            )
            from transformers.models.gemma4.feature_extraction_gemma4 import (
                Gemma4AudioFeatureExtractor,
            )

            audio_cfg = dict(pcfg.get("feature_extractor", {}))
            sr = audio_cfg.get("sampling_rate", 16000)
            for name in ("frame_length", "hop_length"):
                if name in audio_cfg:
                    audio_cfg[name + "_ms"] = audio_cfg[name] * 1000 / sr
            return EmbeddingGemma2Processor(
                feature_extractor=Gemma4AudioFeatureExtractor(**audio_cfg),
                image_processor=EmbeddingGemma2ImageProcessor(**pcfg.get("image_processor", {})),
                tokenizer=tokenizer,
                video_processor=EmbeddingGemma2VideoProcessor(**pcfg.get("video_processor", {})),
                image_seq_length=pcfg.get("image_seq_length", 280),
                audio_seq_length=pcfg.get("audio_seq_length", 750),
                audio_ms_per_token=pcfg.get("audio_ms_per_token", 40),
            )

    from mlx_vlm.utils import load_processor

    return load_processor(path, add_detokenizer=False)


def resolve_local_model_path(model_id: str) -> Path:
    """Resolve model path offline-first from Hugging Face cache before hitting the network."""
    direct = Path(model_id).expanduser()
    if direct.exists():
        return direct.resolve()

    # Fast, silent lookup in standard HF hub cache to avoid redundant progress-bar chatter
    hub_dir = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache" / "huggingface" / "hub"))
    repo_dir = hub_dir / ("models--" + model_id.replace("/", "--"))
    ref_main = repo_dir / "refs" / "main"
    if ref_main.is_file():
        rev = ref_main.read_text(encoding="utf-8").strip()
        snap = repo_dir / "snapshots" / rev
        if (snap / "config.json").exists() and any(snap.glob("*.safetensors")):
            return snap

    from mlx_vlm.utils import get_model_path

    return get_model_path(model_id)


def _gather_vision_position_embeddings(
    table: mx.array, patch_positions: mx.array, padding_positions: mx.array,
) -> mx.array:
    """Look up each axis of the position table without a dense one-hot matmul."""
    size = table.shape[1]
    valid = (patch_positions >= 0) & (patch_positions < size)
    indices = mx.clip(patch_positions, 0, size - 1)
    selected = table[mx.arange(2), indices]
    # The one-hot lookup contributes zero for out-of-range indices, including -1 padding.
    per_axis = mx.where(valid[..., None], selected, 0.0)
    return mx.where(padding_positions[..., None], 0.0, per_axis.sum(axis=-2))


class _CheckpointedVisionEncoder(nn.Module):
    """Evaluate the original Gemma 4 vision blocks one at a time."""

    def __init__(self, layers: list[nn.Module]) -> None:
        super().__init__()
        self.layers = layers

    def __call__(self, hidden_states: mx.array, positions: mx.array, mask: mx.array) -> mx.array:
        # Finish patch embedding before the first block, then bound the lazy graph to
        # one block at a time. Each block still sees all patches and the original mask.
        mx.eval(hidden_states)
        for layer in self.layers:
            hidden_states = layer(hidden_states, positions, mask)
            mx.eval(hidden_states)
        return hidden_states


def _install_vision_memory_optimizations(tower: Any) -> None:
    from mlx_vlm.models.gemma4.vision import VisionModel, VisionPatchEmbedder, VisionTransformerModel

    # These are instance-local inference optimizations for the known upstream tower.
    if type(tower) is not VisionModel:
        return
    patch_embedder = tower.patch_embedder
    if type(patch_embedder) is VisionPatchEmbedder and patch_embedder.position_embedding_table.shape[0] == 2:
        patch_embedder._position_embeddings = partial(
            _gather_vision_position_embeddings, patch_embedder.position_embedding_table,
        )
    if type(tower.encoder) is VisionTransformerModel:
        tower.encoder = _CheckpointedVisionEncoder(tower.encoder.layers).eval()


class _EvalOutputLayer(nn.Module):
    """Evaluate a submodule's output immediately so intermediates do not accumulate."""

    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self.inner = inner

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        out = self.inner(*args, **kwargs)
        mx.eval(*out) if isinstance(out, tuple) else mx.eval(out)
        return out


class _CheckpointedConformerBlock(nn.Module):
    """Evaluate a Conformer block eagerly so intermediates do not accumulate across 12 layers."""

    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self.inner = inner

    def __call__(self, x: mx.array, mask: mx.array, causal_valid_mask: mx.array) -> mx.array:
        h = self.inner(x, mask, causal_valid_mask)
        mx.eval(h)
        return h


def _install_audio_memory_optimizations(tower: Any) -> None:
    from mlx_vlm.models.gemma4.audio import AudioEncoder, ConformerBlock, SubSampleConvProjection

    if type(tower) is not AudioEncoder:
        return
    sscp = tower.subsample_conv_projection
    if type(sscp) is SubSampleConvProjection:
        for attr in ("layer0", "layer1", "input_proj_linear"):
            child = getattr(sscp, attr, None)
            if child is not None and not isinstance(child, _EvalOutputLayer):
                setattr(sscp, attr, _EvalOutputLayer(child).eval())
    tower.layers = [
        _CheckpointedConformerBlock(block).eval() if type(block) is ConformerBlock else block
        for block in tower.layers
    ]


class _TappedEncoderLayer(nn.Module):
    """Thin nn.Module wrapper around a TextModel layer to tap L02 mid-pass."""

    def __init__(self, inner: nn.Module, on_hidden: Any) -> None:
        super().__init__()
        self.inner = inner
        self._on_hidden = on_hidden

    def __call__(self, x: mx.array, mask: mx.array, position_ids: mx.array, per_layer_input: Any = None) -> mx.array:
        h = self.inner(x, mask, position_ids, per_layer_input)
        self._on_hidden(h)
        return h


class _CheckpointedTextLayer(nn.Module):
    """Bound the long-sequence lazy graph without changing attention or token coverage."""

    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self.inner = inner

    def __call__(self, x: mx.array, mask: mx.array, position_ids: mx.array, per_layer_input: Any = None) -> mx.array:
        h = self.inner(x, mask, position_ids, per_layer_input)
        # Short sequences do not need the per-block synchronization overhead.
        if h.shape[1] >= 512:
            mx.eval(h)
        return h


def _install_text_memory_optimizations(model: Any) -> None:
    from mlx_vlm.models.embedding_gemma2.language import TextModel

    lm = getattr(model, "language_model", None)
    if type(lm) is TextModel and lm.layers and not isinstance(lm.layers[0], _CheckpointedTextLayer):
        # Preserve the upstream block and the existing Layer-2 probe tap verbatim.
        lm.layers = [_CheckpointedTextLayer(layer).eval() for layer in lm.layers]


class EmbeddingEngine:
    """Ultralight Apple Silicon MLX engine for EmbeddingGemma 2 with selective tower loading."""

    def __init__(
        self,
        model_id: Optional[str] = None,
        *,
        mode: Optional[ModalityMode] = None,
        auto_upgrade: bool = True,
        clear_cache_after_call: bool = True,
        probe_path: Optional[Union[str, Path]] = None,
        text_probe_path: Optional[Union[str, Path]] = None,
        text_role_probe_path: Optional[Union[str, Path]] = None,
        mask_social_wrappers: bool = False,
        checkpoint_text_layers: bool = False,
    ) -> None:
        self.model_id = resolve_model_id(model_id)
        self.auto_upgrade = auto_upgrade
        self.clear_cache_after_call = clear_cache_after_call
        self._checkpoint_text_layers = checkpoint_text_layers
        self.mask_social_wrappers = bool(mask_social_wrappers)
        self._probe_path: Optional[str] = str(Path(probe_path).expanduser().resolve()) if probe_path else None
        self._text_probe_path: Optional[str] = (
            str(Path(text_probe_path).expanduser().resolve()) if text_probe_path else None
        )
        self._text_role_probe_path: Optional[str] = (
            str(Path(text_role_probe_path).expanduser().resolve()) if text_role_probe_path else None
        )

        self._lock = threading.RLock()
        self._model: Any = None
        self._processor: Any = None
        self._tokenizer: Any = None
        self._active_mode: Optional[ModalityMode] = None
        self._model_path: Optional[Path] = None
        self._last_used_at: float = 0.0
        self._load_seconds: float = 0.0
        self._last_audio_probes: list[AudioProbeResult] = []
        self._last_item_audio_probes: list[list[AudioProbeResult]] = []
        self._probe_capture_buffer: Optional[list[tuple[AudioLinearProbe, Optional[mx.array], int]]] = None
        self._pending_silence_flags: Optional[list[bool]] = None

        self._last_text_probes: list[TextProbeResult] = []
        self._last_item_text_probes: list[Optional[TextProbeResult]] = []
        self._text_probe_capture_buffer: Optional[
            list[tuple[TextLinearProbe, Optional[TextLinearProbe], Optional[mx.array], Optional[mx.array], int]]
        ] = None
        self._pending_text_prefix_lens: Optional[list[int]] = None
        self._pending_text_empty_flags: Optional[list[bool]] = None
        self._pending_text_body_masks: Optional[np.ndarray] = None
        self._pending_text_strings: Optional[list[str]] = None
        self._pending_text_offsets: Optional[Any] = None
        self._pending_mask_social_wrappers: bool = self.mask_social_wrappers

        if mode is not None:
            self.load(mode)

    @property
    def active_mode(self) -> Optional[ModalityMode]:
        return self._active_mode

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def last_used_at(self) -> float:
        return self._last_used_at

    @property
    def last_audio_probes(self) -> list[AudioProbeResult]:
        """Audio probe results captured from the most recent audio/multimodal call."""
        return list(self._last_audio_probes)

    @property
    def last_item_audio_probes(self) -> list[list[AudioProbeResult]]:
        """Per-item audio probe results captured from the most recent `embed_items` call."""
        return [list(p) for p in self._last_item_audio_probes]

    @property
    def last_text_probes(self) -> list[TextProbeResult]:
        """Text probe results captured from the most recent text/multimodal call."""
        return list(self._last_text_probes)

    @property
    def last_item_text_probes(self) -> list[Optional[TextProbeResult]]:
        """Per-item text probe results captured from the most recent `embed_items` call."""
        return list(self._last_item_text_probes)

    def _maybe_get_audio_probe(self) -> Optional[AudioLinearProbe]:
        if self._probe_path is not None:
            return get_audio_probe(self._probe_path)
        if DEFAULT_PROBE_PATH.is_file():
            return get_audio_probe(None)
        return None

    def _maybe_get_text_lid_probe(self) -> Optional[TextLinearProbe]:
        if self._text_probe_path is not None:
            return get_text_lid_probe(self._text_probe_path)
        if DEFAULT_TEXT_LID_PROBE_PATH.is_file():
            return get_text_lid_probe(None)
        return None

    def _maybe_get_text_role_probe(self) -> Optional[TextLinearProbe]:
        if self._text_role_probe_path is not None:
            return get_text_role_probe(self._text_role_probe_path)
        if DEFAULT_TEXT_ROLE_PROBE_PATH.is_file():
            return get_text_role_probe(None)
        return None

    def _install_text_probe_tap(self, model: Any) -> None:
        """Tap `language_model.layers[TEXT_TAP_LAYER]` mid-pass so embedding text classifies it for free."""
        lm = getattr(model, "language_model", None)
        if lm is None or len(getattr(lm, "layers", ())) <= TEXT_TAP_LAYER:
            return
        if isinstance(lm.layers[TEXT_TAP_LAYER], _TappedEncoderLayer):
            return

        def _on_hidden(h: mx.array) -> None:
            buf = self._text_probe_capture_buffer
            body_masks = self._pending_text_body_masks
            if buf is None or body_masks is None:
                return
            lid_probe = self._maybe_get_text_lid_probe()
            if lid_probe is None:
                return
            role_probe = self._maybe_get_text_role_probe()
            empty_flags = self._pending_text_empty_flags or [False] * int(h.shape[0])
            for i in range(int(h.shape[0])):
                if empty_flags[i]:
                    buf.append((lid_probe, role_probe, None, None, 0))
                    continue
                idx_np = np.flatnonzero(body_masks[i])
                tok_cnt = int(idx_np.size)
                if tok_cnt == 0:
                    buf.append((lid_probe, role_probe, None, None, 0))
                    continue
                h_body = h[i, mx.array(idx_np)]
                feats = pool_text_windows(
                    h_body,
                    window_tokens=lid_probe.window_tokens,
                    hop_tokens=lid_probe.hop_tokens,
                    single_window_max=lid_probe.single_window_max,
                )
                lp = lid_probe.window_probabilities_from_features(feats)
                rp = (
                    role_probe.window_probabilities_from_features(feats)
                    if role_probe is not None and role_probe.tap_layer == lid_probe.tap_layer
                    else None
                )
                buf.append((lid_probe, role_probe, lp, rp, tok_cnt))
            if self._checkpoint_text_layers and int(h.shape[1]) >= 512:
                to_eval = [p for _, _, lp, rp, _ in buf for p in (lp, rp) if p is not None]
                if to_eval:
                    mx.eval(*to_eval)

        lm.layers[TEXT_TAP_LAYER] = _TappedEncoderLayer(lm.layers[TEXT_TAP_LAYER], _on_hidden)

    def _install_vision_cache_handoff(self, model: Any) -> None:
        """Materialize projected vision embeddings and clear tower Metal cache before the backbone."""
        if getattr(model, "vision_tower", None) is None or getattr(model, "embed_vision", None) is None:
            return
        orig_get_image_features = model.get_image_features

        def _handoff_get_image_features(pixel_values: mx.array, image_position_ids: mx.array) -> mx.array:
            out = orig_get_image_features(pixel_values, image_position_ids)
            mx.eval(out)
            if self.clear_cache_after_call:
                mx.clear_cache()
            return out

        model.get_image_features = _handoff_get_image_features

    def _install_audio_probe_tap(self, model: Any) -> None:
        """Tap `model.audio_tower` inside `get_audio_features` so embedding audio classifies it for free."""
        if getattr(model, "audio_tower", None) is None:
            return

        def _tapped_get_audio_features(
            input_features: mx.array,
            input_features_mask: Optional[mx.array] = None,
        ) -> mx.array:
            if model.audio_tower is None:
                raise ValueError("Audio inputs require audio_config")
            invalid = (
                mx.zeros(input_features.shape[:2], dtype=mx.bool_)
                if input_features_mask is None
                else ~input_features_mask.astype(mx.bool_)
            )
            features, invalid = model.audio_tower(input_features, invalid)
            valid_lengths = valid_frame_lengths(invalid)  # also required by embedding scatter
            probe = self._maybe_get_audio_probe()
            if probe is not None and self._probe_capture_buffer is not None:
                silence = self._pending_silence_flags or [False] * len(valid_lengths)
                for i, n in enumerate(valid_lengths):
                    probs = probe.window_probabilities(features[i, :n]) if n and not silence[i] else None
                    self._probe_capture_buffer.append((probe, probs, n))

            embedded = model.embed_audio(features)
            out = mx.concatenate(
                [embedded[i, :valid_len] for i, valid_len in enumerate(valid_lengths)],
                axis=0,
            )
            to_eval: list[mx.array] = [out]
            if self._probe_capture_buffer:
                to_eval.extend(p for _, p, _ in self._probe_capture_buffer if p is not None)
            mx.eval(*to_eval)
            del features, invalid, embedded, to_eval
            if self.clear_cache_after_call:
                mx.clear_cache()
            return out

        model.get_audio_features = _tapped_get_audio_features

    def load(self, mode: ModalityMode = "all", *, force_reload: bool = False) -> None:
        """Load EmbeddingGemma 2 weights into Apple unified memory with selective modality towers."""
        with self._lock:
            if not force_reload and _mode_satisfies(self._active_mode, mode):
                self._last_used_at = time.monotonic()
                return

            if self._model is not None:
                self.unload(keep_tokenizer=True)

            t0 = time.perf_counter()
            os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
            _patch_embedding_gemma2_processor()

            from mlx_vlm.embedding_loader import load_embedding_model
            from mlx_vlm.utils import load_config

            path = resolve_local_model_path(self.model_id)
            config = load_config(path)
            if mode in ("text", "text_probe_only"):
                config["vision_config"] = None
                config["audio_config"] = None
            elif mode == "vision":
                config["audio_config"] = None
            elif mode in ("audio", "audio_only"):
                config["vision_config"] = None
            elif mode != "all":
                raise ValueError(f"Unsupported mode {mode!r}")

            # Keep the temporary allocations during preprocessing load separate from MLX weights.
            reuse_cached = self._model_path == path
            if reuse_cached and self._tokenizer is not None:
                tokenizer = self._tokenizer
            else:
                tokenizer = _load_fast_tokenizer(path)
            if mode in ("text", "text_probe_only"):
                processor = self._processor if reuse_cached else None
            elif reuse_cached and self._processor is not None:
                processor = self._processor
                tokenizer = processor.tokenizer
            else:
                processor = _load_fast_processor(path, tokenizer)
                tokenizer = processor.tokenizer

            if mode == "audio_only":
                # Reuse upstream sanitization/quantization, but drop the lazy text
                # and projection graphs before materializing any parameters.
                tower = load_embedding_model(path, config=config, lazy=True).audio_tower
                if tower is None:
                    raise ValueError("The selected model has no audio tower")
                mx.eval(tower.parameters())
                _install_audio_memory_optimizations(tower)
                model = SimpleNamespace(audio_tower=tower)
            elif mode == "text_probe_only":
                # Early-exit at TEXT_TAP_LAYER (layers[:3]) skips 21/24 layers and projections (~158 MB).
                lm = load_embedding_model(path, config=config, lazy=True).language_model
                lm.layers = lm.layers[: TEXT_TAP_LAYER + 1]
                lm.norm = None
                lm.embedding_projection = None
                mx.eval(lm.parameters())
                model = SimpleNamespace(language_model=lm)
            else:
                model = load_embedding_model(path, config=config)
                vision_tower = getattr(model, "vision_tower", None)
                if vision_tower is not None:
                    _install_vision_memory_optimizations(vision_tower)
                    self._install_vision_cache_handoff(model)
                audio_tower = getattr(model, "audio_tower", None)
                if audio_tower is not None:
                    _install_audio_memory_optimizations(audio_tower)
                self._install_audio_probe_tap(model)
                self._install_text_probe_tap(model)
                if self._checkpoint_text_layers:
                    _install_text_memory_optimizations(model)
            gc.collect()
            mx.clear_cache()

            self._model_path = path
            self._model = model
            self._processor = processor
            self._tokenizer = tokenizer
            self._active_mode = mode
            self._load_seconds = time.perf_counter() - t0
            self._last_used_at = time.monotonic()

    def ensure_mode(self, needed: ModalityMode) -> None:
        """Ensure loaded towers satisfy `needed`, upgrading cleanly if auto_upgrade is enabled."""
        with self._lock:
            if _mode_satisfies(self._active_mode, needed):
                self._last_used_at = time.monotonic()
                return
            if self._model is not None and not self.auto_upgrade:
                raise RuntimeError(
                    f"Loaded mode {self._active_mode!r} cannot handle {needed!r} inputs. "
                    "Reload with a broader --mode or enable auto_upgrade."
                )
            target = _merge_modes(self._active_mode, needed)
            self.load(target, force_reload=True)

    def unload(self, *, keep_tokenizer: bool = False) -> None:
        """Release weights and clear the MLX cache, optionally retaining tokenizer and processor."""
        with self._lock:
            self._model = None
            self._active_mode = None
            if not keep_tokenizer:
                self._processor = None
                self._tokenizer = None
                self._model_path = None
            gc.collect()
            mx.clear_cache()

    def memory_stats(self) -> dict[str, Any]:
        """Return current MLX unified memory statistics in MB."""
        return {
            "model_id": self.model_id,
            "loaded": self.is_loaded,
            "active_mode": self._active_mode,
            "load_seconds": round(self._load_seconds, 3) if self.is_loaded else None,
            "mlx_active_mb": round(mx.get_active_memory() / (1024 * 1024), 2),
            "mlx_peak_mb": round(mx.get_peak_memory() / (1024 * 1024), 2),
            "mlx_cache_mb": round(mx.get_cache_memory() / (1024 * 1024), 2),
        }

    def _encode_text_batch(
        self,
        texts: list[str],
        *,
        max_length: int,
        need_offsets: bool = False,
    ) -> tuple[dict[str, Any], Optional[Any]]:
        kwargs: dict[str, Any] = {
            "padding": True,
            "truncation": True,
            "max_length": max_length,
            "return_tensors": "np",
        }
        if need_offsets and getattr(self._tokenizer, "is_fast", False):
            kwargs["return_offsets_mapping"] = True
        encoded = dict(self._tokenizer(texts, **kwargs))
        offsets = encoded.pop("offset_mapping", None)
        return encoded, offsets

    def _compute_text_body_masks(self, model_inputs: dict[str, Any]) -> Optional[np.ndarray]:
        if "input_ids" not in model_inputs:
            return None
        ids_np = np.asarray(model_inputs["input_ids"])
        if "attention_mask" in model_inputs:
            attn_np = np.asarray(model_inputs["attention_mask"])
        elif "mask" in model_inputs:
            attn_np = np.asarray(model_inputs["mask"])
        else:
            attn_np = np.ones_like(ids_np)

        cfg = getattr(self._model, "config", None)
        media_ids: list[int] = []
        pad_id = getattr(self._tokenizer, "pad_token_id", None)
        if cfg is not None:
            for attr in (
                "image_token_id",
                "video_token_id",
                "audio_token_id",
                "boi_token_id",
                "eoi_token_id",
                "boa_token_id",
                "eoa_token_id",
                "eoa_token_index",
            ):
                val = getattr(cfg, attr, None)
                if val is not None:
                    media_ids.append(int(val))
            tcfg = getattr(cfg, "text_config", None)
            if tcfg is not None and getattr(tcfg, "pad_token_id", None) is not None:
                pad_id = int(tcfg.pad_token_id)

        bos_id = getattr(self._tokenizer, "bos_token_id", None)
        eos_id = getattr(self._tokenizer, "eos_token_id", None)
        whitespace_ids: list[int] = []
        if media_ids and self._tokenizer is not None and np.isin(ids_np, media_ids).any():
            special_set = set(media_ids)
            for sid in (bos_id, eos_id, pad_id):
                if sid is not None:
                    special_set.add(int(sid))
            for tid in np.unique(ids_np).tolist():
                if tid in special_set:
                    continue
                piece = self._tokenizer.decode([int(tid)], skip_special_tokens=False)
                if piece and piece.strip() == "":
                    whitespace_ids.append(int(tid))

        masks = build_body_token_mask(
            ids_np,
            attn_np,
            bos_id=bos_id,
            eos_id=eos_id,
            pad_id=pad_id,
            media_token_ids=media_ids,
            prefix_lens=self._pending_text_prefix_lens,
            whitespace_token_ids=whitespace_ids,
        )
        if (
            self._pending_mask_social_wrappers
            and self._pending_text_strings is not None
            and self._pending_text_offsets is not None
        ):
            masks = apply_social_wrapper_mask(masks, self._pending_text_strings, self._pending_text_offsets)
        return masks

    @staticmethod
    def _materialize_text_probes(
        pending_text: list[
            tuple[TextLinearProbe, Optional[TextLinearProbe], Optional[mx.array], Optional[mx.array], int]
        ],
        *,
        en_threshold: Optional[float] = None,
    ) -> list[TextProbeResult]:
        out: list[TextProbeResult] = []
        for lid_p, role_p, lp, rp, tok_cnt in pending_text:
            if lp is None or tok_cnt == 0:
                out.append(lid_p.empty_result(en_threshold=en_threshold))
            else:
                out.append(
                    lid_p.aggregate_windows(
                        np.asarray(lp, dtype=np.float32),
                        en_threshold=en_threshold,
                        token_count=tok_cnt,
                        role_probabilities=None if rp is None else np.asarray(rp, dtype=np.float32),
                        role_probe=role_p,
                    )
                )
        return out

    def _run_model(self, model_inputs: dict[str, Any], dim: Optional[int]) -> np.ndarray:
        if self._text_probe_capture_buffer is not None:
            self._pending_text_body_masks = self._compute_text_body_masks(model_inputs)
        mlx_inputs = {
            k: (v if isinstance(v, mx.array) else mx.array(v))
            for k, v in model_inputs.items()
            if k not in ("num_soft_tokens_per_image", "num_soft_tokens_per_video", "video_metadata")
        }
        if hasattr(model_inputs, "clear"):
            model_inputs.clear()
        embeds = self._model(**mlx_inputs).text_embeds
        del mlx_inputs
        pending_audio = self._probe_capture_buffer or []
        pending_text = self._text_probe_capture_buffer or []
        mx.eval(
            embeds,
            *[p for _, p, _ in pending_audio if p is not None],
            *[p for _, _, lp, rp, _ in pending_text for p in (lp, rp) if p is not None],
        )
        arr = np.asarray(embeds.astype(mx.float32), dtype=np.float32)
        del embeds
        if self.clear_cache_after_call:
            mx.clear_cache()
        self._last_used_at = time.monotonic()
        return truncate_and_normalize(arr, dim=dim)

    def embed_texts(
        self,
        texts: Sequence[str],
        *,
        task: Optional[str] = None,
        titles: Optional[Sequence[Optional[str]]] = None,
        dim: Optional[int] = None,
        batch_size: int = 16,
        mask_social_wrappers: Optional[bool] = None,
    ) -> np.ndarray:
        """Embed one or more text/code strings using the lightweight text backbone."""
        if not texts:
            self._last_text_probes = []
            out_dim = dim or NATIVE_DIM
            return np.empty((0, out_dim), dtype=np.float32)

        if titles is not None and len(titles) != len(texts):
            raise ValueError("`titles` must have the same length as `texts`.")

        use_social_mask = (
            self.mask_social_wrappers if mask_social_wrappers is None else bool(mask_social_wrappers)
        )
        formatted = [
            format_text_with_task(
                normalize_text_nfc(t),
                task=task,
                title=titles[i] if titles is not None else None,
            )
            for i, t in enumerate(texts)
        ]

        with self._lock:
            self.ensure_mode("text")
            pref_lens = [prefix_token_count(self._tokenizer, split_task_prefix(ft)[0]) for ft in formatted]
            empty_flags = [is_empty_text(split_task_prefix(ft)[1]) for ft in formatted]
            batches: list[np.ndarray] = []
            captured_probes: list[TextProbeResult] = []
            for start in range(0, len(formatted), batch_size):
                chunk = formatted[start : start + batch_size]
                encoded, offsets = self._encode_text_batch(
                    chunk, max_length=8192, need_offsets=use_social_mask
                )
                pending_text: list[
                    tuple[TextLinearProbe, Optional[TextLinearProbe], Optional[mx.array], Optional[mx.array], int]
                ] = []
                self._text_probe_capture_buffer = pending_text
                self._pending_text_prefix_lens = pref_lens[start : start + batch_size]
                self._pending_text_empty_flags = empty_flags[start : start + batch_size]
                self._pending_text_strings = chunk
                self._pending_text_offsets = offsets
                self._pending_mask_social_wrappers = use_social_mask
                try:
                    batches.append(self._run_model(encoded, dim=dim))
                finally:
                    self._text_probe_capture_buffer = None
                    self._pending_text_prefix_lens = None
                    self._pending_text_empty_flags = None
                    self._pending_text_body_masks = None
                    self._pending_text_strings = None
                    self._pending_text_offsets = None
                    self._pending_mask_social_wrappers = self.mask_social_wrappers
                captured_probes.extend(self._materialize_text_probes(pending_text))
            self._last_text_probes = captured_probes
            return np.vstack(batches)

    def embed_items(
        self,
        items: Sequence[MultimodalItem],
        *,
        dim: Optional[int] = None,
        max_soft_tokens: Optional[int] = None,
        fps: int = 1,
        max_frames: int = 32,
        add_timestamps: bool = False,
    ) -> np.ndarray:
        """Embed a sequence of homogeneous or heterogeneous multimodal items."""
        if not items:
            self._last_audio_probes = []
            self._last_item_audio_probes = []
            self._last_text_probes = []
            self._last_item_text_probes = []
            out_dim = dim or NATIVE_DIM
            return np.empty((0, out_dim), dtype=np.float32)

        # Fast path: all items are pure text
        if all(not (it.images or it.audio or it.videos) for it in items):
            self._last_audio_probes = []
            self._last_item_audio_probes = [[] for _ in items]
            formatted = [
                format_text_with_task(normalize_text_nfc(it.text or ""), task=it.task, title=it.title)
                for it in items
            ]
            with self._lock:
                self.ensure_mode("text")
                pref_lens = [prefix_token_count(self._tokenizer, split_task_prefix(ft)[0]) for ft in formatted]
                empty_flags = [is_empty_text(split_task_prefix(ft)[1]) for ft in formatted]
                encoded, offsets = self._encode_text_batch(
                    formatted, max_length=8192, need_offsets=self.mask_social_wrappers
                )
                pending_text: list[
                    tuple[TextLinearProbe, Optional[TextLinearProbe], Optional[mx.array], Optional[mx.array], int]
                ] = []
                self._text_probe_capture_buffer = pending_text
                self._pending_text_prefix_lens = pref_lens
                self._pending_text_empty_flags = empty_flags
                self._pending_text_strings = formatted
                self._pending_text_offsets = offsets
                self._pending_mask_social_wrappers = self.mask_social_wrappers
                try:
                    vecs = self._run_model(encoded, dim=dim)
                finally:
                    self._text_probe_capture_buffer = None
                    self._pending_text_prefix_lens = None
                    self._pending_text_empty_flags = None
                    self._pending_text_body_masks = None
                    self._pending_text_strings = None
                    self._pending_text_offsets = None
                    self._pending_mask_social_wrappers = self.mask_social_wrappers
                text_results = self._materialize_text_probes(pending_text)
                self._last_text_probes = list(text_results)
                self._last_item_text_probes = list(text_results)
                return vecs

        needed: ModalityMode = "text"
        for it in items:
            needed = _merge_modes(needed, it.required_mode())

        with self._lock:
            self.ensure_mode(needed)
            results: list[np.ndarray] = []
            flat_probes: list[AudioProbeResult] = []
            item_probes: list[list[AudioProbeResult]] = []
            flat_text_probes: list[TextProbeResult] = []
            item_text_probes: list[Optional[TextProbeResult]] = []
            for item in items:
                pending: list[tuple[AudioLinearProbe, Optional[mx.array], int]] = []
                pending_text: list[
                    tuple[TextLinearProbe, Optional[TextLinearProbe], Optional[mx.array], Optional[mx.array], int]
                ] = []
                has_user_text = item.text is not None and not is_empty_text(item.text)
                if has_user_text:
                    ft = format_text_with_task(item.text or "", task=item.task, title=item.title)
                    self._pending_text_prefix_lens = [prefix_token_count(self._tokenizer, split_task_prefix(ft)[0])]
                    self._pending_text_empty_flags = [False]
                else:
                    self._pending_text_prefix_lens = [0]
                    self._pending_text_empty_flags = [True]

                self._probe_capture_buffer = pending
                self._text_probe_capture_buffer = pending_text
                try:
                    results.append(
                        self._embed_single_multimodal(
                            item,
                            dim=dim,
                            max_soft_tokens=max_soft_tokens,
                            fps=fps,
                            max_frames=max_frames,
                            add_timestamps=add_timestamps,
                        )
                    )
                finally:
                    self._probe_capture_buffer = None
                    self._pending_silence_flags = None
                    self._text_probe_capture_buffer = None
                    self._pending_text_prefix_lens = None
                    self._pending_text_empty_flags = None
                    self._pending_text_body_masks = None
                buf = [
                    probe.silence_result() if p is None else probe.aggregate_windows(
                        np.asarray(p), duration_seconds=n / FRAME_RATE_HZ,
                    )
                    for probe, p, n in pending
                ]
                item_probes.append(buf)
                flat_probes.extend(buf)
                if has_user_text and pending_text:
                    tp = self._materialize_text_probes(pending_text)[0]
                    item_text_probes.append(tp)
                    flat_text_probes.append(tp)
                else:
                    item_text_probes.append(None)
            self._last_item_audio_probes = item_probes
            self._last_audio_probes = flat_probes
            self._last_item_text_probes = item_text_probes
            self._last_text_probes = flat_text_probes
            return np.vstack(results)

    def _prepare_images_for_processor(
        self,
        sources: Sequence[Union[str, Path, Image.Image, bytes]],
        *,
        max_soft_tokens: Optional[int],
    ) -> tuple[list[Image.Image], list[Image.Image], bool]:
        """Load and downscale images one at a time so multi-image batches never stack full-res RGB buffers."""
        from mlx_vlm.models.embedding_gemma2.image_processing_embedding_gemma2 import (
            EmbeddingGemma2ImageProcessor,
        )
        from mlx_vlm.models.gemma4.processing_gemma4 import get_aspect_ratio_preserving_size

        ip = getattr(self._processor, "image_processor", None) if self._processor is not None else None
        can_preresize = isinstance(ip, EmbeddingGemma2ImageProcessor) and bool(getattr(ip, "do_resize", False))
        budget = 0
        if can_preresize:
            budget = max_soft_tokens if max_soft_tokens is not None else ip.max_soft_tokens
            if budget not in VALID_SOFT_TOKENS:
                can_preresize = False

        images: list[Image.Image] = []
        owned: list[Image.Image] = []
        try:
            for src in sources:
                im = load_image_input(src)
                if can_preresize:
                    max_patches = budget * ip.pooling_kernel_size**2
                    th, tw = get_aspect_ratio_preserving_size(
                        im.height, im.width, ip.patch_size, max_patches, ip.pooling_kernel_size,
                    )
                    if (th, tw) != (im.height, im.width):
                        resized = im.resize((tw, th), ip.resample)
                        if im is not src:
                            im.close()
                        im = resized
                images.append(im)
                if im is not src:
                    owned.append(im)
        except Exception:
            for im in owned:
                im.close()
            raise
        return images, owned, can_preresize

    def _embed_single_multimodal(
        self,
        item: MultimodalItem,
        *,
        dim: Optional[int],
        max_soft_tokens: Optional[int],
        fps: int,
        max_frames: int,
        add_timestamps: bool,
    ) -> np.ndarray:
        # Pure text item inside mixed batch
        if not (item.images or item.audio or item.videos):
            prompt = format_text_with_task(item.text or "", task=item.task, title=item.title)
            encoded = self._tokenizer(
                [prompt], padding=True, truncation=True, max_length=8192, return_tensors="np"
            )
            return self._run_model(encoded, dim=dim)

        images: Optional[list[Image.Image]] = None
        owned_images: list[Image.Image] = []
        pre_resized = False
        temp_dir: Optional[tempfile.TemporaryDirectory[str]] = None
        video_sources: list[str] = []
        try:
            if item.images:
                images, owned_images, pre_resized = self._prepare_images_for_processor(
                    item.images, max_soft_tokens=max_soft_tokens,
                )
            audio_waves = [load_audio_input(a) for a in item.audio] if item.audio else []
            if item.videos:
                for idx, vid in enumerate(item.videos):
                    if isinstance(vid, bytes):
                        temp_dir = temp_dir or tempfile.TemporaryDirectory(prefix="egemma2_vid_")
                        tmp_path = Path(temp_dir.name) / f"video_{idx}.mp4"
                        tmp_path.write_bytes(vid)
                        vid_str = str(tmp_path)
                    elif isinstance(vid, str) and vid.startswith("data:"):
                        temp_dir = temp_dir or tempfile.TemporaryDirectory(prefix="egemma2_vid_")
                        tmp_path = Path(temp_dir.name) / f"video_{idx}.mp4"
                        tmp_path.write_bytes(_decode_data_uri(vid))
                        vid_str = str(tmp_path)
                    elif isinstance(vid, str) and vid.startswith(("http://", "https://")):
                        vid_str = vid
                    else:
                        p = Path(str(vid)).expanduser().resolve()
                        if not p.exists():
                            raise FileNotFoundError(f"Video file not found: {vid}")
                        vid_str = str(p)

                    video_sources.append(vid_str)
                    if item.with_video_audio and has_audio_stream(vid_str):
                        audio_waves.append(load_audio_input(vid_str))

            videos = video_sources if video_sources else None
            audio = audio_waves if audio_waves else None
            self._pending_silence_flags = (
                [waveform_rms(w) <= SILENCE_RMS_THRESHOLD for w in audio_waves]
                if audio_waves
                else None
            )

            # Construct text prompt with exact placeholder count when text is supplied
            text_arg: Optional[list[str]] = None
            if item.text is not None and item.text != "":
                txt = format_text_with_task(item.text, task=item.task, title=item.title)
                missing_tokens: list[str] = []
                if images:
                    existing = txt.count("<|image|>")
                    if existing < len(images):
                        missing_tokens.extend(["<|image|>"] * (len(images) - existing))
                if videos:
                    existing = txt.count("<|video|>")
                    if existing < len(videos):
                        missing_tokens.extend(["<|video|>"] * (len(videos) - existing))
                if audio:
                    existing = txt.count("<|audio|>")
                    if existing < len(audio):
                        missing_tokens.extend(["<|audio|>"] * (len(audio) - existing))
                if missing_tokens:
                    txt = f"{txt} {' '.join(missing_tokens)}"
                text_arg = [txt]
            elif item.task or item.title:
                # Apply task/title prefix even when only media is provided if caller asked explicitly
                placeholders: list[str] = []
                if images:
                    placeholders.extend(["<|image|>"] * len(images))
                if videos:
                    placeholders.extend(["<|video|>"] * len(videos))
                if audio:
                    placeholders.extend(["<|audio|>"] * len(audio))
                text_arg = [
                    format_text_with_task(" ".join(placeholders), task=item.task, title=item.title)
                ]

            proc_kwargs: dict[str, Any] = {"return_tensors": "mlx"}
            if images is not None:
                img_kwargs: dict[str, Any] = {}
                if max_soft_tokens is not None:
                    img_kwargs["max_soft_tokens"] = max_soft_tokens
                if pre_resized:
                    img_kwargs["do_resize"] = False
                if img_kwargs:
                    proc_kwargs["images_kwargs"] = img_kwargs
            if videos is not None:
                v_kwargs: dict[str, Any] = {
                    "fps": fps,
                    "max_frames": max_frames,
                    "add_timestamps": add_timestamps,
                }
                if max_soft_tokens is not None:
                    v_kwargs["max_soft_tokens"] = max_soft_tokens
                proc_kwargs["videos_kwargs"] = v_kwargs

            # When multiple images belong to ONE sample, pass nested [[img1, img2]]
            images_arg = [images] if images is not None else None
            inputs = self._processor(
                text=text_arg,
                images=images_arg,
                videos=videos,
                audio=audio,
                **proc_kwargs,
            )
            for im in owned_images:
                im.close()
            owned_images.clear()
            del images, images_arg, audio_waves, audio
            return self._run_model(inputs, dim=dim)
        finally:
            for im in owned_images:
                im.close()
            if temp_dir is not None:
                temp_dir.cleanup()

    def embed_images(
        self,
        images: Sequence[Union[str, Path, Image.Image, bytes]],
        *,
        texts: Optional[Sequence[Optional[str]]] = None,
        task: Optional[str] = None,
        max_soft_tokens: Optional[int] = None,
        dim: Optional[int] = None,
    ) -> np.ndarray:
        items = [
            MultimodalItem(
                text=texts[i] if texts is not None else None,
                images=[img],
                task=task,
            )
            for i, img in enumerate(images)
        ]
        return self.embed_items(items, dim=dim, max_soft_tokens=max_soft_tokens)

    def embed_audio(
        self,
        audios: Sequence[Union[str, Path, np.ndarray, bytes]],
        *,
        texts: Optional[Sequence[Optional[str]]] = None,
        task: Optional[str] = None,
        dim: Optional[int] = None,
    ) -> np.ndarray:
        items = [
            MultimodalItem(
                text=texts[i] if texts is not None else None,
                audio=[a],
                task=task,
            )
            for i, a in enumerate(audios)
        ]
        return self.embed_items(items, dim=dim)

    def classify_audio(
        self,
        audios: Sequence[Union[str, Path, np.ndarray, bytes]],
        *,
        en_threshold: Optional[float] = None,
        probe_path: Optional[Union[str, Path]] = None,
        batch_size: int = 8,
    ) -> list[AudioProbeResult]:
        """Detect spoken languages and non-speech using only the audio tower.

        Skips the 24-layer Gemma 4 language backbone completely and short-circuits silent clips
        (`rms <= 0.003` / `-50 dBFS`) on CPU without touching the GPU.
        """
        if not audios:
            self._last_audio_probes = []
            return []

        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        resolved_probe = (
            str(Path(probe_path).expanduser().resolve())
            if probe_path is not None
            else self._probe_path
        )
        probe = get_audio_probe(resolved_probe)
        waveforms = [load_audio_input(a) for a in audios]

        results: list[Optional[AudioProbeResult]] = [None] * len(waveforms)
        active_indices: list[int] = []
        for idx, wav in enumerate(waveforms):
            if waveform_rms(wav) <= SILENCE_RMS_THRESHOLD:
                results[idx] = probe.silence_result(en_threshold=en_threshold)
            else:
                active_indices.append(idx)

        if active_indices:
            with self._lock:
                self.ensure_mode("audio_only")
                for start in range(0, len(active_indices), batch_size):
                    batch_idxs = active_indices[start : start + batch_size]
                    batch_wavs = [waveforms[i] for i in batch_idxs]
                    batch_out = self._audio_probe_batch_posteriors(probe, batch_wavs)
                    for idx, (probs_np, n) in zip(batch_idxs, batch_out, strict=True):
                        results[idx] = (
                            probe.aggregate_windows(
                                probs_np, en_threshold=en_threshold, duration_seconds=n / FRAME_RATE_HZ,
                            )
                            if probs_np is not None else probe.silence_result(en_threshold=en_threshold)
                        )
                self._last_used_at = time.monotonic()

        final_results = [r if r is not None else probe.silence_result(en_threshold=en_threshold) for r in results]
        self._last_audio_probes = final_results
        return final_results

    def _audio_probe_batch_posteriors(
        self, probe: AudioLinearProbe, batch_wavs: list[np.ndarray],
    ) -> list[tuple[Optional[np.ndarray], int]]:
        """Run audio_tower + probe head on one waveform batch under lock."""
        inputs = self._processor(audio=batch_wavs, return_tensors="mlx")
        mel = inputs["input_features"]
        if not isinstance(mel, mx.array):
            mel = mx.array(mel)
        mask_in = inputs.get("input_features_mask")
        if mask_in is None:
            invalid = mx.zeros(mel.shape[:2], dtype=mx.bool_)
        else:
            mask_mx = mask_in if isinstance(mask_in, mx.array) else mx.array(mask_in)
            invalid = ~mask_mx.astype(mx.bool_)

        encodings, out_invalid = self._model.audio_tower(mel, invalid)
        lengths = valid_frame_lengths(out_invalid)
        windows = [
            probe.window_probabilities(encodings[i, :n]) if n else None
            for i, n in enumerate(lengths)
        ]
        mx.eval([p for p in windows if p is not None])
        out = [
            (np.asarray(p, dtype=np.float32) if p is not None else None, n)
            for p, n in zip(windows, lengths, strict=True)
        ]
        del encodings, out_invalid, inputs, mel, windows
        if self.clear_cache_after_call:
            mx.clear_cache()
        return out

    def classify_long_audio(
        self,
        audio: Union[str, Path, np.ndarray, bytes],
        *,
        en_threshold: Optional[float] = None,
        probe_path: Optional[Union[str, Path]] = None,
        max_chunk_seconds: float = 30.0,
        max_chunks: Optional[int] = None,
        batch_size: int = 4,
    ) -> dict[str, Any]:
        """Classify long recordings by trimming >1 s silence and aggregating <=30 s chunks."""
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        if max_chunk_seconds <= 0:
            raise ValueError("max_chunk_seconds must be positive")

        wav = load_audio_input(audio)
        total_seconds = float(len(wav) / AUDIO_SAMPLE_RATE)
        if len(wav) <= int(round(max_chunk_seconds * AUDIO_SAMPLE_RATE)):
            res = self.classify_audio([wav], en_threshold=en_threshold, probe_path=probe_path)[0]
            return {
                "result": res,
                "total_seconds": total_seconds,
                "active_seconds": 0.0 if res.is_silence else total_seconds,
                "num_chunks": 1,
                "chunk_labels": [res.label],
                "truncated": False,
            }

        resolved_probe = (
            str(Path(probe_path).expanduser().resolve())
            if probe_path is not None
            else self._probe_path
        )
        probe = get_audio_probe(resolved_probe)
        chunks, active_seconds = trim_silence_and_chunk(
            wav, sr=AUDIO_SAMPLE_RATE, max_chunk_seconds=max_chunk_seconds,
        )
        truncated = False
        if max_chunks is not None and max_chunks >= 0 and len(chunks) > max_chunks:
            chunks = chunks[:max_chunks]
            active_seconds = float(sum(len(c) for c in chunks) / AUDIO_SAMPLE_RATE)
            truncated = True

        chunk_prob_arrays: list[np.ndarray] = []
        chunk_labels: list[str] = []
        evaluated_frames = 0
        if chunks:
            with self._lock:
                self.ensure_mode("audio_only")
                for start in range(0, len(chunks), batch_size):
                    batch_out = self._audio_probe_batch_posteriors(
                        probe, chunks[start : start + batch_size],
                    )
                    for probs_np, n in batch_out:
                        if probs_np is None or n == 0:
                            continue
                        chunk_prob_arrays.append(probs_np)
                        chunk_res = probe.aggregate_windows(
                            probs_np, en_threshold=en_threshold, duration_seconds=n / FRAME_RATE_HZ,
                        )
                        chunk_labels.append(chunk_res.label)
                        evaluated_frames += n
                self._last_used_at = time.monotonic()

        if not chunk_prob_arrays:
            res = probe.silence_result(en_threshold=en_threshold)
            self._last_audio_probes = [res]
            return {
                "result": res,
                "total_seconds": total_seconds,
                "active_seconds": 0.0,
                "num_chunks": 0,
                "chunk_labels": [],
                "truncated": truncated,
            }

        all_probs = np.vstack(chunk_prob_arrays)
        res = probe.aggregate_windows(
            all_probs, en_threshold=en_threshold, duration_seconds=evaluated_frames / FRAME_RATE_HZ,
        )
        self._last_audio_probes = [res]
        return {
            "result": res,
            "total_seconds": total_seconds,
            "active_seconds": active_seconds,
            "num_chunks": len(chunk_prob_arrays),
            "chunk_labels": chunk_labels,
            "truncated": truncated,
        }

    def classify_text(
        self,
        texts: Sequence[str],
        *,
        en_threshold: Optional[float] = None,
        probe_path: Optional[Union[str, Path]] = None,
        role_probe_path: Optional[Union[str, Path]] = None,
        batch_size: int = 16,
        max_length: int = 1024,
        max_batch_tokens: int = 1024,
        mask_social_wrappers: Optional[bool] = None,
    ) -> list[TextProbeResult]:
        """Detect written language, code/noise, and content role via L02 early-exit.

        Loads only `embed_tokens`, `ple`, and `layers[0..2]` (~158 MB RAM in 8-bit) when
        called cold, and short-circuits empty/whitespace strings on CPU without touching GPU.
        """
        if not texts:
            self._last_text_probes = []
            return []
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        if max_length < 1 or max_batch_tokens < 1:
            raise ValueError("max_length and max_batch_tokens must be positive")

        resolved_lid = (
            str(Path(probe_path).expanduser().resolve())
            if probe_path is not None
            else self._text_probe_path
        )
        lid_probe = get_text_lid_probe(resolved_lid)
        if role_probe_path is not None:
            role_probe: Optional[TextLinearProbe] = get_text_role_probe(
                str(Path(role_probe_path).expanduser().resolve())
            )
        else:
            role_probe = self._maybe_get_text_role_probe()

        norm_texts = [normalize_text_nfc(t) for t in texts]
        results: list[Optional[TextProbeResult]] = [None] * len(norm_texts)
        active_indices: list[int] = []
        for idx, raw in enumerate(norm_texts):
            _, body = split_task_prefix(raw)
            if is_empty_text(body):
                results[idx] = lid_probe.empty_result(en_threshold=en_threshold)
            else:
                active_indices.append(idx)

        if active_indices:
            with self._lock:
                self.ensure_mode("text_probe_only")
                tok_lens = {
                    idx: len(self._tokenizer.encode(norm_texts[idx], truncation=True, max_length=max_length))
                    for idx in active_indices
                }
                order = sorted(active_indices, key=lambda idx: tok_lens[idx])
                batches: list[list[int]] = []
                cur_batch: list[int] = []
                cur_max_len = 0
                for idx in order:
                    tlen = tok_lens[idx]
                    next_max = max(cur_max_len, tlen)
                    if cur_batch and (
                        len(cur_batch) >= batch_size
                        or (len(cur_batch) + 1) * next_max > max_batch_tokens
                    ):
                        batches.append(cur_batch)
                        cur_batch = [idx]
                        cur_max_len = tlen
                    else:
                        cur_batch.append(idx)
                        cur_max_len = next_max
                if cur_batch:
                    batches.append(cur_batch)

                use_social_mask = (
                    self.mask_social_wrappers
                    if mask_social_wrappers is None
                    else bool(mask_social_wrappers)
                )
                for batch_idxs in batches:
                    batch_texts = [norm_texts[i] for i in batch_idxs]
                    batch_out = self._text_probe_batch_posteriors(
                        lid_probe,
                        role_probe,
                        batch_texts,
                        max_length=max_length,
                        mask_social_wrappers=use_social_mask,
                    )
                    for idx, (lp_np, rp_np, tok_cnt) in zip(batch_idxs, batch_out, strict=True):
                        if lp_np is None or tok_cnt == 0:
                            results[idx] = lid_probe.empty_result(en_threshold=en_threshold)
                        else:
                            results[idx] = lid_probe.aggregate_windows(
                                lp_np,
                                en_threshold=en_threshold,
                                token_count=tok_cnt,
                                role_probabilities=rp_np,
                                role_probe=role_probe,
                            )
                self._last_used_at = time.monotonic()

        final_results = [
            r if r is not None else lid_probe.empty_result(en_threshold=en_threshold)
            for r in results
        ]
        self._last_text_probes = final_results
        return final_results

    def _text_probe_batch_posteriors(
        self,
        lid_probe: TextLinearProbe,
        role_probe: Optional[TextLinearProbe],
        batch_texts: list[str],
        *,
        max_length: int = 1024,
        mask_social_wrappers: bool = False,
    ) -> list[tuple[Optional[np.ndarray], Optional[np.ndarray], int]]:
        """Run early-exit L02 text layers + linear probe heads on one batch under lock."""
        lm = self._model.language_model
        tap_layer = lid_probe.tap_layer
        if tap_layer < 0 or tap_layer >= len(lm.layers):
            raise ValueError(
                f"Text probe tap_layer={tap_layer} unavailable in active mode {self._active_mode!r}"
            )

        pref_lens = [
            prefix_token_count(self._tokenizer, split_task_prefix(t)[0])
            for t in batch_texts
        ]
        encoded, offsets = self._encode_text_batch(
            batch_texts, max_length=max_length, need_offsets=mask_social_wrappers
        )
        ids_np = encoded["input_ids"]
        attn_np = encoded["attention_mask"]
        pad_id = getattr(lm.config, "pad_token_id", None)
        body_masks = build_body_token_mask(
            ids_np,
            attn_np,
            bos_id=getattr(self._tokenizer, "bos_token_id", None),
            eos_id=getattr(self._tokenizer, "eos_token_id", None),
            pad_id=pad_id,
            prefix_lens=pref_lens,
        )
        if mask_social_wrappers and offsets is not None:
            body_masks = apply_social_wrapper_mask(body_masks, batch_texts, offsets)

        ids = mx.array(ids_np)
        attn = mx.array(attn_np)
        emb = lm.embed_tokens(ids)
        emb = emb * mx.array(lm.config.hidden_size ** 0.5, dtype=emb.dtype)
        ple = lm.ple(emb) if lm.ple is not None else None
        seq_len = int(emb.shape[1])
        full_mask = attn[:, None, None, :].astype(mx.bool_)
        positions = mx.arange(seq_len)
        pos_ids = positions[None]
        sliding_mask = full_mask & (
            mx.abs(positions[:, None] - positions[None, :]) <= lm.config.sliding_window
        )

        h = emb
        for li in range(tap_layer + 1):
            layer_mask = (
                sliding_mask if lm.config.layer_types[li] == "sliding_attention" else full_mask
            )
            h = lm.layers[li](h, layer_mask, pos_ids, None if ple is None else ple[:, :, li])

        use_role = (
            role_probe is not None
            and role_probe.tap_layer == lid_probe.tap_layer
            and role_probe.input_dim == lid_probe.input_dim
        )
        pending: list[tuple[Optional[mx.array], Optional[mx.array], int]] = []
        for i in range(int(h.shape[0])):
            idx_np = np.flatnonzero(body_masks[i])
            tok_cnt = int(idx_np.size)
            if tok_cnt == 0:
                pending.append((None, None, 0))
                continue
            feats = pool_text_windows(
                h[i, mx.array(idx_np)],
                window_tokens=lid_probe.window_tokens,
                hop_tokens=lid_probe.hop_tokens,
                single_window_max=lid_probe.single_window_max,
            )
            lp = lid_probe.window_probabilities_from_features(feats)
            rp = role_probe.window_probabilities_from_features(feats) if use_role else None
            pending.append((lp, rp, tok_cnt))

        mx.eval([p for lp, rp, _ in pending for p in (lp, rp) if p is not None])
        out = [
            (
                np.asarray(lp, dtype=np.float32) if lp is not None else None,
                np.asarray(rp, dtype=np.float32) if rp is not None else None,
                tok_cnt,
            )
            for lp, rp, tok_cnt in pending
        ]
        del h, emb, ple, ids, attn, pending
        if self.clear_cache_after_call:
            mx.clear_cache()
        return out

    def embed_videos(
        self,
        videos: Sequence[Union[str, Path, bytes]],
        *,
        texts: Optional[Sequence[Optional[str]]] = None,
        task: Optional[str] = None,
        fps: int = 1,
        max_frames: int = 32,
        max_soft_tokens: Optional[int] = None,
        add_timestamps: bool = False,
        with_audio: bool = False,
        dim: Optional[int] = None,
    ) -> np.ndarray:
        items = [
            MultimodalItem(
                text=texts[i] if texts is not None else None,
                videos=[v],
                task=task,
                with_video_audio=with_audio,
            )
            for i, v in enumerate(videos)
        ]
        return self.embed_items(
            items,
            dim=dim,
            max_soft_tokens=max_soft_tokens,
            fps=fps,
            max_frames=max_frames,
            add_timestamps=add_timestamps,
        )

    def embed_file(
        self,
        path: Union[str, Path],
        *,
        task: Optional[str] = None,
        dim: Optional[int] = None,
        max_soft_tokens: Optional[int] = None,
        fps: int = 1,
        max_frames: int = 32,
        with_audio: bool = False,
        max_text_chars: int = 24000,
    ) -> tuple[np.ndarray, str, str]:
        """Embed a local file by auto-detected modality; returns (embedding, modality, preview)."""
        p = Path(path).expanduser().resolve()
        modality = classify_file(p)
        if modality is None:
            raise ValueError(f"Unsupported file extension for {p.name}")

        if modality in ("text", "code"):
            raw_text = p.read_text(encoding="utf-8", errors="replace")
            content = raw_text[:max_text_chars]
            preview = " ".join(content[:220].split())
            vec = self.embed_texts(
                [content],
                task=task or "Document",
                titles=[p.name],
                dim=dim,
            )[0]
            return vec, modality, preview

        if modality == "image":
            vec = self.embed_images([p], max_soft_tokens=max_soft_tokens, dim=dim)[0]
            with Image.open(p) as im:
                preview = f"{im.width}x{im.height} {im.format or p.suffix.lstrip('.').upper()}"
            return vec, modality, preview

        if modality == "audio":
            vec = self.embed_audio([p], dim=dim)[0]
            probe_tag = ""
            if self._last_audio_probes:
                pr = self._last_audio_probes[0]
                probe_tag = (
                    ", silence"
                    if pr.is_silence
                    else f", {pr.label} p_en={pr.p_en_speech:.3f}"
                )
            preview = f"audio ({p.suffix.lstrip('.').lower()}, {p.stat().st_size // 1024} KB{probe_tag})"
            return vec, modality, preview

        if modality == "video":
            vec = self.embed_videos(
                [p],
                fps=fps,
                max_frames=max_frames,
                max_soft_tokens=max_soft_tokens,
                with_audio=with_audio,
                dim=dim,
            )[0]
            preview = f"video ({p.suffix.lstrip('.').lower()}, {p.stat().st_size // 1024} KB)"
            return vec, modality, preview

        raise ValueError(f"Unhandled modality {modality!r}")
