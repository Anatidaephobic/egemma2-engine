# Windows port of egemma2-engine: research on embeddings runtimes and the Windows landscape

Compiled 2026-12-12. Every claim cites a page I read for this report. Anything **[memory]** comes from background knowledge and was not checked against a page during this research, so verify it before relying on it. Several pages came back as cached copies; where the fetch reported a retrieval date, it is given.

---

## 1. EmbeddingGemma 2: model ids and runtime support

### 1.1 What the model is

- **Official id:** `google/embeddinggemma-2`. It is Apache-2.0, **not gated**, `library_name: transformers`, architecture `embedding_gemma2`, class `EmbeddingGemma2Model`, 744.4M parameters, one `model.safetensors` of about 1.49 GB in bf16. ([HF repo](https://huggingface.co/google/embeddinggemma-2), [config.json](https://huggingface.co/google/embeddinggemma-2/blob/main/config.json))
- **Launch:** about 2026-10-06. That is the date of Google's developer guide and the date the model was added to transformers. ([Google dev guide, Oct 6 2026](https://developers.googleblog.com/en/embeddinggemma-2-the-developer-guide/), [transformers docs](https://huggingface.co/docs/transformers/model_doc/embedding_gemma2))
- **Components:**
  - text: 270M (130M backbone plus 140M per-layer embedder)
  - vision encoder: 170M (`gemma4_vision`)
  - audio encoder: 300M (`gemma4_audio`)
- **Context and output:** 8,192-token context shared by all modalities. Output is 768-d, with MRL truncation to 512, 256 or 128 (re-normalise after slicing).
- **Selective loading:** `config_kwargs={"vision_config": None, "audio_config": None}` gives text only (270M). Dropping only `audio_config` gives text plus image/video (440M). Dropping only `vision_config` gives text plus audio (570M). ([model card](https://huggingface.co/google/embeddinggemma-2))
- **Precision is the key porting constraint.** The card says: *"Run inference in `bfloat16` or `float32`. Do not use `float16`… In `float16` the model returns NaN or silently degraded embeddings."* This affects Windows paths that default to fp16, such as DirectML/WinML GPU EPs, GGUF F16 and older GPUs without bf16. ([model card](https://huggingface.co/google/embeddinggemma-2))
- **Prompts:** queries use `task: search result | query: …`. Documents use `title: {title|none} | text: …`. Code search uses `task: code retrieval | query: …`. The full list is in `config_sentence_transformers.json`.
- **Media defaults:** images cost 280 soft tokens by default (budget 70 to 1120). Video is sampled at 1 fps, capped at 32 frames by default. Audio is mono 16 kHz at about 25 tokens per second.
- **Media placeholders:** `<|image|>`, `<|video|>`, `<|audio|>`.
  - **Gotcha relevant to an indexer:** a literal `<|image|>` string inside a code file broke the multimodal processor ([ai-muninn test, 2026-10-07](https://ai-muninn.com/en/blog/embeddinggemma-2-knowledge-base-test)). The Windows port should keep the same escaping or sanitising the Mac engine does, or add it.

### 1.2 Library versions

- **transformers:** has native classes `EmbeddingGemma2Config`, `EmbeddingGemma2TextModel`, `EmbeddingGemma2Model`, `EmbeddingGemma2Processor` and `EmbeddingGemma2VideoProcessor`.
  - The docs say the model was "contributed… on 2026-10-06" and the source links point at v5.22.1. I could **not** find the first release that shipped it.
  - The checkpoint was saved with `5.18.0.dev0`.
  - A third-party test ran successfully on **transformers 5.19.0** with torch 2.14.1. So **≥5.19 works, and the exact minimum is unconfirmed.** ([transformers docs](https://huggingface.co/docs/transformers/model_doc/embedding_gemma2), [ai-muninn](https://ai-muninn.com/en/blog/embeddinggemma-2-knowledge-base-test))
- **sentence-transformers:** **≥ 6.1.0 is required.** `config_sentence_transformers.json` pins this: older versions "ignore the order of multimodal dict inputs and cannot put several images or texts into a single embedding."
  - Install with `pip install -U "sentence-transformers[image,audio,video]" transformers`.
  - The reference was built with PyTorch 2.14.0+cu130.
  - Text, image, audio, video and interleaved input all work through `model.encode(...)` and `encode_query` / `encode_document`.
  - Audio needs `librosa`. ([config](https://huggingface.co/google/embeddinggemma-2/blob/main/config_sentence_transformers.json), [dev guide](https://developers.googleblog.com/en/embeddinggemma-2-the-developer-guide/))

### 1.3 Converted and quantised repos on Hugging Face

All of these were seen through the Hub API on 2026-12-12.

| Repo | Format | Modalities in files | Notes |
|---|---|---|---|
| `onnx-community/embeddinggemma-2-ONNX` | ONNX: separate `model`, `vision_encoder` and `audio_encoder` graphs, each in fp32, fp16, q8 (`_quantized`), q4 and q4f16 | **Text, image, audio, video** (video goes through the vision encoder) | Made for Transformers.js (`library_name: transformers.js`); 466k downloads. Sizes: fp32 2.93 GB total, q8 850 MB, q4 473 MB. Worst-case cosine to fp32: fp16 0.9998, q8 0.9997, q4 0.975 (text 0.988). The card says 4-bit hurts audio most. ([card](https://huggingface.co/onnx-community/embeddinggemma-2-ONNX)) |
| `vespa-engine/embeddinggemma-2-ONNX` | ONNX | not checked | Low download count |
| `ggml-org/embeddinggemma-2-GGUF` | GGUF BF16 and Q8_0, plus `mmproj-…` BF16 and Q8_0 | Text GGUF; the mmproj holds the vision/audio towers | Official ggml-org conversion |
| `unsloth/embeddinggemma-2-GGUF` | BF16, F16, Q8_0, UD-Q4/5/6_K_XL, plus mmproj BF16, F16 and Q8_0 | Same layout | Unsloth's guide warns against FP16 ([guide](https://unsloth.ai/docs/models/embeddinggemma-2)) |
| `mlx-community/embeddinggemma-2-{8bit,6bit,5bit,4bit,mxfp8,mxfp4,nvfp4}` and `nativ-community/*` | MLX | n/a on Windows | What the Mac engine uses today |
| `litert-community/embeddinggemma-2-740m-litert-lm`, `…-text-vision-440m-litert-lm` | LiteRT-LM | per name | Google AI Edge, mobile-focused |
| `FluidInference/embeddinggemma-2-coreml`, `anemll/…-ane` | Core ML / ANE | Apple only | n/a |

### 1.4 Runtime support matrix

| Runtime | EG2 text | EG2 image/video/audio | Windows-native? | Evidence and caveats |
|---|---|---|---|---|
| **PyTorch + transformers + sentence-transformers** | Yes | **Yes, all four** | Yes (CUDA, CPU; ROCm preview) | Reference implementation. This is the only path where every modality is confirmed. |
| **ONNX Runtime** (Python `onnxruntime`) | Yes (ONNX files exist) | Graphs exist for vision and audio | Yes | The card only documents **Transformers.js (JS) usage**, with no Python ORT example. Using it from Python means **re-implementing the processor**: tokenizer, image patching and soft-token budget, 16 kHz log-mel audio features, video frame sampling, then mean-pool and normalise. **Unconfirmed in practice.** On WebGPU the card says to keep batches under about 2,700 tokens. |
| **Transformers.js** | Yes | Yes (text, image, audio, video; Node needs manual media decoding) | Yes (Node CPU) | Documented on the ONNX card |
| **llama.cpp** | **Yes**, arch `gemma-embedding2`, added by ggml-org PR #30054 and present by llama.cpp "v0.7.0" per the llama-cpp-rs bump ([PR](https://github.com/utilityai/llama-cpp-rs/pull/1175)). Older builds fail with "unknown model architecture: 'gemma-embedding2'" ([ai-muninn](https://ai-muninn.com/en/blog/embeddinggemma-2-knowledge-base-test)). | **Not confirmed.** mmproj files are published. PR #29556 (OpenAI-style image, audio and video content arrays on `/v1/embeddings`) was still **open** on 2026-09-28 ([PR](https://github.com/ggml-org/llama.cpp/pull/29556)). Unsloth's guide documents text only: `--embeddings --pooling mean --ctx-size/--batch-size/--ubatch-size ≤8192` ([guide](https://unsloth.ai/docs/models/embeddinggemma-2)). | Yes, with prebuilt CUDA, Vulkan and CPU builds **[memory]** | llama-cpp-python 0.3.36 on PyPI did not yet load it (per an [HF discussion](https://huggingface.co/unsloth/embeddinggemma-2-GGUF/discussions/4)). |
| **Ollama** | Yes: `embeddinggemma-2` with tags `270m`, `440m`, `570m`, `740m` | Tag table lists "Text, Image" for 440m and 740m, but **`/api/embed` accepts text only**, so image embedding through the API is not possible per the docs. No audio. | Yes | ([library](https://ollama.com/library/embeddinggemma-2), [/api/embed docs](https://docs.ollama.com/api/embed.md)). `/api/embed` supports `dimensions` for MRL. |
| **LM Studio** | Listed as a launch partner. Community GGUFs (for example `turintech/embeddinggemma-2-artemis`) load as text embedders. | Not shown | Yes | ([fonearena launch list](https://www.fonearena.com/blog/494313/google-embeddinggemma-2.html), [LM Studio page](https://lmstudio.ai/turintech/embeddinggemma-2-artemis/revisions)). No first-party note confirms which runtime version is needed. |
| **vLLM** | Yes (`embedding_gemma2` module, "latest" docs) | Text, vision, audio per the class docs | **No** (Linux; WSL2 only) **[memory for the Windows part]** | ([vLLM API](https://docs.vllm.ai/en/latest/api/vllm/model_executor/models/embedding_gemma2/)) |
| **TEI** (text-embeddings-inference) | **No evidence.** The README lists Gemma3 / EmbeddingGemma-300m only. The latest release I saw was v1.9.4 (Sep 15). | No | No official Windows build | ([releases](https://github.com/huggingface/text-embeddings-inference/releases), [README](https://github.com/huggingface/text-embeddings-inference)) |
| **Infinity** | **Unconfirmed.** v3 (2026/10) is a Rust/LibTorch rewrite claiming multimodal; the model catalogue was not checked. | ? | Docker/NVIDIA focus | ([README](https://raw.githubusercontent.com/michaelfeil/infinity/main/README.md)) |
| **Optimum (ONNX export)** | **Unconfirmed.** I found no `embedding_gemma2` exporter, so use onnx-community's files instead. | ? | Yes | Not found |
| **MLX / mlx-vlm** | Yes | Yes | **No** (Apple only) | Current Mac backend |

**For comparison, EmbeddingGemma 1 (`google/embeddinggemma-300m`)** was text only, **gated** (Gemma licence), architecture `gemma3_text`, from Sept 2025. It shipped with broad day-one support:
- sentence-transformers ≥5.0 and transformers ≥4.56.2
- TEI ≥1.8.1
- Transformers.js / ONNX
- LangChain, LlamaIndex, Haystack and txtai ([HF blog, Sep 4 2025](https://huggingface.co/blog/embeddinggemma), [Hub](https://huggingface.co/google/embeddinggemma-300m))
- **[memory]** Ollama and LM Studio also supported it. EG2's text-only coverage is now similar, but multimodal coverage outside PyTorch and Transformers.js is thin.

---

## 2. Inference runtimes on Windows

- **PyTorch + CUDA (NVIDIA):** first-class Windows wheels **[memory]**, and the model's reference was built on cu130.
  - Use **bf16 on Ampere (RTX 30) or newer**.
  - Turing (RTX 20 / GTX 16) has no native bf16, so use fp32 there. Never fp16.
  - EG2 fits easily: about 1.5 GB in bf16 for all towers, about 0.55 GB for text only. VRAM is never the bottleneck on a 6 GB+ card. Activation memory grows with batch × tokens, especially video (up to 32 frames × 140 tokens).
  - Watch out for this: a third party saw unbounded MPS memory growth on macOS when re-using one process, fixed with `empty_cache()` and `max_seq_length=2048`. Expect similar care with CUDA caching. ([ai-muninn](https://ai-muninn.com/en/blog/embeddinggemma-2-knowledge-base-test))
- **PyTorch + ROCm on Windows (AMD):** official but narrow.
  - "AMD Software: PyTorch on Windows" with ROCm 7.2 (release notes 2026-01-21) needs Adrenalin 26.1.1 and Windows 11 64-bit.
  - Supported hardware: RX 9070/9060 XT, RX 7900 XTX, PRO W7900/R9700, and Ryzen AI Max / AI 300 APUs. ([AMD RN](https://www.amd.com/en/resources/support-articles/release-notes/RN-AMDGPU-WINDOWS-PYTORCH-7-2.html))
  - Treat it as optional, not the default.
- **torch-directml:** last release 0.2.5.dev240914 (Sep 2024), labelled "Public Preview / Alpha". Effectively stale, so **avoid it**. ([PyPI](https://pypi.org/project/torch-directml))
- **ONNX Runtime execution providers:**
  - **DirectML EP** is "in sustained engineering". New work goes to **Windows ML**, which is Microsoft's Windows-maintained copy of ORT with the same APIs. It dynamically downloads vendor EPs on Windows 11 24H2+: NVIDIA `NvTensorRtRtx` (RTX 30+), `AMDGPUExecutionProvider`, Intel `OpenVINOExecutionProvider`, Qualcomm `QNNExecutionProvider` (Snapdragon X NPU), AMD `VitisAI` (NPU), plus experimental WebGPU. ([DML EP](https://onnxruntime.ai/docs/execution-providers/DirectML-ExecutionProvider.html), [WinML overview](https://learn.microsoft.com/windows/ai/new-windows-ml/overview), [WinML EPs](https://learn.microsoft.com/en-in/windows/ai/new-windows-ml/supported-execution-providers))
  - The WinML docs show **C#/C++ and NuGet only**. Python support for WinML's EP catalogue was **not confirmed**. From Python, use the `onnxruntime`, `onnxruntime-gpu` and `onnxruntime-directml` PyPI packages **[memory for package names]**.
  - DML caveats: one `Run` per session at a time, no memory-pattern optimisations, and free dimensions are slower.
  - NPU EPs (QNN, VitisAI) generally want static shapes and fp16 or int8 quantisation. Given EG2's fp16 warning, the NPU path is **high-risk and would need its own parity testing**.
- **OpenVINO (Intel CPU, iGPU, NPU):** `openvino` 2026.5.1 (2026-12-09) has Windows x86-64 wheels for Python 3.11+. ([PyPI](https://pypi.org/project/openvino)) EG2 would need an OpenVINO-convertible ONNX/IR, which is unconfirmed.
- **llama.cpp on Windows:** prebuilt CUDA, Vulkan and CPU binaries exist **[memory]**. EG2 text works on new builds. It is a good **low-RAM text-only fallback** (Q8_0 is 310 MB; UD-Q4_K_XL is 176 MB). Multimodal is unconfirmed (see §1.4).
- **Ollama on Windows:** a native app **[memory]**. EG2 text works through `/api/embed` with `dimensions`; there is no image or audio through the API.
- **Quantisation on Windows:**
  - **bitsandbytes** now officially ships Windows wheels for CUDA (x86-64 and arm64), ROCm (RDNA only), Intel XPU and CPU (AVX2). LLM.int8 needs CC 7.5+, NF4/FP4 CC 6.0+. ([bnb install docs](https://huggingface.co/docs/bitsandbytes/en/installation))
  - **But for a 270M to 740M model, 8-bit or 4-bit buys little.** Text-only bf16 is about 0.55 GB. bnb int8 also changes numerics relative to the verified MLX 8-bit / PyTorch bf16 parity.
  - **torchao** int8 weight-only is a plausible alternative **[memory; Windows wheel status not checked]**.
  - **ONNX int8** (`_quantized`, cos 0.9997) is the best-characterised small-footprint option.
- **Memory behaviour:**
  - On CUDA, weights live in VRAM and the host keeps only a small RAM copy after load.
  - CPU-only runs keep everything in RAM: fp32 all-towers is about 3 GB, text-only fp32 about 1.1 GB.
  - Load only the towers a job needs. For example, a text-only indexer process and a separate media process keep RAM down on laptops.

---

## 3. Existing Windows local semantic-search and embeddings tools

| Tool | What it does | Windows | Embedding model / runtime | Multimodal | Open source | Local-only |
|---|---|---|---|---|---|---|
| **Windows Search, "improved" / Semantic Indexing (Copilot+)** | Natural-language search in File Explorer, taskbar and Settings over docs (txt, pdf, docx, doc, rtf, pptx, ppt, xls, xlsx) and images (jpg, png, gif, bmp, ico). 6 languages. | Copilot+ PCs only (40+ TOPS NPU); shipped from the May 2025 update | Undisclosed on-device models ("AI Semantic Analysis" component) | Text plus images | No | Indexing is on-device, but results can include OneDrive and taskbar web results ([MS](https://www.microsoft.com/en-us/windows/learning-center/find-files-fast-with-improved-search), [Windows Central](https://www.windowscentral.com/software-apps/windows-11/how-to-get-started-with-semantic-indexing-on-windows-11)) |
| **App Content Search (`AppContentIndexer`)** | API for apps to index **their own** text and images, semantic plus lexical, with a persisted local index | Windows App SDK 2.0 **Experimental 4**; does not index the file system | Undisclosed | Text plus images | No | Yes ([docs](https://learn.microsoft.com/en-us/windows/ai/apis/app-content-search)). A separate "Semantic Search and Knowledge Retrieval API" is private preview ([docs](https://learn.microsoft.com/windows/ai/apis/semantic-search)). |
| **Windows File Explorer MCP connector** | MCP tools for agents (`search_files`, `read_text_file`, …). On Copilot+ PCs `search_files` adds natural-language semantic search. | Pre-release (page dated 2025-11) | OS semantic index | as OS | No | Yes ([docs](https://learn.microsoft.com/en-us/windows/ai/mcp/file-connector)). I found no Microsoft page using the exact phrase "Windows Semantic Index". |
| **Recall (Copilot+)** | Opt-in snapshot timeline with text and visual "describe it" search, local OCR | Copilot+ (40 TOPS, 16 GB RAM, BitLocker, Hello) | Undisclosed | Screens (text plus visual) | No | Yes, encrypted local ([MS support](https://support.microsoft.com/en-gb/windows/retrace-your-steps-with-recall-aa03f8a0-a78b-4b3e-b0a1-2eb8ac48701c)) |
| **Everything (voidtools)** | Instant filename search built from the NTFS MFT and USN journal; ES CLI; a service lets it run without admin | Yes | none | **No content or semantic search** | Freeware, closed source | Yes ([Wikipedia](https://en.wikipedia.org/wiki/Everything_(software)), [service doc](https://www.voidtools.com/support/everything/everything_service)); 1.5.0.1424b beta current ([site](https://www.voidtools.com/everything-1.5a/)) |
| **PowerToys Command Palette** | Launcher with a WinRT extension SDK (C#, C++/WinRT, Rust, Python via pythonnet) | Yes | none built in | n/a | Yes (MIT) | Yes. The "EverythingPal" extension bridges to Everything ([extension](https://microsoft.github.io/CmdPal-Extensions/extensions/everythingpal.everythingpal/), [third-party docs mirror](https://www.mintlify.com/microsoft/powertoys/utilities/command-palette)). **A natural front-end for this engine.** |
| **AnythingLLM Desktop** | RAG chat over documents | Yes | Built-in all-MiniLM-L6-v2 on CPU; or Ollama, LM Studio, LocalAI, cloud | Text | Yes (MIT **[memory for licence]**) | Optional ([docs](https://docs.anythingllm.com/setup/embedder-configuration/local/built-in)) |
| **GPT4All LocalDocs** | Chat with local folders | Yes | Nomic Embed | Text | Yes | Yes ([review 2026](https://mljourney.com/gpt4all-review-2026-is-it-still-worth-using/)) |
| **Khoj** | Personal AI "second brain" with search and chat | pip, or Docker via WSL2; desktop app is a client | Not named on the setup page | Text (image search not documented) | Yes (AGPL **[memory]**) | Optional ([docs](https://docs.khoj.dev/get-started/setup)) |
| **semtools (LlamaIndex)** | Rust CLI: `search`, `workspace`, `parse`, `ask` | npm/cargo; Windows not stated | model2vec `potion-multilingual-128M` (static) | Text | Yes | search is local; parse uses LlamaParse cloud ([README](https://raw.githubusercontent.com/run-llama/semtools/HEAD/README.md)) |
| **`llm` (Simon Willison)** | `llm embed`, `embed-multi --files`, `similar` with SQLite storage and brute-force cosine | Yes (Python) | Plugins: `llm-sentence-transformers`, `llm-clip` (images), Ollama | Text plus images via plugin | Yes | Yes with local plugins ([docs](https://llm.datasette.io/en/stable/embeddings/cli.html)) |
| **Semantra** | Local web UI for semantic search over text and PDF | "OS independent" | mpnet default (MiniLM, SGPT, OpenAI) | Text | Yes | Yes; **stale** (last release Aug 2024) ([PyPI](https://pypi.org/project/semantra)) |
| **rclip** | CLI photo search with text/image queries, incremental local index | **Yes, MSI installer** | OpenCLIP ViT-B/32 (PyTorch, inferred) | Images | Yes | Yes; 4.1.3 (2026-11-17) ([PyPI](https://pypi.org/project/rclip)) |
| **Immich** | Self-hosted photo library with CLIP smart search | Docker Desktop / WSL2 only, "strongly discouraged"; Postgres cannot live on NTFS | CLIP / SigLIP in its ML container **[memory for models]** | Images | Yes (AGPL **[memory]**) | Yes ([requirements](https://docs.immich.app/installation/requirements)) |
| **txtai** | Python embeddings DB and pipelines | Yes | Any sentence-transformers model (EmbeddingGemma 1 integration listed) | Text, image via CLIP **[memory]** | Yes | Yes ([HF blog](https://huggingface.co/blog/embeddinggemma)) |
| **LM Studio, Jan, Msty** | Desktop LLM apps with document-chat/RAG; LM Studio serves `/v1/embeddings` | Yes | llama.cpp GGUF embedders | Text | LM Studio and Msty closed; Jan open **[memory]** | Yes **[memory]** |
| **ripgrep-all (rga), Fluent Search, Listary** | Keyword or launcher search (rga reads PDFs, Office files, archives) | Yes | none | No semantic search **[memory]** | rga open; others closed **[memory]** | Yes |

**Takeaway:** no existing Windows tool combines a background file indexer, one **multimodal** embedding space (text, code, image, audio, video), hybrid FTS, and MCP plus OpenAI-compatible APIs:
- Microsoft's semantic index is closed, Copilot+-only and not programmable over the file system.
- The open tools are text-only RAG chat apps, or CLIP-only photo search.

---

## 4. Windows file watching, indexing and OS integration

**Change detection**
- **ReadDirectoryChangesW:** per-directory and recursive, needs only `FILE_LIST_DIRECTORY`.
  - **On buffer overflow it returns 0 bytes or `ERROR_NOTIFY_ENUM_DIR`, so you must rescan.**
  - Network shares cap the buffer at 64 KB.
  - Size and mtime events can lag until data is flushed. ([docs](https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-readdirectorychangesw))
- **watchdog 7.1.1** (2026-11-21, Python ≥3.11) uses ReadDirectoryChangesW / **ReadDirectoryChangesExW** (Win10 1709+) with IOCP. ([PyPI](https://pypi.org/pypi/watchdog))
- **watchfiles** wraps the Rust `notify` crate **[memory]**. notify's Windows backend uses ReadDirectoryChangesW with a 64 KiB buffer and emits a `Rescan` event on overflow ([source](https://docs.rs/crate/notify/latest/source/src/windows.rs)). Either library works if the engine treats overflow as "rescan subtree". The Mac FSEvents code likely already has a similar "must scan subdirs" path.
- **NTFS USN change journal:** volume-wide, persistent across restarts and reboots, and cheap catch-up after downtime (a record ID plus `NextUsn`).
  - Creating or deleting it requires Administrators ([docs](https://learn.microsoft.com/en-us/windows/win32/fileio/creating-modifying-and-deleting-a-change-journal)). Reading it means opening a volume handle (`\\.\C:`), which in practice needs elevation. The docs I read did not state this explicitly.
  - That is why Everything uses a service for non-admin indexing ([voidtools](https://www.voidtools.com/support/everything/everything_service)).
  - Recommendation: make it optional (an elevated helper or service). Default to ReadDirectoryChangesW plus a periodic mtime/size reconciliation scan.
- **Everything ES CLI / SDK** as a discovery source: very fast filename enumeration if the user has Everything running. It is optional, and its licence is freeware closed-source.
- **Windows Search index** as a source: query `SystemIndex` over OLE DB / ADO (`ISearchQueryHelper` builds SQL from AQS). It covers only indexed locations. Use it for candidate discovery or metadata, not as the truth source. ([docs](https://learn.microsoft.com/en-us/windows/win32/search/-search-3x-wds-qryidx-searchqueryhelper)) The provider name `Search.CollatorDSO` is **[memory]**.

**Scheduling, power and load**
- **launchd LaunchAgent → Task Scheduler.** `schtasks /create /sc ONLOGON` or `/sc ONIDLE /i N`, `/rl LIMITED`, `/it`. AC-only and stop-on-battery settings (`DisallowStartIfOnBatteries`, `StopIfGoingOnBatteries`) are XML-only, so ship a task XML and register it with `/xml`. ([schtasks](https://learn.microsoft.com/en-us/windows-server/administration/windows-commands/schtasks-create)) Alternatives: a per-user Startup shortcut or a `HKCU\…\Run` key **[memory]**.
- **Power:** `GetSystemPowerStatus` gives `ACLineStatus`, `BatteryLifePercent`, and **`SystemStatusFlag` (1 = battery saver on, Win10+)**. Subscribe with `RegisterPowerSettingNotification(GUID_POWER_SAVING_STATUS)` ([docs](https://learn.microsoft.com/en-us/windows/win32/api/winbase/ns-winbase-system_power_status)). WinRT `PowerManager.EnergySaverStatus` (Disabled / Off / On) is the modern equivalent ([docs](https://learn.microsoft.com/en-us/uwp/api/windows.system.power.energysaverstatus)). `psutil.sensors_battery()` works on Windows ([psutil API](https://psutil.io/api/)).
- **Thermal:** `psutil.sensors_temperatures()` is **not available on Windows** ([psutil API](https://psutil.io/api/)). There is no public user-mode equivalent of macOS `thermalState`. WMI `MSAcpi_ThermalZoneTemperature` needs admin and is unreliable **[memory]**. Use CPU load, battery-saver state and GPU utilisation (NVML) as proxies.
- **CPU load:** `psutil.getloadavg()` is emulated on Windows by a 5 s background thread and returns zeros at first. Prefer `cpu_percent()`.
- **Priority:** lower the process priority with `psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)` or `IDLE_PRIORITY_CLASS`, plus `ionice(IOPRIO_LOW)` ([psutil API](https://psutil.io/api/)). This replaces macOS QoS background classes.

**Content extraction**
- **OCR (replacing Apple Vision), three options:**
  - (a) `Windows.Media.Ocr` through **PyWinRT** `winrt-Windows.Media.Ocr` (latest 2026-10-31, Python ≥3.11). Use `OcrEngine.TryCreateFromUserProfileLanguages()`. It depends on installed OCR language packs and caps image size via `MaxImageDimension`. ([PyPI](https://pypi.org/project/winrt-windows-media-ocr), [API](https://learn.microsoft.com/uwp/api/windows.media.ocr.ocrengine))
  - (b) The newer **Windows AI `TextRecognizer`** (`Microsoft.Windows.AI.Imaging`) is better but **requires an NPU** ([docs](https://learn.microsoft.com/windows/ai/apis/text-recognition)).
  - (c) **RapidOCR** (`pip install rapidocr onnxruntime`, Apache-2.0 code and models, PP-OCR-derived, Chinese and English by default) is cross-platform and good for parity ([README](https://raw.githubusercontent.com/RapidAI/RapidOCR/main/README.md)). Tesseract is the classic fallback **[memory]**.
  - Note: the older `winsdk` package is superseded by per-namespace `winrt-*` packages **[memory]**.
- **PDF:** **pypdfium2** (Apache-2.0/BSD **[memory; licence page not fetched]**) for text and page rendering. **PyMuPDF is AGPL-3.0 or an Artifex commercial licence** (v2.2, 2026-11-25) ([PyPI](https://pypi.org/pypi/pymupdf)), so avoid it unless the project is AGPL-compatible.
- **HTML rendering:** replacing WKWebView, either WebView2 (Evergreen runtime preinstalled on Win11, via `pywebview` or the WebView2 COM API) or Playwright + Chromium (heavier, about 150 MB+). **[memory]**

**File-system hygiene**
- **Cloud placeholders (OneDrive Files On-Demand):** placeholders carry `FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS` (0x400000). **Reading content hydrates them.** Microsoft's guidance is not to read such files unnecessarily ([placeholder guidance](https://learn.microsoft.com/en-us/windows-hardware/drivers/ifs/placeholders_guidance)).
  - Also check `RECALL_ON_OPEN` (0x40000), `OFFLINE` (0x1000), `PINNED` and `UNPINNED`. Use attribute-only enumeration (`FindFirstFileExW` / `os.scandir` → `st_file_attributes`), and index metadata only unless the user opts in. (Constant values and the `FILE_FLAG_OPEN_NO_RECALL` approach are **[memory/unverified]**.)
- **Reparse points and junctions:** skip `FILE_ATTRIBUTE_REPARSE_POINT` directories by default, to avoid loops such as the legacy junctions `Application Data` and `My Documents` and their recursion **[memory]**.
- **Hidden and system:** skip `FILE_ATTRIBUTE_HIDDEN|SYSTEM` by default **[memory]**.
- **Long paths:** MAX_PATH is 260. Use the `\\?\` prefix (about 32,767 characters, no `.`/`..` normalisation), or `LongPathsEnabled=1` plus the `longPathAware` manifest (Win10 1607+). python.exe ships long-path-aware, but the registry key must still be set ([docs](https://learn.microsoft.com/en-us/windows/win32/fileio/maximum-file-path-limitation); python.exe manifest is **[memory]**).
- **Default exclusions** **[memory]**:
  - `C:\Windows`, `C:\Program Files`, `C:\Program Files (x86)`, `C:\ProgramData`
  - `%LOCALAPPDATA%` and `%APPDATA%` (or all of `AppData`), `$Recycle.Bin`, `System Volume Information`, `$WinREAgent`, `Recovery`, `PerfLogs`, `C:\Windows.old`, `MSOCache`
  - `pagefile.sys`, `hiberfil.sys`, `swapfile.sys`, `DumpStack.log*`
  - `%TEMP%`, `node_modules`, `.git`, `__pycache__`, `.venv`, WSL VHDX files, and `OneDrive` placeholders (metadata only)
  - Default roots: `%USERPROFILE%\{Documents,Desktop,Downloads,Pictures,Music,Videos}`, the same set the File Explorer MCP connector exposes.

---

## 5. Recommendation

1. **Primary backend: PyTorch + sentence-transformers ≥6.1 + transformers ≥5.19, with `google/embeddinggemma-2`.**
   - It is the only Windows-native path with confirmed text, image, audio and video support, and it matches the Colab parity probe (MLX 8-bit vs PyTorch bf16/fp32), so embeddings stay compatible with any Mac-built index.
   - Device and dtype: CUDA bf16 where `torch.cuda.is_bf16_supported()`, otherwise fp32. CPU fp32. **Hard-block fp16.**
   - Load only the needed towers per job.
   - Make ROCm-Windows an opt-in extra. Skip torch-directml.
2. **Secondary, for small and non-NVIDIA machines:** an ONNX Runtime backend using `onnx-community/embeddinggemma-2-ONNX` q8 (and later WinML/DirectML/OpenVINO EPs).
   - Start text-only, since the tokenizer plus mean-pool/normalise is simple. Add vision and audio once a Python preprocessor is ported and checked against the PyTorch reference (cosine ≥0.999 on the existing probe set).
   - Avoid `fp16` / `q4f16` on GPU EPs until checked for NaNs.
3. **Optional text-only fallback:** a llama.cpp `llama-server` sidecar (Q8_0 GGUF) or Ollama `embeddinggemma-2:270m`.
   - This matches the engine's OpenAI-compatible server design.
   - Run a parity check against bf16 before mixing vectors into one index.
4. **Mapping of macOS-native pieces:**

| macOS piece | Windows replacement |
|---|---|
| MLX / mlx-vlm | PyTorch CUDA/CPU (ONNX Runtime secondary) |
| FSEvents | watchdog or watchfiles, plus a periodic reconcile scan; USN journal only through an optional elevated service |
| launchd LaunchAgent | Task Scheduler XML (logon or idle trigger, AC-only conditions) via `schtasks /create /xml` |
| IOKit / pmset power | `GetSystemPowerStatus` (AC, battery %, battery saver) or `psutil.sensors_battery()` |
| Thermal state | No equivalent; use CPU load, battery saver and NVML GPU utilisation |
| QoS background class | `BELOW_NORMAL` or `IDLE` priority class plus low I/O priority |
| Apple Vision OCR | `winrt-Windows.Media.Ocr` by default; RapidOCR (ONNX) for consistent cross-platform results |
| PDFKit | pypdfium2 (not PyMuPDF, because of AGPL) |
| WKWebView | WebView2 (pywebview) or Playwright |
| Spotlight / mdfind | Windows Search `SystemIndex` (optional), Everything ES (optional) |
| iCloud placeholders | OneDrive `RECALL_ON_*` / `OFFLINE` attribute checks; never hydrate by default |
| Path handling | `\\?\`-safe paths, plus case-insensitive and Unicode-normalised path keys in SQLite |
