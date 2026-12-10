# Supported Architectures

Radiance loads architecture `.so` plugins from `$RADIANCE_HOME/architectures/` (current ABI: **50**). Every plugin is selected by `(arch_id, quant_descriptor)` from the container or checkpoint metadata.

Common rule: legacy 1.x block-FP8, MXFP4 trunk, M2XFP4 and ParoQuant containers are refused at startup (`linear_retired` in `arch/common/rad_linear.h`). Serve BF16, IQ8R, IQR-V4, EXL3-V3, W4A8 or GGUF containers instead.

---

## Text & Multimodal LLMs

| Plugin | Arch ID(s) | Models & Highlights |
|---|---|---|
| `arch/qwen35_bf16`, `qwen35_fp8` | `qwen35`, `qwen35moe` | Qwen3.5 / 3.8 dense (27B etc.) & Qwen3.5 / 3.6 MoE (35B-A3B), hybrid GDN + full attention, M-RoPE vision/video, DFlash2 / MTP drafter, control vectors (`qwen35_fp8` claims both `fp8_e4m3` and `w8a8_fwht128`) |
| `arch/qwen4exp_fp8` | `qwen4exp`, `qwen4_moe` | Qwen3.8-Flash-Next MoE and Qwen4-35B-A3B (the same architecture at hidden 2048, 40 layers, 256 experts; `model_type: qwen4_moe` maps to `qwen4exp`; QSA on 4-token pages at 4, 6, 8 and 12 queries a KV head, so any of TP1/2/4; see [`docs/QWEN4-35B.md`](QWEN4-35B.md)), QSA sparse attention ([`docs/QSA.md`](QSA.md)), IQR-V4 / W4-W6 / int8 / GGUF experts, PLE n-gram table, vision, DFlash2 / MTP drafter |
| `qwen35_exl3` (out-of-tree) | `qwen35`, `qwen35moe` (`exl3i`) | Qwen3.5 dense & MoE with EXL3-V3 trellis linears (`mad` codebook, `exl3i`, RDNA4), MTP, vision |
| `arch/qwen3vl` | `qwen3vl` | Qwen3-VL dense (e.g. 32B W4A8) with DeepStack vision features & M-RoPE |
| `arch/gemma3` | `gemma3` | Gemma 3 & TranslateGemma 27B (BF16 / IQ8R / W4A8, DFlash2) |
| `arch/gemma4`, `gemma4_bf16` | `gemma4` | Gemma 4 dense (12B/31B) & MoE (26B-A4B), sliding-window + global KV, vision, E2B/E4B audio, IQR/IQ8R-V4, DFlash2 / MTP, control vectors |
| `gemma4_exl3` (out-of-tree) | `gemma4` (`exl3i`) | Gemma 4 dense & MoE with EXL3-V3 trellis linears (`exl3i`, RDNA4), vision/audio, assistant/DFlash drafter |
| `arch/glm5next` | `glm5next` | GLM-5.3-Flash, MLA with int8 or rotated int6 (i6r) latent cache (`plugin/glm`), f16 KDA state, 4 mHC residual streams, vision, native serial MTP |
| `arch/deepseek41` | `deepseek41` | DeepSeek-V4.1-Flash, MLA + sparse sink attention, GGUF / tiered experts, vision, DSpark drafter |
| `arch/ernie55` | `ernie55` | Baidu ERNIE-5.5-Flash-Preview, IQ8R / block-FP8 trunk, MXFP4 or IQR-V4 experts, bf16 or i8 DSA latent cache, TP3 EP, DSpark drafter |
| `arch/gptoss` | `gptoss` | OpenAI GPT-OSS 20B (24L/32E) & 120B (36L/128E), alternating 128-window & full sink GQA 64/8 (`head_dim` 64), YaRN 131K, Harmony reasoning & tools, IQ8R trunk + IQR-V4 experts, TP 1/2/4/8 |
| `arch/bailing_hybrid*` | `bailing_hybrid` | Ling-3.0-flash / tiny (IQ8R + 5 GGUF variants: `iq4_nl`, `q4_K_M`, `q5_K_M`, `q6_K`, `q8_0`), MLA paged prefill |
| `arch/nemotronh` | `nemotronh` | NVIDIA Nemotron-3.5-Bolt-74B-A9B hybrid Mamba/attention/MoE, IQ2_XXS/IQ8R, LiliCorr drafter |
| `arch/flint` | `flint` | Recursive Flint 39.8B-A2.5B, sink attention + 513 sliding window, IQ8R |
| `arch/inkling2` | `inkling2` | Inkling 2 Mini loop backbone, relative attention (`RADIANCE_REL_COMPACT_MIN`), vision, DFlash2, `hc=1` control vector |
| `arch/museglimmer`, `museglimmer_ct` | `museglimmer` | Meta Muse Glimmer 30B (BF16, W4A8, IQ8R, IQR-V4), windowed ViT + video, DFlash2 |
| `arch/llama_fp8`, `llama_dense_fp8` | `llama` | LLaMA-family & MiniCPM5-2B (BF16, IQ8R, DSpark / DFlash2 drafters) |
| `arch/spark25_bf16`, `spark25_w8a8` | `spark25` | Spark X2.6 4B (BF16, IQ8R, thinking + tool calls, DSpark drafter, TP 1/2/3/4/8) |
| `arch/lfm2_bf16`, `lfm3_bf16` | `lfm2`, `lfm3` | LiquidAI LFM2 / LFM2-VL and LFM3-1.7B (BF16 / IQ8R) |
| `arch/hyv3` | `hyv3` | Tencent Hy-Memory-30B-A3B (BF16, W4 GPTQ, GGUF) |
| `arch/hyv4flash` | `hyv4flash` | Tencent Hy4-Flash MoE (BF16 / IQR, Engram, Dragonfly/MLA, vision, DFlash2 / MTP) |
| `arch/raon1mini` | `raon1mini` | KRAFTON Raon-1 mini 30B-A4B sparse MoE (BF16 / MXFP8 import, DFlash2 drafter) |
| `arch/unlimitedocr_bf16` | `unlimitedocr` | Baidu Unlimited-OCR with DeepEncoder vision tower |
| `arch/clef`, `arch/laya` | `clef`, `laya` | Decision / SystemOne models (`/v1/systemone`, `/v1/decisions`); hs-decide-1-flash too, served by the `qwen35` plugins with `--set decision.type=hsdecide` |
| `arch/readout_bf16`, `readout_w8a8` | `readout` | 255-code readout decision models on the Qwen3.5 / 3.8 trunk (BF16 / IQ8R, TP1 or TP2): full attention over the whole prompt, recurrent depth, one prompt a question on the pooled path (templates below) |

### Decision readout templates

`rad-convert <release> --arch readout --set decision.type=readout` (IQ8R: add `--recipe data/recipes/qwen35-readout-iq8r.recipe --set quantization_config.quant_method=w8a8 --set quantization_config.fmt=fwht128`) reads `decision_config.json` and adds `readout.safetensors`. `decision.readout.template` picks the release's prompt and answer form (`core/server/adapters/readout_<template>.cpp`): set from GLiDE's `prompt_format` and d3's `format_id` (`d3-code-readout-v1`), else given with `--set decision.readout.template=<template>`.

A readout container's `layer_types` is read as its layer schedule as written, so releases whose full-attention layers do not follow `full_attention_interval` (such as d3-edge) are served. Non-readout Qwen3.5 containers keep the interval check.

| Template | Releases |
|---|---|
| `meteor` | chiranko PKU-KCL-Meteor-v1.5-0.8B / 2B / 4B / 9B / 27B (f32 readout, text only) |
| `d3` | vLLM-SR Decision 3.0 (d3-edge / d3-mini, f32 readout, text only; `format_id` `d3-code-readout-v1`) |
| `glide` | fastino GLiDE-0.8B / 2B; pictures as image parts of the state (27B ships the tower) |
| `adjudex` | newsbang Adjudex (4B v7, 9B v5, 27B v5), up to four pictures in `images`; 0.8B v7 (`attention_mode: block_bidirectional`) is refused at convert |
| `glide` | fastino GLiDE-9B / 27B, with the `midloop` recurrent depth |
| `pplx` | perplexity-ai pplx-decider-flash-v1.3 and pplx-decider-v1.3 (27B) (joint_config protocol 4, separate layout, pictures in `images`; Locate not served; v1.2's protocol 3, every question inline in one sequence, is not) |

## Image, Video, Audio & 3D Generation

| Plugin | API | Models & Highlights |
|---|---|---|
| `arch/qwenimage21` | `/v1/images/*` | Qwen-Image 2.1 & 2.1-Turbo (IQ8R, text-to-image and up to 10-ref edits, 2048x2048 default) |
| `arch/qwenimageeditplus` | `/v1/images/edits` | Qwen-Image-Edit-2511 (multi-image instruction editing, Qwen2.5-VL ViT encoder, `flow_euler` renorm) |
| `arch/mossimage` | `/v1/images/*` | MOSS-Image (prompt-to-image, FLUX.2 VAE decoder, BF16 / IQ8R / LoRA) |
| `arch/krea2` | `/v1/images/*` | Krea 2 Raw & Turbo (IQ8R, text-to-image, instruction editing, registered outfill) |
| `arch/flux3` | `/v1/images/*` | FLUX.3 [klein] base & distilled (IQ8R, text-to-image and up to 10-ref edits) |
| `arch/ideogram46` | `/v1/images/*` | Ideogram 4.6 [dev] (BF16 / IQ8R, text-to-image and up to 4-ref edits, logit-normal 12-step schedule, 2048x2048 default) |
| `arch/sdxl` | `/v1/images/*` | Stable Diffusion XL & single-file finetunes (Illustrious, NoobAI, Pony) |
| `arch/anima` | `/v1/images/*` | Anima (BF16) |
| `arch/esrgan`, `realplksr`, `dat`, `kandinskyimagesr` | `/v1/images/edits` | Image filter upscalers: ESRGAN, RealPLKSR, DAT (BF16) and Kandinsky ImageSR 2.0 (BF16 / IQ8R, multi-scale & creativity levels) |
| `arch/minimaxh3` | `/v1/videos` | MiniMax-H3 & FastH3 (int8/W4A8 DiT, stereo audio, optional 2x latent upscaler, ComfyUI node in `integrations/`) |
| `arch/ltx2` | `/v1/videos` | LTX-2.5 base & distilled (IQ8R, video + stereo audio, LoRA support) |
| `arch/wan` | `/v1/videos` | Wan 2.2 TI2V-5B (text-to-video & first-frame I2V, 24 fps MP4, UniPC BH2) |
| `arch/breeze` | `/v1/audio/speech`, WS | Breeze-TTS-2 (BF16, 24 kHz mono, streaming + live `/v1/audio/speech/stream`) |
| `arch/fishomni` | `/v1/audio/speech` | Fish Audio drama-3 (int8, 44.1 kHz mono, speaker tags & voice cloning) |
| `arch/ming3tts` | `/v1/audio/speech` | Ming-3.0-TTS 0.5B (BF16, 44.1 kHz mono, streaming; preset, IP and designed voices, `instructions`, `language`, zero-shot cloning from `references`; long inputs read 24 words a piece) |
| `arch/minimaxmusic3` | `/v1/audio/speech` | MiniMax-Music3 (BF16, 44.1 kHz stereo songs from lyrics + prompt) |
| `arch/hunyuan3d2` | `/generate`, `/send` | Hunyuan3D-2 3D shape generation |

## Embeddings, Rerankers & ASR

| Plugin | API | Models & Highlights |
|---|---|---|
| `arch/embgemma2` | `/v1/embeddings` | EmbeddingGemma 2 (BF16, text/image/video/audio embeddings) |
| `arch/qwen3_embed` | `/v1/embeddings`, `/v1/rerank` | Qwen3-Embedding & Qwen3-Reranker (0.6B, 4B, 8B; BF16 or experimental FFN IQ8R) |
| `arch/nemotron35_embed` | `/v1/embeddings`, `/v1/rerank` | Nemotron-3.5-Embed (1B/8B, text + Pixtral vision) & Rerank 8B |
| `arch/nomicbert` | `/v1/embeddings` | `nomic-embed-text-v2-moe` (BF16) |
| `arch/modernbert` | `/v1/embeddings`, `/classify` | ModernBERT encoders and sequence classifiers (BF16) |
| `arch/qwen3asr_bf16` | `/v1/audio/transcriptions`, `/v1/realtime` | Qwen3-ASR 1.7B (BF16, 30 languages, batch & live WebSocket transcription) |

---

## Per-Model Notes & Traps

### Qwen3-VL (`qwen3vl`)
Convert BF16 checkpoints with `data/recipes/qwen3vl-32b-w4a8.recipe` (`rad-convert <hf_dir> -o qwen3-vl-32b-w4a8.rad --recipe data/recipes/qwen3vl-32b-w4a8.recipe --max-ctx 262144`). Set `mm-max-patches: 0` in YAML for a text-only deployment; no speculative drafter is paired.

### Qwen3-Embedding & Qwen3-Reranker (`qwen3_embed`)
Serve Hugging Face checkpoints directly (`tp: 1`), or quantise FFNs with `data/recipes/qwen3-retrieval-ffn-iq8r-rtn.recipe`. Reference parity scripts live in `tests/gen/qwen3_retrieval_reference.py` and `tests/gen/mkqwen3retrievalgolden.py`.

### Recursive Flint (`flint`)
Convert with `data/recipes/flint-iq8r.recipe`, adding `data/flint-zero-bias.safetensors` (`--add`) and `deploy/chat-templates/flint-chat-template.jinja` (`--chat-template`). Uses sink attention with a 513-token sliding window; serve via `radiance.yaml` (`tp: 2`, `kv-cache-dtype: i8`).

### TranslateGemma 27B (`gemma3`)
Its upstream chat template expects structured language-pair turns and rejects plain health-check turns at startup; set `override-chat-template: deploy/chat-templates/gemma3.jinja` and send formatted prompts to `/v1/completions` if needed.

### DeepSeek-V4.1-Flash (`deepseek41`) & GLM-5.3-Flash (`glm5next`)
- **DeepSeek-V4.1:** Serve with `placement: expert_tiered`, `kv-cache-dtype: fp8`, `ngram-placement: disk`, `expert-profile: data/deepseek41-expert-profile.json`, and `expert-split` on asymmetric PCIe links.
- **GLM-5.3:** Ensure `plugin/glm` is ahead of `libr4d` (`server.kernels: glm,libr4d,libavx,libref`) for fused SwiGLU and int8 MLA kernels. For native serial MTP speculative decoding (`num-speculative-tokens: 3`), use the MTP-enabled container (`AustinM731/glm-5.3-flash-iqr-v4-mtp`, which appends layer 45's 599 `mtp.*` weights to the base IQR-V4 container).

### Krea 2 Instruction Editing & Outfill (`krea2`)
Convert with `--set pipeline.krea_reference_encoder=1 --recipe data/recipes/krea-2-iq8r.recipe`. An edit container keeps its conditioning store resident (`~0.94 GiB` at 1 ref / 1 MP / 8 lanes, up to `6.3 GiB` at 2 refs / 4 MP / 8 lanes; scales linearly with `max-num-seqs`). Send `POST /v1/images/edits` with `images: [...]` (up to `image-gen-max-refs: 2`, optional `ref_boost`; masks are rejected). For Registered Outfill, pass `"outfill": {"horizontal": "center", "vertical": "center"}` (or use `scripts/experiments/krea2_outfill.py`).

### Ideogram 4.6 [dev] (`ideogram46`)
Convert the diffusers pipeline directory with `rad-convert <Ideogram-4.6-dev> --recipe data/recipes/ideogram-4.6-iq8r.recipe -o ideogram-4.6-dev-iq8r.rad` (or `ideogram-4.6-bf16.recipe`); the converter rewrites the pipeline's value orders into the plugin's (`transformer.radiance_layout = 1`), so a container from an older `rad-convert` is refused. It samples 12 Euler steps without guidance on the release's logit-normal schedule (mean `1.25 + 0.25 ln(px / 512^2)`), and references go to `POST /v1/images/edits` (up to 4, each shrunk to 2048x2048 of area and snapped to 32 px). Serves with `tp: 1` or `tp: 2`. The release's magic-prompt LoRA (a prompt rewriter for the text encoder) is not carried.

### Wan 2.2 TI2V-5B (`wan`)
Convert with `rad-convert <Wan2.2-TI2V-5B-Diffusers> --recipe data/recipes/wan-2.2-ti2v-5b-bf16.recipe -o wan-2.2-ti2v-5b-bf16.rad`. Serve with `tp: 1` and `max-num-batched-tokens: 32768`. Emits 24 fps MP4 (`4 * chunks - 3` frames, up to 31 chunks, max 1280x704, sides divisible by 32); pass `input_reference` for first-frame I2V.

### EXL3-V3 Plugins (`qwen35_exl3`, `gemma4_exl3`, out-of-tree)
Target RDNA4 (`exl3i`, `^gfx12`) with the `mad` codebook. The EXL3-V3 kernel, quantiser and architecture plugins (`exl3i`, `exl3quant`, `qwen35_exl3`, `gemma4_exl3`) are maintained out of tree and built against an installed radiance prefix (see [`docs/PLUGIN.md`](PLUGIN.md)).

### OpenAI GPT-OSS (`gptoss`)
Upstream releases ship MXFP4 experts at width `2880` (not a multiple of `256` for IQ8R / `128` for IQR-V4). Run `python3 tools/gptoss_prep.py <hf_dir> <out_bf16_dir> --pad 3072` first to dequantise MXFP4, de-interleave `gate_up` into `[gate | up]`, and zero-pad `2880 -> 3072` with exact folded RMSNorm scaling (`w * sqrt(15/16)`, `eps * 15/16`), then convert with `data/recipes/gpt-oss-20b-iq4r-v4.recipe` or `data/recipes/gpt-oss-120b-iq4r-v4.recipe` against recorded Hessians (`CALIB=<dir>`). Serve 20B with `placement: all_vram` (`tp: 1/2/4`, or Strix Halo `libhalo`), and 120B with `tp: 4, placement: all_vram, max-model-len: 131072` on 4× 32 GiB cards (or `placement: expert_tiered` on 1–2 cards).
