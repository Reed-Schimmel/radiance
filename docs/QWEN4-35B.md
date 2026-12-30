# Qwen4-35B-A3B conversion

The BF16 [Qwen checkpoint](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c06f0c19d9411aba77f8d5948f69ae825c7161cb) declares `qwen4_moe`. Its 40-layer graph uses the `qwen4exp` plugin with 256 routed experts, top-8 routing, a hidden width of 2048 and an expert width of 512. The converter reads the BPE vocabulary and chat template from the release’s `tokenizer-compat/` directory.

Qwen’s Python encoder distinguishes literal user text from protocol markers. For example, asking it to quote `<|im_start|>` yields different input IDs from tokenizing the rendered Jinja string. The official compatibility tokenizer and Python encoder produced identical IDs on 143 ordinary raw strings and 64 sampled chat documents in a CPU check. See [Qwen’s tokenizer compatibility notes](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c06f0c19d9411aba77f8d5948f69ae825c7161cb/README-tokenizer.md#compatibility).

From a Radiance build with libr4d and libquant, export the BF16 reference with the native MTP block:

```sh
export RADIANCE_HOME="$PWD/build/radiance_home"
build/bin/rad-convert "$CHECKPOINT" --cpu --max-spec 3 \
    --kernels libr4d:libavx:libref -o qwen4-35b-a3b-bf16.rad
```

The [IQR-V4 recipe](../data/recipes/qwen4-35b-a3b-iqr-v4.recipe) uses four-bit trellis codes for routed gate/up projections and the W4NL codebook for their down projections. The MTP layer is block 40. The HC up projection uses 64-column groups, and the PLE table uses the scalar from Qwen’s [35B FP8 release](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/tree/7e689cc8aa1658cac9c3186dacd502852f312385).

Collect BF16-domain Grams from the same checkpoint. The [calibration script](../scripts/experiments/qwen4_35b_calibrate.py) uses the eager Transformers model, observes both expert projections and replays the checkpoint’s MTP block with the next token supplied by the corpus. It checks the number of captured routed rows in each layer. It accepts a chat Parquet file with a `messages` column, such as [HuggingFaceH4/no_robots](https://huggingface.co/datasets/HuggingFaceH4/no_robots/tree/e6f9a4ac5c37faeb744ba9ecf0473184d7f8105b). Run it with PyTorch, transformers 5.26.0, safetensors and pyarrow. Choose a fresh result directory.

```sh
python scripts/experiments/qwen4_35b_calibrate.py "$CHECKPOINT" "$CHAT_PARQUET" "$RESULTS" \
    --sequences 32 --length 256 --batch-size 2 --threads 16
```

Add `--device cuda` to calibrate on one ROCm GPU. The script places one decoder layer on the card at a time, keeps the PLE embedding table in host RAM and collects the draft activations on the same card. It computes the held-out reference logits with the original BF16 Transformers model on CPU in either mode. With a small GDN/QSA/PLE/MTP fixture, streaming and full residency on the same R9700 produced 13 byte-identical Gram files and identical expert energies over 128 tokens.

This example uses 8,192 trunk tokens and 8,160 adjacent teacher-forced pairs for MTP. A down projection gets its own Gram when it saw at least 2,048 routed rows. Other experts use their layer’s pooled Gram. Increase the corpus to give more experts their own Gram. The collector also writes the measured pre-down activation energy per expert and one held-out BF16 logit vector. To protect selected expert pairs, put their BF16 cast rules in a separate recipe and pass it ahead of the base recipe. Check the conversion log for missing-Gram or round-to-nearest fallbacks.

```sh
export CALIB="$(realpath "$RESULTS/bf16-grams")"
build/bin/rad-convert "$CHECKPOINT" --cpu --max-spec 3 \
    --kernels libr4d:libavx:libref --kv-cache-dtype i8 \
    --recipe data/recipes/qwen4-35b-a3b-iqr-v4-protected.recipe \
    --recipe data/recipes/qwen4-35b-a3b-iqr-v4.recipe \
    -o qwen4-35b-a3b-iqr-v4.rad
```

The [BF16 protection overlay](../data/recipes/qwen4-35b-a3b-iqr-v4-protected.recipe) used for the local export keeps ten routed experts from five layers in BF16. These five pairs accounted for 32.81–47.38% of the measured pre-down energy in their respective layers. Sixty-six expert down projections reached the 2,048-row threshold for individual Grams across the 40 trunk layers and one MTP layer. The remaining ones used pooled Grams.

The model has eight query heads per KV head and uses four-token QSA pages. The RDNA4 kernel catalogue provides this combination for BF16 and int8 KV caches. With `--max-ctx 4096 --max-tok 128 --max-spec 3 --plan-only`, both cache types resolve offline. The base recipe plans 22,149 logical weights, including 21,353 assigned a quantization rule, and estimates 39.14 GiB before expert protection. For GPU packing, replace `--cpu` with `--gpus 0` for one visible GPU or `--gpus 0,1` for two. This enables the trellis quantizer on those GPUs. Host-only quantizers still run on CPU. The 1,024 × 2,048 gate/up matrix of expert 0 in layer 0 was also checked with the Gram from 8,192 real calibration tokens. The CPU and R9700 produced identical bytes in all five planes. With OpenBLAS enabled at build time, one conversion including Hessian factorization took 7.24 seconds on CPU and 1.58 seconds on the R9700. The eight GQA8 kernel entries passed the device numerical checks for prefill, decode and both fused gate variants. See [MoE calibration](MOE-W4.md#calibration) for the Gram file format and per-expert down-projection fallback.

## Validated 35B export

The exported RAD2 file with the protection overlay contains 22,149 logical weights in 42,168,680,448 bytes (39.27 GiB). The PLE n-gram table accounts for 19.07 GiB and all routed expert projections, including MTP, account for 16.25 GiB. All 20,992 routed projections matched their expected plane layouts. The 333 vision tensors and the 20 protected expert projections matched the BF16 container byte for byte. The SHA-256 of the local export was `d8cf7e224461c9fca8ec0bb732eef5b2ecfcd43029670290712ce89ff39e57e0`.

Eight short passages in English, Chinese, code, arithmetic and JSON provided 217 next-token positions on identical input IDs. The Radiance comparisons used BF16 KV and disabled drafting. KL is measured from the reference distribution to the candidate.

| Reference | Candidate | Top-1 matches | Mean KL |
|---|---|---:|---:|
| Transformers BF16 on CPU | Radiance BF16 on CPU | 199/217 | 0.02402 |
| Transformers BF16 on CPU | Radiance IQR-V4 on R9700 | 193/217 | 0.03972 |
| Radiance BF16 on CPU | Radiance IQR-V4 on R9700 | 192/217 | 0.03887 |

These measurements cover short-text numerical agreement across the listed backends. In a separate TP1 generation check using int8 KV and three speculative tokens, the converted model completed `The capital of France is` starting with `Paris.` and accepted 6 of 18 proposed draft tokens over a 12-token reply. The same instance identified two 256 × 256 solid-color images as red and blue.

## Data-free IQ8R & DFlash2 drafter

For a calibration-free rotated-int8 export (54.19 GiB with vision and PLE table), use the [IQ8R recipe](../data/recipes/qwen4-35b-a3b-iq8r.recipe). RadixArk’s [Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) drafter can be bundled during conversion or merged into an existing `.rad` container with `--reuse`:

```sh
build/bin/rad-convert "$CHECKPOINT" --reuse qwen4-35b-a3b-iq8r.rad \
    --recipe data/recipes/qwen4-35b-a3b-iq8r.recipe \
    --draft-model /srv/models/hf/RadixArk/Qwen4-35B-A3B-Dflash2 \
    -o qwen4-35b-a3b-iq8r-df2.rad
```

A pre-built container is published at [StillDeadcode/qwen4-35b-a3b-iq8r-rtn](https://huggingface.co/StillDeadcode/qwen4-35b-a3b-iq8r-rtn).

### Serving IQ8R on 3× V620 (TP3): adaptive draft depth

Measured on 3× Radeon PRO V620 (`gfx1030`, 32 GiB each, `p2p: "off"`) with the bundled-DFlash2
IQ8R container (`qwen4-35b-a3b-iq8r-df2-1215.rad`), `tp: 3`, `tp-wire: exact`,
`kv-cache-dtype: i8`, `max-num-seqs: 2`, `max-num-batched-tokens: 2048`,
`num-speculative-tokens: auto`, `checkpoint-slots: 32`, `checkpoint-interval: 4096`,
`ngram-placement: ram`. Regular suite, concurrency 1, 8K and 32K tiers, 3 reps, two interleaved
same-pod rounds with the loaded flags verified from the engine log.

- **Recommendation:** set `draft-depth: adaptive` for this container on TP3. The block drafter's
  default operating point is depth 7; adaptive cuts the chain at 1..7 drafts a step when the
  head's top-probability product falls below 0.85 (`draft depth adaptive: 1..7 draft(s) a step
  ...` at startup).
- **Measured (decode tok/s, mean of the two rounds):**

| candidate | 8K | 32K | Δ vs default | acceptance | ITL ms (8K/32K) | TTFT s (8K/32K) |
|---|---:|---:|---:|---:|---:|---:|
| default (`num-speculative-tokens: auto`) | 111.1 | 109.6 | — | 0.14 | 9.00 / 9.13 | 1.41 / 5.46 |
| `draft-depth: adaptive` | 145.9 | 142.2 | +31% / +30% | 0.51 | 6.86 / 7.04 | 1.38 / 5.46 |
| `draft-depth: adaptive` + `draft-depth-load: on` | 142.2 | 140.3 | +28% / +28% | 0.49 | 7.03 / 7.13 | 1.40 / 5.49 |
| `draft-window: adaptive` | 136.1 | 132.5 | +22% / +21% | 0.35 | 7.35 / 7.55 | 1.42 / 5.51 |

  Prefill is unchanged within noise (≈6.0–6.1K tok/s at both tiers); TTFT is prefill-dominated.
- **What did not help or is refused:**
  - `draft-depth-load: on` (load-aware drafting, aimed at ≥5 concurrent sequences) adds nothing
    at `max-num-seqs: 2`.
  - `draft-window: adaptive` gains less, and the engine warns it is nondeterministic even at
    temperature 0 (varying verify width across steps); prefer `draft-depth: adaptive`.
  - `checkpoint-draft-window: true`, `draft-verify: block` / `traversal`, `draft-coupling: on`,
    and `checkpoint-interval: 2048` + `checkpoint-slots: 48` are neutral within the run-to-run
    spread.
  - `num-speculative-tokens: 2` or `4` is refused at load: DFlash2's convolution masks the block
    position with `block_size - 1`, so the query block has to be a power of two (2 draft tokens
    -> 3, 4 draft tokens -> 5, trained at 8); the model stays `unsupported` until a valid config
    is reloaded.
- **Verify:** the startup log prints `draft depth adaptive: 1..7 draft(s) a step ...`; a 3-rep
  one-stream 8K/32K bench should read ≈145/142 tok/s decode against ≈111/110 for the default.
  For the measurement protocol and its reload trap, see [`docs/TUNING.md`](TUNING.md).

The `num-speculative-tokens: 2` recommendation in "Calibrated community builds" below is for the
IQ4R-V4 MTP container on one R9700, not for this DFlash2 container.

## Self-calibrated IQ5R & IQ6R with a BF16 PLE table

[IQ5R](../data/recipes/qwen4-35b-a3b-iq5r-df2.recipe) and [IQ6R](../data/recipes/qwen4-35b-a3b-iq6r-df2.recipe)
quantise the routed experts as 5- or 6-bit trellis codes (GPTQ with one Gram a down-projection expert).
They keep the PLE n-gram table, router and hyper-connections in BF16, and bundle the DFlash2 drafter.
The Grams were recorded on the BF16 model over its own replies to public prompts, and are published at
[gostar77/qwen4-35b-a3b-hessians](https://huggingface.co/gostar77/qwen4-35b-a3b-hessians). IQ6R also
keeps 38 high-energy experts in BF16. Built containers:
[gostar77/qwen4-35b-a3b-iq5r-df2](https://huggingface.co/gostar77/qwen4-35b-a3b-iq5r-df2) (63.31 GiB) and
[gostar77/qwen4-35b-a3b-iq6r-df2](https://huggingface.co/gostar77/qwen4-35b-a3b-iq6r-df2) (67.19 GiB).

The measurements below are KL against the BF16 container on 223 held-out documents (651,762
positions, radiance 2.6.0). "Stable" positions are those the int8-KV control moves by less than 0.01.

| Candidate | Mean KL | Median KL | Top-1 | Stable-position mean KL |
|---|---:|---:|---:|---:|
| IQ6R | 0.1566 | 0.00403 | 91.15 % | 0.01386 |
| IQ5R | 0.1648 | 0.00470 | 90.75 % | 0.01495 |
| IQ8R (data-free) | 0.1689 | 0.00448 | 90.77 % | 0.01443 |
| BF16 weights, int8 KV | 0.1366 | 0.00309 | 91.95 % | 0.00146 |

Over long sequences the model amplifies any perturbation. BF16 weights with only the KV cache in int8
already reach a mean KL of 0.137, so compare quants by median, tail, top-1 or stable-position KL
rather than mean KL alone. Measured per band of four layers, expert sensitivity differs by less than
4×, so uniform widths beat whole-bit mixed allocations at the same size.

## Calibrated community builds

GPTQ-calibrated containers built with this pipeline, with the MTP block and vision encoder kept:

- [davetha/Qwen4-35B-A3B-Radiance-IQ4R-V4](https://huggingface.co/davetha/Qwen4-35B-A3B-Radiance-IQ4R-V4)
- [davetha/Qwen4-35B-A3B-Uncensored-Radiance-IQ4R-V4](https://huggingface.co/davetha/Qwen4-35B-A3B-Uncensored-Radiance-IQ4R-V4)
- [davetha/Qwen4-35B-A3B-Uncensored-Radiance-IQ8R](https://huggingface.co/davetha/Qwen4-35B-A3B-Uncensored-Radiance-IQ8R)

On one R9700 at tp 1, the IQ4R-V4 build decoded fastest with MTP depth 2. Mean decode over a BetterBench quick run, in tokens per second:

| `num-speculative-tokens` | 0 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| Decode (tok/s) | 138 | 215 | 204 | 192 | 173 |

Set `num-speculative-tokens: 2` for this model rather than leaving it at `auto`.
