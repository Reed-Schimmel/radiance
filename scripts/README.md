# scripts/

Harnesses that drive a running engine: bring a model up, measure it, and assert on what comes back
over the wire. They are versioned with the engine so measurements stay reproducible, and each
header records its method (why a window is sampled the way it is, which counter to trust), which is
hard to reconstruct from the number alone.

Scripts that start a server or a conversion run the build at `$BUILD`, by default `build/` in the
checkout the script is in, and default to containers under `$HOME/models/rad/` and checkpoints under
`$HOME/models/<org>/<name>`. A script that starts a server first stops any `radiance` already
running (`oracle.sh` only the one on its own port) and logs to `$HOME/<script>.log`. Most defaults
are environment overrides (`M=` for the container, `P=` for the port, and so on); each script's
header lists its own. A script that starts a server passes its settings as a flag list to
`radiance-flags BIN FLAGS...`, which writes them as the YAML file the server reads (with `rad-yaml`,
beside BIN) and runs `BIN --config FILE` in its place. Scripts that only attach to a live server
need `curl` and `jq`; `cardclock.py`, `agentreplay.py` and `stampgaps.py` need `python3`. Scripts find each other through `$(dirname "$0")`.

General-purpose utilities live directly in `scripts/`; model- and rig-specific serving/tracing/benchmark
harnesses live under `scripts/experiments/`.

## Bringing a model up / preparation

| | |
|---|---|
| `hfget.sh` | Fetches a Hugging Face repo with `curl` and `jq`. Resumable, and skips the duplicate weight formats a repo often carries beside its safetensors. A server whose `model` is a repo id runs it. |
| `serve-common.sh` | Shared shell helpers (`rad_stop_server`, readiness wait, logging) sourced by serving harnesses. |
| `calib_st2gram.py` | Converts engine calibration safetensors (`hessian_upper` packed f32 upper triangles) into the quantiser's `RADGRAM2` symmetric Gram files (`gram.r0.<linear>.bin`, hard-linked per reading linear). |
| `engram_tables.py` | Builds Engram hash tables from a DeepSeek-V4.1 / Hy4-Flash release's `tokenizer.json` and `config.json` for `rad-convert --add`. |
| `imatrix_merge.py` | Merges split `ffn_gate_exps`/`ffn_up_exps` imatrix entries into fused `gate_up` entries for HF/GGUF conversion. |
| `experiments/mcserve.sh` | MiniCPM5-2B IQ8R with its DSpark drafter (`minicpm5-2b-iq8r.rad`, int8 KV cache), left running on :8100. |
| `experiments/fnserve.sh` | Qwen3.8-Flash-Next, the production container `w4nl64-i8lm.rad`, left running on :8100. |
| `experiments/fnstop.sh` | Stops whichever server is running and waits for the process to exit. |
| `experiments/convdspark.sh` | Rebuilds the container `mcserve.sh` serves, with the drafter merged and every linear rotated int8 (`data/recipes/minicpm5-2b-iq8r.recipe`). |
| `experiments/convfn.sh` | Rebuilds the container `fnserve.sh` serves from `data/recipes/qwen4exp-w4nl64-i8-hc8m.recipe`. Needs `CALIB=<dir>`. |
| `experiments/ernie55_iq8r_hybrid.py` | Builds a hybrid ERNIE-5.5-Flash checkpoint directory pairing BF16 trunk weights with symlinked MXFP4 routed expert shards. |
| `experiments/qwen4_35b_calibrate.py` | Calibration helper for Qwen4-35B-A3B conversion (`docs/QWEN4-35B.md`). |
| `experiments/krea2_native.py` | Rewrites a Krea 2 DiT single file in Krea's own key names (`turbo.safetensors`) as diffusers' transformer file, bytes unchanged (`docs/GUIDE.md`). |
| `experiments/krea2_outfill.py` | Outfills an image through a live Radiance server's `/v1/images/edits` endpoint, optionally captioning it first via an OpenAI-compatible VLM. |
| `experiments/krea2_rebalance_calib.py` | Measures the constant of each Krea 2 rebalance preset (`rebalance`: balanced, detail, subtle). Needs torch and transformers. |
| `experiments/kv-common.sh` | Shared shell helpers for the `experiments/kv-*.sh` KV-streaming harnesses. |

## Measuring

| | |
|---|---|
| `cstep2.sh` | Steady-state decode ms/step at each concurrency, against a live server. Waits until exactly C sequences are running before sampling and re-checks at the end, since a window with fewer than C at either edge measures no single concurrency. Model-agnostic (`P=` picks the port). |
| `experiments/dprofd.sh` | Per-op device timing (`profile-ops`) at depth and concurrency on the 27B dense model with its DFlash2 drafter (`qwen3.8-27b-iq8r-dflash.rad`); starts its own server on :8129 and needs a ~16K-token prompt (`PROMPT=<file>`). The counters are cumulative and a run starts with prefill, so one dump mixes prefill and decode; difference two dumps taken after prefill has ended. |
| `experiments/fnpf.sh` | Prefill throughput of the server on `$P`, over the repository's own markdown, with a fresh nonce per rep so the prefix cache cannot serve it. Prints card temperature and clock beside every rep. |
| `agentreplay.py` | Several agent conversations at once against a live server, each growing turn by turn to `--context` tokens and handing tasks to subagents that share its system prompt while it waits (`--rewrite`: a client that replaces its last message every turn). Prints per kind of turn how much of the prompt the cache served and how many continuing turns prefilled their history again, and the prefix-cache counters across the run. The conversations follow `--seed` and carry a fresh nonce, so two servers (one flag apart, restarted between) are sent the same work and share nothing with an earlier run. Takes the key from `--api-key-file`, never the command line. |
| `experiments/fnconc.sh` | What a long prefill costs the decoders running beside it, and the prefill's own time, measured together: alone, then contended, with a warm pass discarded. |
| `experiments/fntrace.sh` | A Flash-Next prefill under `rocprofv3`, on its own server, with the `/stats` link counters across the same request, giving the MoE GEMM's streamed-read rate. |
| `experiments/mctrace.sh` | A MiniCPM5-2B decode trace under `rocprofv3`, on its own server, formatted for `libr4d/isa/tsum.sh`, mainly for its `blocks` column. |
| `experiments/ident.sh` | Run-to-run reproducibility at a fixed configuration: one hash per (temperature, question), to compare against another run of the same configuration. A speculative run need not match a non-speculative one byte for byte (the split-K count is chosen from M, so reduction orders differ and a near-tie can flip late in a long answer), but a divergence within the first sentence or two is a defect. |
| `cardclock.py` | What holds each card's clock under sustained load, and which card a tensor-parallel step waits for (the slowest rank ends the step). Reads every AMD card's `gpu_metrics` table ten times a second and counts a throttler bit only when the clock is lower while it is set (some firmware keeps a bit on at idle). Shows the engine's step counters per window, so a slow window is attributed to slower steps, fewer tokens per step or host time between steps. Drives its own greedy load, or with `--watch` only samples a server under real traffic; `--compare` shows two saved runs side by side. Read-only on the cards. |
| `experiments/kv-union.sh` | How large a ring must be: the union of distinct blocks one `kv_resolve` launch selects at 64k/128k-token prompts, the ring climbed from the 32 768-token floor until no launch overflows. Reports resolves, lookups, misses, the largest union and prefill time, and the overflow message verbatim; its last arm decodes a ~34k-token history past the floor ring against streaming off and passes only if the ring evicted. |
| `experiments/kv-parity.sh` | That a ring covering the group's context streams nothing and changes no output byte: a dense and a sparse prompt without the key and with `kv-resident: 4096` (the whole `max-model-len x max-num-seqs`), compared byte for byte, with `profile-ops` showing no `kv_resolve` issued. |
| `experiments/kv-multiturn-recall.py` | Whether planted facts survive twenty turns whose history outgrows the ring: the same transcript with streaming off and with `kv-resident: 32768` under `max-model-len: 65536`, a code planted at turn 2 and a surname at turn 5 asked at turn 20 (~49k prompt tokens). Fails if the off arm missed the cache on continuing turns or the on arm streamed nothing. |
| `experiments/kv-stage-parity-64k.sh` | The prefill stage: streaming off against `kv-resident: 32768` on a ~64k-token document, so every chunk past 32 768 tokens takes the one-layer stage; byte-identical output, the staged copies checked in layer order, and both arms' VRAM split printed. A run that takes the ring instead fails. |
| `statsdump.py` | Records `/stats` to a JSONL file, one row per poll (`--every`, default 1 s), so the dashboard's figures can be read back over time on a machine without a Prometheus scraper. A row is the engine's snapshot verbatim plus the poll's time `t` and the gap since the last good poll `dt_s`; nothing is derived. The file is appended to and rotated at `--max-mib` (default 256, five generations). A failed poll leaves no row; a run that wrote no row, or can no longer write its file, exits 1. The key is taken from `--api-key` or `RADIANCE_API_KEY`. |
| `stampgaps.py` | Reads the CSV that `RADIANCE_AQL_STAMP=N` writes (every dispatch of one recorded pass in N on card 0, start and end) and prints per kind of pass (told apart by tape length) the median wall, the busy time as the union over the queues, the idle share, the gap before an ordered start (p50, p90, sum) and the kernels by share of the dispatch time. The idle share is what chained launches could win at most, the gaps what they would remove. Stamping costs throughput of its own when passes are short (one in 50: 0.3 % at one GLM-5.3 stream, 4 % at eight), so take N larger at high concurrency. |
| `experiments/oracle.sh` | Every op compared against libref on the operands the model issued, which rad-kbench cannot do: its operands are its own (dense, rank 2), while the engine's are arena slices and weights loaded from a file. Starts its own server on :8302. Read it for `MISMATCH` lines, and for `NOT CHECKED` lines naming rows whose weight layout has no published inverse and so cannot be compared. |
| `expert_stats_report.py` | Reads the file `--expert-stats` writes and prints, per routed layer, the share of selections taken by the top 5/10/20 % of experts, the Gini coefficient, the experts never selected, and decode against prefill: each one's top-20 % share, the share of decode selections landing on prefill's top-20 % experts, the Jaccard overlap and the total-variation distance. The self-check line compares each layer's selections with its observed tokens × top_k, which is exact unless the drain lost histograms. Read it before spending expert bits or pinning a hot set: a layer's total is the same at every layer (top-k routing), so the totals rank nothing — the concentration and the decode/prefill disagreement do. Two layers with the same total can need opposite spending. |

## Regression checks against a live server

These cover what `tests/chat_test.cpp` cannot: the server, the wire format, and a real model's
output. `experiments/mcagent.sh` and `experiments/mcdecl.sh` start their own MiniCPM5-2B server through `experiments/mcserve.sh`.

| | |
|---|---|
| `dspark_qos_regression.py` | Repeatable DSpark serving and QoS smoke test against two live Radiance servers (prefix cache off vs on): compares streamed latency, token rates, Prometheus counter deltas, >512-token prefill/decode, drafting rejection, disconnect accounting, EOS/stop/tool protocol behavior and seeded determinism. |
| `experiments/fndrop.sh` | Clients that disconnect mid-request, at points derived from a timed full request: the server must stay up and keep answering a reference question identically. |
| `tierident.sh` | Whether a session that left VRAM comes back byte for byte, attention blocks and recurrent state both. The repeat from VRAM is the control: without it a differing hash proves nothing, since a cache hit could be tie-divergent. A run where nothing moved is a failure. On a hybrid model the linear-state checks are counters, not hashes: a lost snapshot does not show in the text, because the engine replays from further back and produces the same answer. Needs a server started with `--prefix-cache-mib 512`. |
| `experiments/tiercross.sh` | The same check with two sessions in flight, the only way to catch one being served the other's context or state. Compares each restore against that session's device-hit run rather than its cold one, because a hybrid session's reuse is clamped to the last reachable checkpoint and a cold run reuses nothing. |
| `experiments/mctools.sh` | The tool-call shapes hardest to parse: an array argument, two calls in one reply, prose before a call, plain chat with tools available. Asserts `finish_reason` and that no `<function`/`<param`/CDATA marker reaches content. |
| `experiments/mcstream.sh` | Tool-call replies streamed, asserting on raw SSE fragments rather than the assembled message. Streamed content cannot be retracted, so a repair applied at the end is not a fix. |
| `experiments/mcagent.sh` | What speculation is worth on an agentic workload: `/v1/chat/completions` with tools, a constrained decode. Speculation on and off alternate across restarts because the speculation depth is a server-level setting. |
| `experiments/mcdecl.sh` | How often the drafter proposes, by context length. `draft_acceptance_ratio` is conditional on having drafted, so it can look healthy while tokens per step collapse; blocks per step separates the two. |
