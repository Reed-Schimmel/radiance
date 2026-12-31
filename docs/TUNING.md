# Measuring a serve-config change on a live fleet

A per-model key in `radiance.yaml` (speculative depth, cache dtype, chunking, checkpoint
layout) is worth changing only if it measures faster on the target rig without moving the other
models. This is the protocol used for the Qwen4-35B-A3B IQ8R sweep
([`docs/QWEN4-35B.md`](QWEN4-35B.md)), written down so the next change can be checked the same
way. It assumes a fleet server (one process, models loaded on demand; see
[`docs/MULTIMODEL.md`](MULTIMODEL.md)) and a performance bench that reports per-tier decode,
prefill, TTFT and draft acceptance.

## Scope

- Change one model's entry at a time; every candidate overlays the captured baseline YAML, never
  the previous candidate.
- Engine code changes are out of scope here; this is for `radiance.yaml` keys.
- Record the hardware, build digest and bench settings with the result. A number without them
  is not reusable.

## Protocol

1. **Capture the baseline.** Dump the live `radiance.yaml` and keep it. Everything is compared
   against it, and the last step restores it.
2. **Per candidate:** overlay only the target model's keys onto the baseline, apply the config,
   wait for it to reach the engine, reload, **verify the effective flags**, load the model,
   bench, unload.
3. **Verify before benching.** `POST /admin/reload` reads the config file, not a request body.
   On Kubernetes the mounted ConfigMap lags the API object: measured ~2 minutes after
   `kubectl apply` on a live cluster, so a reload straight after the apply re-applies the
   previous YAML. Poll reload until the engine logs `model <id>: reconfigured`, then confirm the
   loaded flags in the log block for that load (e.g. `draft depth adaptive: 1..7 draft(s) a
   step ...`, `speculation: depth 7`). A bench whose profile name says one candidate but whose
   load printed another candidate's flags is measuring the wrong config. `POST
   /admin/reload/check` validates a candidate YAML body against the fleet without touching the
   file. A changed model entry is unloaded on reload.
4. **Keep the fleet quiet.** On an exclusive group, a request for the other model swaps the
   candidate out mid-bench. Do not drive the fleet (chat, probes that load a model, other
   clients) during a sweep. `GET /admin/fleet` shows which model is resident; runs where the
   candidate was evicted show no valid trials and are discarded, not averaged.
5. **Interleave and repeat.** Run baseline and candidates in the same process and on the same
   pod, alternating rounds (A B B A or round-robin), at least two rounds per candidate. Compare
   same-round pairs, not numbers from different days; clock/power state and host load can drift
   (log `rocm-smi --showpower --showclocks` if the node exposes it).
6. **Bench one stream at a time** for decode/TTFT: concurrency 1, at least two context tiers
   (8K and 32K), 3–5 repetitions. `llm-context-bench` on the fleet, for example:

   ```sh
   llm-context-bench --base-url http://<node>:18098 --model <model-id> --api-key "$KEY" \
     --profile "<tag>" --suite regular --lane performance --sizes 8k 32k \
     --concurrency 1 --repetitions 3 --engine generic --timeout 1800 \
     --input-size-tolerance-percent 3 --output results/<tag>.json
   ```

7. **Restore the baseline** config, reload, and warm the model the fleet normally keeps resident
   (e.g. the `preload: true` entry) so the next user does not pay a swap.

## Reading the numbers

- Report per-tier decode and prefill, TTFT, inter-token latency and draft acceptance. Decode at
  8K and 32K can move differently; a mean over tiers hides that.
- TTFT is prefill-dominated: a decode win should leave TTFT flat. A change that trades prefill
  for decode is a different decision.
- Draft acceptance explains speculative results: a jump from 0.14 to 0.50 with the same
  drafter means the verify/chain policy changed, not the hardware.
- The run-to-run floor on one node at concurrency 1 is a few percent for decode (and larger
  when acceptance is near a threshold). Treat a delta under ~5% as noise unless it repeats.
- Some keys are refused at load rather than ignored: read the startup log. For example
  `num-speculative-tokens: 2` or `4` on a DFlash2 block drafter fails with `query block has to
  be a power of two`, and the model stays `unsupported` until a valid config is reloaded.

## Recording a result

Put the recommendation where the config lives and the numbers where the model is documented:

- Model doc (`docs/QWEN4-35B.md`, `docs/ARCHITECTURES.md`, ...): the config snippet, the table
  (baseline vs candidate, per tier, acceptance/TTFT), what was refused or neutral, and the
  hardware/build scope.
- Chart/deployment values comment: one or two lines with the measured delta, so the next reader
  of `values.yaml` knows why the key is there.

Template:

| candidate | 8K tok/s | 32K tok/s | Δ vs baseline | acceptance | ITL ms | TTFT s |
|---|---:|---:|---:|---:|---:|---:|
| baseline | | | — | | | |
| candidate | | | | | | |

Measured on <rig, GPUs, TP, build/digest, bench settings>, same-pod interleaved rounds.
