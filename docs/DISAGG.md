# Disaggregated Prefill

Disaggregated prefill runs separate **prefill** and **decode** `Engine` instances inside one Radiance fleet process on disjoint GPUs ([`docs/MULTIMODEL.md`](MULTIMODEL.md)). The prefill end computes long prompts up to a handoff point and transfers the resulting KV blocks and recurrent/window state snapshot; the decode end computes the remaining tail tokens and generates without stalling active decode streams behind long prompt chunks.

For CLI/YAML reference and tuning notes, see [`docs/GUIDE.md`](GUIDE.md) §2–§3.

---

## 1. When to Use It

On a single engine, a step carrying a prefill chunk stalls every co-running decode stream for the chunk's duration. Disaggregating eliminates that trade-off: decode steps carry only decode rows and short prompt tails, while prefill steps run uninterrupted on dedicated cards.

Trade-offs:
- Each phase uses its own subset of cards (a lone request on an idle machine is slower than one engine spanning all cards).
- Model weights are loaded on both ends.
- Best suited for multi-user or mixed workloads where concurrent long prompts would otherwise stall decoding. Off unless configured.

---

## 2. Configuration

Both ends require the host tier's transfer (`prefix-cache-mib > 0`). Set `flex: {kv: {min-tokens: N}}` on pinned ends to pre-back KV capacity and avoid on-demand pool growth during handoff.

| Key / Flag | End | Default | Description |
|---|---|---|---|
| `prefill-model` / `--prefill-model` | Decode | none | Fleet model ID or virtual pool (`pool: [pre0, pre1]`) computing prompts |
| `handoff-pool-mib` / `--handoff-pool-mib` | Prefill | `0` (off) | Pinned host memory (MiB) for KV parcels in flight |
| `handoff-p2p-mib` / `--handoff-p2p-mib` | Decode | `0` (off) | Per-card VRAM staging (MiB) for direct GPU-to-GPU P2P KV & GDN/window handoff |
| `handoff-min-tokens` / `--handoff-min-tokens` | Decode | `1024` | Minimum uncached prefix length eligible for handoff |
| `handoff-mixed-quant` / `--handoff-mixed-quant` | Decode | `false` | Allow pairing distinct weight quantizations of the same base model |

### Example: Heterogeneous Mixed-Quant DP=2 Prefill -> TP=2 Decode with P2P Streaming

```yaml
models:
  pre0:
    model: /models/qwen-iq8r.rad
    cards: [0]
    tp: 1
    pin: true
    prefix-cache-mib: 4096
    handoff-pool-mib: 4096
  pre1:
    model: /models/qwen-iq8r.rad
    cards: [1]
    tp: 1
    pin: true
    prefix-cache-mib: 4096
    handoff-pool-mib: 4096
  pre-pool:
    pool: [pre0, pre1]
  dec:
    model: /models/qwen-iq4r.rad
    cards: [2, 3]
    tp: 2
    pin: true
    prefix-cache-mib: 8192
    prefill-model: pre-pool
    handoff-p2p-mib: 512
    handoff-mixed-quant: true
```

---

## 3. Mechanism

### 3.1 Parcels and Layout Compatibility

A parcel (`core/mem/parcel.h`) carries a prompt's computed prefix `[first_token, n_tokens)` in the idle tiers' native slot layout (`TierExec::SlotLayout`) plus one state snapshot at `n_tokens` (`KVManager::checkpoint_copy`) for recurrent (GDN/linear), depthwise-conv, or sliding-window state.

Compatibility is checked before any prefill work begins (`ParcelLayout::matches`):
- **Symmetric (`geom_matches`):** Identical architecture, dimensions, vocabulary, rotary scaling, TP width, cache dtypes, and per-rank KV/snapshot layout.
- **Heterogeneous `TP=M -> TP=N` (`can_slice_to`):** Arbitrary `M -> N` (e.g. `1->2`, `1->3`, `1->4`, `2->3`, `2->4`, `4->2`, uneven remainder placement, partial replication, multi-part stacked `[Q|K|V]` conv channels, and `conv_slots_pre <= conv_slots_dec` zero-padding when decode enables more speculative lookahead slots). Each overlapping `(pre_rank, dec_rank)` pair transfers only its disjoint head/channel intersection via 2D strided copies.
- **Mixed quantization (`--handoff-mixed-quant`):** By default both ends must serve the same container (`container_sig`); enabling `handoff-mixed-quant` on decode allows distinct weight quantizations of the same base model with matching KV/state layout.

### 3.2 Prefill End

A prefill-only request (`Request::parcel_out`) prefills up to the handoff point, drops its sampled token, issues no step ahead of itself (preserving exact recurrent state), and holds its blocks (`SchedReq::exporting` / `export_copy`) while an async export pump (`Engine::export_thread_`) copies KV out via `TierExec` and records per-rank completion events on `ctx.stream()`. On completion, the request finishes with reason `handoff` and publishes its prefix to the prefill end's own cache.

### 3.3 Decode End

For each plain-text prompt (requests with LoRAs, control vectors, or media run locally), `Engine::handoff_range` computes the handoff cut `floor((n - own) / quantum) * quantum` (leaving `own` tokens for the logit and any windowed drafter refill) and probes the decode prefix cache without mutating it (`PrefixCache::probe`). If the uncached span is at least `handoff-min-tokens`, the decode server dispatches `[held, h)` to the prefill end.

At admission (`Engine::handoff_import`), missing entries are reserved all-or-nothing (trimming/evicting idle conversations if needed, retrying up to 3 rounds per attempt and `KVParcel::kImportTries` attempts across steps), scattered in parallel across decode ranks, indexed into `PrefixCache`, and the snapshot is committed. Regular admission lookup then sees a standard prefix-cache hit.

### 3.4 Multi-Turn Caching

Both ends publish what they compute to their own prefix caches, and the prefill end keeps a checkpoint at `handoff_point`. On subsequent turns, the decode end requests only the newly added suffix beyond what it already holds.

---

## 4. Transport: Pinned Host vs Direct P2P VRAM Streaming

- **Pinned host memory (default):** `handoff-pool-mib` pins a host `ParcelPool` addressable by every card in the process. Prefill gathers into the pool and decode scatters from it through `TierExec`.
- **Direct GPU-to-GPU P2P VRAM (`handoff-p2p-mib`):** When peer access is available (`dev_peer_access`), decode allocates per-rank VRAM staging (`P2PParcelArena`) and a chunk receiver (`P2PStreamSink`). Prefill's async export thread streams completed chunks directly into decode VRAM via PCIe P2P posted writes (1D contiguous for same-TP, 2D strided for `M -> N` slicing) while subsequent chunks compute. Decode scatters arriving chunks locally at HBM bandwidth into its KV pool and immediately recycles staging slots, allowing small rings to stream arbitrarily long prompts. On the final chunk, GDN/recurrent/window snapshots cross directly into a decode P2P VRAM snapshot slot for zero-host-bounce step-0 restore, with async D2H persistence into `ck_store_` for future prefix-cache hits.

---

## 5. Server Routing and Metrics

When `prefill-model` names a virtual pool (`Front::partner_candidates`), `Server::handoff_prefill` routes each prompt to the healthy replica with the longest local prefix-cache hit (breaking ties by fewest active non-quiet leases, then round-robin), failing over across remaining replicas if a pool is full or a prefill fails. Client disconnects (`HttpRequest::closed`) cancel the in-flight prefill request and abort submission to decode.

Prometheus metrics (`/metrics`):
- `radiance:handoff_prefixes_total`, `radiance:handoff_entries_total`, `radiance:handoff_bytes_total`, `radiance:handoff_seconds_total`
- `radiance:handoff_failed_total{why="..."}` (export, import, refused, room, pool_full)
- `radiance:handoff_pool_bytes`, `radiance:handoff_pool_cap_bytes`, `radiance:handoff_pool_inflight`
- `radiance:handoff_p2p_stream_chunks_total`, `radiance:handoff_p2p_backpressure_seconds_total`, `radiance:handoff_p2p_ring_cap_slots`, `radiance:handoff_p2p_ring_free_slots`

---

## 6. Failure Modes and Invariants

Every failure falls back cleanly to computing the prompt on the decode end; a handoff never prevents a request from being served.

| Failure mode | Guarantee |
|---|---|
| Layout / model mismatch | `ParcelLayout::matches` verified on both ends before prefill; prefix cache hashes key every entry |
| Recurrent state drift | No decode row or step-ahead issued on `parcel_out` requests |
| Use-after-free during export | `SchedReq::export_copy` blocks preemption and defers block/state release until `finish_export`; failed fences keep parcel (`parcel_kept_`) and blocks held |
| Partial import on stateful model | All-or-nothing block reservation (`TierExec::reserve_restore` / `unreserve`); snapshot committed only when every entry lands |
| Failed scatter across ranks | Every rank's transfer stream is drained before `TierExec::release_jobs` |
| Scatter reading recycled parcel | `Engine::import_hold_` holds parcels until the consuming step syncs (or `drain_restore_events()` for streaming P2P) |
| Client disconnect mid-prefill | `Server::handoff_prefill` polls connection, cancels prefill-only request, and aborts decode submission (`RAD_E_CANCELLED`) |
| Graceful shutdown with `--prefix-cache-save` | `Engine::serve` calls `drain_p2p_snaps()` before `prefix_file_save()` so async D2H snapshot copies land before serialization |
