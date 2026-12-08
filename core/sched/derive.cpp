/* derive.cpp -- the derivation table, one row per name.
 */
#include "derive.h"

#include "rad_core.h"

#include <algorithm>
#include <cstring>

namespace rad {

/* ------------------------------------------------------------------ seq_start_index */
/* [n_seq+1] -- where each sequence's tokens begin in this step's flat token array, and the total.
 * A copy of cu_seqlens, so a plugin can name it as an operand instead of reaching into RadBatch. */
static int d_seq_start_index(const DeriveInput& in, int32_t* out, int64_t cap, int64_t* n_out) {
    int64_t n = in.n_seq + 1;
    if (n > cap) return RAD_E_FULL;
    std::memcpy(out, in.cu_seqlens, (size_t)n * sizeof(int32_t));
    *n_out = n;
    return RAD_OK;
}

/* ------------------------------------------------------------------ conv_state_index */
/* [n_seq] -- the conv state cache entry this sequence's update reads from.
 *
 * The conv state is a rolling window of `width-1 + num_spec` entries read at the slot the last
 * accepted token left, so a speculative rejection moves the read offset instead of recomputing
 * (spec §10). Base is the sequence's state slot; offset is the cursor the scheduler advances by
 * 1 + num_accepted per verify. Both live in request bookkeeping, hence a scheduler derivation. */
static int d_conv_state_index(const DeriveInput& in, int32_t* out, int64_t cap, int64_t* n_out) {
    if (in.n_seq > cap) return RAD_E_FULL;
    if (!in.conv_slot) return RAD_E_STATE;
    const int32_t W = in.conv_window > 0 ? in.conv_window : 1;
    for (int64_t i = 0; i < in.n_seq; ++i) {
        const StepEntry& e = in.plan->e[(size_t)i];
        int32_t slot = in.conv_slot[i];
        out[i] = slot < 0 ? -1 : (int32_t)(slot * W + (e.conv_cursor % W));
    }
    *n_out = in.n_seq;
    return RAD_OK;
}

/* ------------------------------------------------------- the linear-state chunk walk */
/* Chunked linear-attention kernels tile each sequence in fixed chunks from the sequence's own
 * origin, not the step's token array. A chunk never crosses a sequence boundary, and interior
 * boundaries land on absolute multiples of the chunk length, or the carried recurrent state would
 * be that of a partial tile. Prefill chunks already end on the quantum (geometry.h); the walk is
 * still needed because a mixed step's decode rows start at arbitrary positions. */
template <bool WantSeq>
static int chunk_walk(const DeriveInput& in, int32_t* out, int64_t cap, int64_t* n_out) {
    const int64_t C = in.state_chunk > 0 ? in.state_chunk : 1;
    int64_t k = 0;

    if (!WantSeq) {
        if (cap < 1) return RAD_E_FULL;
        out[k++] = 0;
    }
    for (int64_t i = 0; i < in.n_seq; ++i) {
        int64_t b = in.cu_seqlens[i], e = in.cu_seqlens[i + 1];
        if (e <= b) continue;
        int64_t p0 = in.positions[b];
        /* First interior boundary: the next absolute multiple of C strictly after p0. */
        int64_t next = ((p0 / C) + 1) * C;
        for (int64_t abs = next; abs < p0 + (e - b); abs += C) {
            if (k >= cap) return RAD_E_FULL;
            out[k++] = WantSeq ? (int32_t)i : (int32_t)(b + (abs - p0));
        }
        if (k >= cap) return RAD_E_FULL;
        out[k++] = WantSeq ? (int32_t)i : (int32_t)e;
    }
    *n_out = k;
    return RAD_OK;
}

/* [n_chunks+1] token indices: chunk c covers [out[c], out[c+1]). out[0] is 0 and the last entry is
 * n_tok, like cu_seqlens. */
static int d_state_chunk_bounds(const DeriveInput& in, int32_t* out, int64_t cap, int64_t* n_out) {
    return chunk_walk<false>(in, out, cap, n_out);
}

/* [n_chunks] -- which sequence each chunk belongs to. Derivable from the bounds, but one shared
 * pass here saves a per-chunk search in every layer. */
static int d_state_chunk_seq(const DeriveInput& in, int32_t* out, int64_t cap, int64_t* n_out) {
    return chunk_walk<true>(in, out, cap, n_out);
}

/* ------------------------------------------------------- projection_on_rows */
/* [n_tok] -- whether each token's residual stream takes the control vector this step.
 *
 * The switch itself is a per-request choice (SamplingParams::use_control_vector) and the step
 * kernel reads one row's flag, so the mask is expanded here once per step from the plan rather
 * than searched per layer: an architecture issues one projection op after every block's write, and
 * a per-layer search over the sequence bounds would repeat on every one of them.
 *
 * All zeros is the ordinary model, byte for byte: the op skips a zero row without writing, so a
 * request that did not ask for the vector computes what it computes with no vector loaded. */
void cvec_set_cast_mode(CvecCastState* st, bool enabled, int64_t think_after, bool has_router,
                        bool trace) {
    if (!st) return;
    st->enabled     = enabled;
    st->think_after = std::max<int64_t>(0, think_after);
    st->has_router  = has_router;
    st->trace       = trace;
    st->route_slots.clear();
}

std::vector<int32_t> cvec_take_cast_route_slots(CvecCastState* st, int32_t step) {
    std::vector<int32_t> out;
    if (!st) return out;
    auto push_unique = [&](int32_t slot) {
        if (std::find(out.begin(), out.end(), slot) == out.end()) out.push_back(slot);
    };
    if (step < 0) {
        for (const auto& e : st->route_slots) push_unique(e.slot);
        st->route_slots.clear();
        return out;
    }
    std::vector<CvecCastState::RouteSlotEntry> kept;
    for (const auto& e : st->route_slots) {
        if (e.step == step) push_unique(e.slot);
        else kept.push_back(e);
    }
    st->route_slots.swap(kept);
    return out;
}

static ReasoningCount::State cvec_think_state(const Request* r, int64_t* body_out,
                                              int64_t max_output_tokens = INT64_MAX) {
    ReasoningCount rc;
    rc.start(r->sp.reasoning);
    const int64_t n = std::min<int64_t>((int64_t) r->output.size(),
                                        std::max<int64_t>(0, max_output_tokens));
    for (int64_t i = 0; i < n; ++i) {
        rc.push(r->sp.reasoning, r->output[(size_t) i]);
        if (rc.st == ReasoningCount::Done) break;
    }
    if (body_out) *body_out = rc.body;
    return rc.st;
}

static bool cvec_cast_token_active(const Request* r, int64_t pos, const CvecCastState& st) {
    if (!r) return false;
    const int64_t prompt_len = (int64_t) r->prompt.size();
    return st.has_router ? (pos >= prompt_len - 1) : (pos >= prompt_len);
}

static int32_t cvec_cast_phase(const Request* r, int64_t pos, const CvecCastState& st) {
    if (!cvec_cast_token_active(r, pos, st)) return 0;
    const int64_t prompt_len = (int64_t) r->prompt.size();
    if (pos == prompt_len - 1) return st.has_router ? 1 : 0;
    if (!r->sp.reasoning.known()) return 4;
    int64_t body = 0;
    const int64_t max_out = std::max<int64_t>(0, pos - prompt_len + 1);
    if (cvec_think_state(r, &body, max_out) == ReasoningCount::Done) return 4;
    const int64_t committed_last = prompt_len + (int64_t) r->output.size() - 1;
    const int64_t extra = std::max<int64_t>(0, pos - committed_last);
    return ((body + extra) < st.think_after) ? 2 : 3;
}

bool cvec_cast_entry_active(const StepEntry& e, const CvecCastState& st) {
    if (!st.enabled || !e.req || !e.req->sp.use_control_vector || e.n_tokens <= 0) return false;
    const int64_t end_pos = (int64_t) e.ctx_len + (int64_t) e.n_tokens - 1;
    return cvec_cast_token_active(e.req, end_pos, st);
}

void cvec_fill_init(const StepEntry& e, const CvecCastState& st, AdvCvecInit* out) {
    static_assert((int)ReasoningCount::Lead == 0 && (int)ReasoningCount::Think == 1 &&
                  (int)ReasoningCount::Done == 2, "ReasoningCount::State values must match adv_rc_push");
    *out = AdvCvecInit{};
    if (!st.enabled || !e.req || !e.req->sp.use_control_vector) return;
    const Request* r = e.req;
    out->active      = 1;
    out->is_prefill  = e.is_prefill ? 1 : 0;
    out->slot        = e.card >= 0 ? e.card : (e.slot >= 0 ? e.slot : 0);
    out->prompt_len  = (int32_t)r->prompt.size();
    out->think_after = (int32_t)st.think_after;
    out->open        = r->sp.reasoning.open;
    out->close       = r->sp.reasoning.close;
    out->known       = r->sp.reasoning.known() ? 1 : 0;
    ReasoningCount rc;
    rc.start(r->sp.reasoning);
    const int64_t end_pos = e.is_prefill ? ((int64_t)e.ctx_len + (int64_t)e.n_tokens)
                                         : (int64_t)e.ctx_len;
    int64_t upto = std::max<int64_t>(0, end_pos - (int64_t)r->prompt.size());
    upto = std::min<int64_t>(upto, (int64_t)r->output.size());
    for (int64_t j = 0; j < upto; ++j) {
        rc.push(r->sp.reasoning, r->output[(size_t)j]);
        if (rc.st == ReasoningCount::Done) break;
    }
    out->rc_st   = (int32_t)rc.st;
    out->rc_body = (int32_t)rc.body;
}

static int d_projection_on_rows(const DeriveInput& in, int32_t* out, int64_t cap, int64_t* n_out) {
    if (in.cvec_cast && in.cvec_cast->enabled) {
        const CvecCastState& st = *in.cvec_cast;
        if (in.n_tok > cap) return RAD_E_FULL;
        std::memset(out, 0, (size_t) in.n_tok * sizeof(int32_t));
        for (int64_t i = 0; i < in.n_seq; ++i) {
            const StepEntry& e = in.plan->e[(size_t) i];
            if (!e.req || !e.req->sp.use_control_vector) continue;
            const int64_t b = in.cu_seqlens[i], end = in.cu_seqlens[i + 1];
            const int32_t slot = e.card >= 0 ? e.card : (e.slot >= 0 ? e.slot : 0);
            const bool host_cast_decode = !e.is_prefill && !e.dev && e.req->sp.reasoning.known();
            ReasoningCount rc;
            int64_t prompt_len = 0;
            if (host_cast_decode) {
                prompt_len = (int64_t) e.req->prompt.size();
                rc.start(e.req->sp.reasoning);
                const int64_t pre_out = std::min<int64_t>(
                    (int64_t) e.req->output.size(),
                    std::max<int64_t>(0, (int64_t) e.ctx_len - prompt_len));
                for (int64_t j = 0; j < pre_out; ++j) {
                    rc.push(e.req->sp.reasoning, e.req->output[(size_t) j]);
                    if (rc.st == ReasoningCount::Done) break;
                }
            }
            for (int64_t k = b; k < end && k < in.n_tok; ++k) {
                const int64_t pos = (int64_t) e.ctx_len + (k - b);
                int32_t f = 0;
                if (host_cast_decode) {
                    if (!cvec_cast_token_active(e.req, pos, st)) {
                        f = 0;
                    } else if (pos == prompt_len - 1) {
                        f = st.has_router ? 1 : 0;
                    } else {
                        const int64_t out_idx = pos - prompt_len;
                        if (out_idx >= 0 && out_idx < (int64_t) e.req->output.size()) {
                            rc.push(e.req->sp.reasoning, e.req->output[(size_t) out_idx]);
                        } else if (out_idx >= (int64_t) e.req->output.size()) {
                            const int64_t draft_idx = out_idx - (int64_t) e.req->output.size();
                            if (e.draft && draft_idx >= 0 && draft_idx < e.n_draft) {
                                rc.push(e.req->sp.reasoning, e.draft[(size_t) draft_idx]);
                            } else if (rc.st == ReasoningCount::Think) {
                                ++rc.tokens;
                                ++rc.body;
                            }
                        }
                        f = (rc.st == ReasoningCount::Done) ? 4
                          : (rc.body < st.think_after ? 2 : 3);
                    }
                } else {
                    f = cvec_cast_phase(e.req, pos, st);
                }
                if (f > 0) {
                    const int32_t reset   = (pos == (int64_t) e.req->prompt.size()) ? 0x10 : 0;
                    const int32_t prefill = e.is_prefill ? 0x20 : 0;
                    out[k] = (1 << 20) | ((slot & 0xFFF) << 8) | prefill | reset | (f & 0xF);
                    if (st.trace && st.has_router && f == 1 && in.plan && in.plan->draft_pass == 0)
                        in.cvec_cast->route_slots.push_back({ in.step, slot });
                } else {
                    out[k] = 0;
                }
            }
        }
        *n_out = in.n_tok;
        return RAD_OK;
    }

    bool has_second = false;
    for (int64_t i = 0; i < in.n_seq; ++i) {
        const StepEntry& e = in.plan->e[(size_t) i];
        if (e.req && e.req->sp.use_control_vector && e.req->cvec_on2) {
            has_second = true;
            break;
        }
    }
    if (!has_second) {
        if (in.n_tok > cap) return RAD_E_FULL;
        /* Zero first. The ranges below cover every row a step carries today, but the region is
         * reused across steps and a row outside them would otherwise keep the previous step's flag
         * -- which would project a request that did not ask for it. The fill is a memset of a few
         * KiB. */
        std::memset(out, 0, (size_t) in.n_tok * sizeof(int32_t));
        for (int64_t i = 0; i < in.n_seq; ++i) {
            const StepEntry& e = in.plan->e[(size_t) i];
            /* +(1 + offset) for project, -(1 + offset) for add, 0 for stock. */
            int32_t on = 0;
            if (e.req && e.req->sp.use_control_vector) {
                const int32_t mag = 1 + e.req->cvec_offset;
                on = e.req->cvec_add ? -mag : mag;
            }
            const int64_t b = in.cu_seqlens[i], end = in.cu_seqlens[i + 1];
            for (int64_t k = b; k < end && k < in.n_tok; ++k) out[k] = on;
        }
        *n_out = in.n_tok;
        return RAD_OK;
    }

    /* Two-pass layout [2, max_tok]: row 0 is pass 1, row 1 (at `stride = cap / 2`) is pass 2. */
    const int64_t stride = cap / 2;
    if (stride < in.n_tok || (cap & 1) != 0) return RAD_E_FULL;
    std::memset(out, 0, (size_t) (stride + in.n_tok) * sizeof(int32_t));
    for (int64_t i = 0; i < in.n_seq; ++i) {
        const StepEntry& e = in.plan->e[(size_t) i];
        int32_t on1 = 0, on2 = 0;
        if (e.req && e.req->sp.use_control_vector) {
            const int32_t mag1 = 1 + e.req->cvec_offset;
            on1 = e.req->cvec_add ? -mag1 : mag1;
            if (e.req->cvec_on2) {
                const int32_t mag2 = 1 + e.req->cvec_offset2;
                on2 = e.req->cvec_add2 ? -mag2 : mag2;
            }
        }
        const int64_t b = in.cu_seqlens[i], end = in.cu_seqlens[i + 1];
        for (int64_t k = b; k < end && k < in.n_tok; ++k) {
            out[k] = on1;
            out[stride + k] = on2;
        }
    }
    *n_out = stride + in.n_tok;
    return RAD_OK;
}

/* ------------------------------------------------------------------ the table */
static const DeriveRow g_rows[] = {
    { "seq_start_index",  d_seq_start_index,
      "[n_seq+1] first token index of each sequence in this step, and the total" },
    { "conv_state_index", d_conv_state_index,
      "[n_seq] conv rolling-window entry to read, base slot * window + accepted cursor" },
    { "state_chunk_bounds", d_state_chunk_bounds,
      "[n_chunks+1] token indices bounding each linear-state chunk; never crosses a sequence" },
    { "state_chunk_seq",    d_state_chunk_seq,
      "[n_chunks] the sequence each chunk belongs to" },
    { "projection_on_rows", d_projection_on_rows,
      "[n_tok] or [2, max_tok] 0 for stock; +(1 + offset) for project, -(1 + offset) for add "
      "(row 1 is optional stacked second slot)" },
};

int derive_index(const char* name) {
    if (!name) return -1;
    for (int i = 0; i < (int)(sizeof g_rows / sizeof g_rows[0]); ++i)
        if (std::strcmp(g_rows[i].name, name) == 0) return i;
    return -1;
}

const DeriveRow* derive_row(int i) {
    return (i >= 0 && i < (int)(sizeof g_rows / sizeof g_rows[0])) ? &g_rows[i] : nullptr;
}

int derive_count() { return (int)(sizeof g_rows / sizeof g_rows[0]); }

}  /* namespace rad */
