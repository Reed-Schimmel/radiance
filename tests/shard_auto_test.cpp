/* shard_auto_test.cpp -- load-time --shard-trunk / --shard-attn auto trade tests. */
#include "rad_test.h"
#include "engine_priv.h"

using rad::ShardDecision;
using rad::eval_shard_decision;

TEST(shard_auto_allows_p2p_with_speculation_when_weight_reads_win) {
    /* ERNIE-5.5 TP2-scale trunk weights (~1.42 GB saved across 2 ranks -> ~710 MB per rank,
     * 42 collectives * 8192 B = 344064 B). Over P2P (40 GB/s, 4 us/hop) with n_spec=7 (8 rows),
     * saved (~1.68 ms) easily beats P2P verify cost (~0.24 ms). */
    const int64_t bytes = 1420000000LL;
    const int64_t ar_bytes = 42LL * 4096LL * 2LL;
    const int32_t ar_hops = 42;
    const int64_t mem_bw = 423LL * 1000000000LL;

    const ShardDecision p2p_spec = eval_shard_decision(
        "--shard-trunk", 1, 2, 0, bytes, ar_bytes, ar_hops, mem_bw, "measured by a copy", true, 7);
    CHECK_EQ(p2p_spec.on, 1);

    /* Without P2P (pinned host memory), a drafter still keeps auto off. */
    const ShardDecision host_spec = eval_shard_decision(
        "--shard-trunk", 1, 2, 0, bytes, ar_bytes, ar_hops, mem_bw, "measured by a copy", false, 7);
    CHECK_EQ(host_spec.on, 0);

    /* Without a drafter, pinned host memory still trades saved vs cost normally. */
    const ShardDecision host_nospec = eval_shard_decision(
        "--shard-trunk", 1, 2, 0, bytes, ar_bytes, ar_hops, mem_bw, "measured by a copy", false, 0);
    CHECK_EQ(host_nospec.on, 1);
}

TEST(shard_auto_p2p_scales_verify_cost_by_speculative_rows_and_honors_overrides) {
    /* Weight saving (200 us) beats P2P single-row cost (~176.6 us) at n_spec=0, but loses at
     * n_spec=7 (8 verify rows push P2P cost to ~236.8 us). */
    const int64_t bytes = 169200000LL; /* /2 / 423 GB/s = 200 us */
    const int64_t ar_bytes = 42LL * 8192LL;
    const int32_t ar_hops = 42;
    const int64_t mem_bw = 423LL * 1000000000LL;

    const ShardDecision p2p_0 = eval_shard_decision(
        "--shard-attn", 1, 2, 0, bytes, ar_bytes, ar_hops, mem_bw, "measured by a copy", true, 0);
    CHECK_EQ(p2p_0.on, 1);

    const ShardDecision p2p_7 = eval_shard_decision(
        "--shard-attn", 1, 2, 0, bytes, ar_bytes, ar_hops, mem_bw, "measured by a copy", true, 7);
    CHECK_EQ(p2p_7.on, 0);

    /* Explicit overrides and capability guards. */
    CHECK_EQ(eval_shard_decision("--shard-attn", 1, 2, 1, bytes, ar_bytes, ar_hops, mem_bw, "m", false, 7).on, 1);
    CHECK_EQ(eval_shard_decision("--shard-attn", 1, 2, -1, bytes, ar_bytes, ar_hops, mem_bw, "m", true, 0).on, 0);
    CHECK_EQ(eval_shard_decision("--shard-attn", 0, 2, 1, bytes, ar_bytes, ar_hops, mem_bw, "m", true, 0).on, 0);
    CHECK_EQ(eval_shard_decision("--shard-attn", 1, 1, 1, bytes, ar_bytes, ar_hops, mem_bw, "m", true, 0).on, 0);
}

RAD_TEST_MAIN()
