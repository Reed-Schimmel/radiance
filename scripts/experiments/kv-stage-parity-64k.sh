#!/bin/bash
# That the prefill stage is exact: with a ring smaller than the context, a long prompt prefilled
# above qsa_exact_to is byte-identical to streaming off, and every staged layer was copied in layer
# order (docs/KV-STREAMING.md §3.5.1).
#
# The ring is the floor, --kv-resident 32768 (8 192 blocks of 4), and the document ~64k tokens, so
# every chunk whose history passes 32 768 tokens must take the stage. A byte-identical result is
# evidence only if something staged, so do not shorten the document.
#
# Run inside the toolchain container (io_uring and the cards), with the model mounted:
#   docker run --rm --security-opt seccomp=unconfined --user 1000:1000 -e HOME=/tmp \
#     --device /dev/kfd --device /dev/dri --group-add 990 --group-add 44 \
#     -v "$PWD":/src -v /path/to/models:/models -w /src rad-toolchain:latest \
#     bash -lc 'bash scripts/kv-stage-parity-64k.sh'
#
# One fresh server per arm, temperature 0, --deterministic, one request a server. Exit 0 only if
# both arms served, the bytes match, the on arm staged in layer order and the pool report shows the
# streamed configuration; 1 on a byte difference or missing staging; 2 if an arm failed.
#
# A host token budget (--kv-host-tokens) that forces block-id reuse: ROUNDS=2 sends two different
# prompts one after the other to each server (each round's register opens with its own line, so the
# second shares no prefix with the first), ON_EXTRA adds flags to the on arm only, and every round's
# text is compared. With MAXLEN=65536 LINES=2000 ROUNDS=2 ON_EXTRA="--kv-host-tokens 67584" the
# budget is the least startup accepts (the context and one step of 2048) and two ~60K prompts do not
# fit it together, so the second is placed on ids the first held. KV_DTYPE picks the cache (i8; the
# rotated i4r and i6r stream the same way).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
BUILD="${BUILD:-$ROOT/build}"
MODEL="${MODEL:-/models/qwen3.8-next-flash-fp8-iq4r-moe.rad}"
PORT="${PORT:-8124}"
OUT="${OUT:-/tmp/radiance-kv-stage-parity-64k}"
LINES="${LINES:-2120}"                 # ~64k prompt tokens: well past the 32 768-token ring
MAXTOK="${MAXTOK:-64}"
SEED="${SEED:-12345}"
MAXLEN="${MAXLEN:-81920}"              # the prompt, the generated tokens and the template
# 8 192 blocks of 4 tokens: the floor. Above decode's one-step union and below the document, so the
# second half of the prefill must stage instead of resolving. Speculation stays 0 here: this script
# measures the stage path, and a spec arm would only change the ring's raise arithmetic.
RESIDENT="${RESIDENT:-32768}"
ROUNDS="${ROUNDS:-1}"                  # prompts a server, one after another, each its own register
ON_EXTRA="${ON_EXTRA:-}"               # flags for the on arm only, e.g. --kv-host-tokens 67584
KV_DTYPE="${KV_DTYPE:-i8}"

# shellcheck source=scripts/experiments/kv-common.sh
source "$ROOT/scripts/experiments/kv-common.sh"

gen_prompt "$LINES" > "$OUT/prompt.txt"
for ((r = 2; r <= ROUNDS; r++)); do gen_prompt "$LINES" "$r" > "$OUT/prompt.r$r.txt"; done

# $1 arm name, $2 the streaming flags, $3.. extra environment VAR=value.
run_arm() {
  local arm="$1" flags="${2:-}"
  shift; [ "$#" -gt 0 ] && shift
  local -a KV_ENVS=("$@")
  # shellcheck disable=SC2086
  KV_CTX="$MAXLEN" KV_MAXTOK="$MAXTOK" KV_DTYPE="$KV_DTYPE" KV_POLLS=240 KV_TIMEOUT=1800 \
    KV_ROUNDS="$ROUNDS" KV_ALLOW_FAIL=0 kv_run_arm "$arm" "$OUT/prompt.txt" $flags
}

# The layer sequence the prefill stages. Each staged pass visits the group's layers in order, so
# the trace is runs of one strictly-increasing sequence; every run after the first must equal the
# first (a skipped or repeated stage breaks both properties).
check_stage_order() {
  local log="$OUT/on.log"
  grep 'kv streaming: stage layer ' "$log" |
    sed -E 's/.*stage layer ([0-9]+).*/\1/' > "$OUT/stages.txt" || true
  local n
  n=$(wc -l < "$OUT/stages.txt")
  echo "   stage layers traced: $n"
  if [ "$n" -lt 2 ]; then
    echo "FAIL: no staged layers were traced; the prefill did not take the stage view" >&2
    return 1
  fi
  awk '
    { l[NR] = $1 + 0 }
    END {
      # The first run ends at the first non-increase.
      end = 1
      while (end < NR && l[end + 1] > l[end]) end++
      if (end < 2) { print "FAIL: the first staged run is not increasing"; exit 1 }
      for (i = 2; i <= end; ++i)
        if (l[i] <= l[i-1]) { print "FAIL: layers out of order at line " i; exit 1 }
      # Every later run must repeat the first exactly.
      i = end + 1
      while (i <= NR) {
        for (j = 1; j <= end; ++j) {
          if (i > NR) break
          if (l[i] != l[j]) { print "FAIL: stage run at line " i " differs from the first"; exit 1 }
          ++i
        }
      }
      printf("   one staged run of %d layers, repeated %d time(s), in order\n", end, (NR / end) - 1)
    }' "$OUT/stages.txt" || return 1
  if grep -q "refused op 'kv_resolve'" "$log"; then
    echo "FAIL: kv_resolve was refused at issue on the staged arm" >&2; return 1
  fi
  if grep -q "GPU memory fault" "$log"; then
    echo "FAIL: a GPU memory fault was reported" >&2; return 1
  fi
  return 0
}

FAILED=0
run_arm off || FAILED=1
run_arm on "--kv-resident $RESIDENT $ON_EXTRA" RADIANCE_KV_STAGE_TRACE=1 || FAILED=1

if [ "$FAILED" -eq 0 ]; then
  if ! grep -q "kv streaming: prefill staging" "$OUT/on.log"; then
    echo "FAIL: the streaming configuration is not in the on arm's log" >&2
    FAILED=1
  fi
  read -r ptok _ _ < "$OUT/on.counts"
  if [ "${ptok:-0}" -le 2051 ]; then
    echo "FAIL: the prompt is $ptok tokens, at or below qsa_exact_to 2051; prefill was dense," >&2
    echo "      so raise LINES and rerun: this run would not prove the sparse staged path" >&2
    FAILED=1
  elif [ "${ptok:-0}" -le "$RESIDENT" ]; then
    echo "FAIL: the prompt is $ptok tokens, at or under the $RESIDENT-token ring: it fits, so" >&2
    echo "      nothing streamed and the stage was not taken. Raise LINES, never lower RESIDENT" >&2
    FAILED=1
  fi
  check_stage_order || FAILED=1
fi

echo "== KV pool before and after (from each arm's vram split and kv report) =="
grep -E "vram split|^I kv:|^I kv .*streaming" "$OUT/off.log" | sed 's/^/  off: /' || true
grep -E "vram split|^I kv:|^I kv .*streaming|prefill staging" "$OUT/on.log" | sed 's/^/  on:  /' || true

if [ "$FAILED" -ne 0 ]; then
  echo "FAIL: an arm did not serve, the bytes were not compared, or staging was not proven" >&2
  exit 2
fi

echo "== compare =="
cmp "$OUT/off.txt" "$OUT/on.txt" || { echo "FAIL: the two arms differ" >&2; exit 1; }
for ((r = 2; r <= ROUNDS; r++)); do
  cmp "$OUT/off.r$r.txt" "$OUT/on.r$r.txt" || { echo "FAIL: the two arms differ in round $r" >&2; exit 1; }
done
echo "PASS: byte-identical with a $RESIDENT-token ring ${ON_EXTRA:+($ON_EXTRA) }over $ROUNDS round(s), prefill staged in layer order"
