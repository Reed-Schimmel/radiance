# kv-common.sh -- shared server lifecycle, health-wait, prompt and JSON helpers for scripts/kv-*.sh.
# Sourced after ROOT, BUILD, MODEL, PORT, OUT are set.

BIN="$BUILD/bin/radiance"
export RADIANCE_HOME="$BUILD/radiance_home"
[ -x "$BIN" ] || { echo "no engine at $BIN (build it first; this script builds nothing)" >&2; exit 2; }
[ -f "$MODEL" ] || { echo "no model at $MODEL" >&2; exit 2; }
command -v curl >/dev/null || { echo "curl is needed" >&2; exit 2; }

mkdir -p "$OUT"
SERVER_PID=""
cleanup() {
  if [ -n "$SERVER_PID" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill -TERM "$SERVER_PID" 2>/dev/null || true
    for _ in $(seq 1 240); do kill -0 "$SERVER_PID" 2>/dev/null || break; sleep 0.25; done
    kill -KILL "$SERVER_PID" 2>/dev/null || true
  fi
  SERVER_PID=""
}
trap cleanup EXIT INT TERM

gen_prompt() {
  local n="$1" r="${2:-1}" i first=$(( $1 + 1 )) last=$(( $1 + 10 ))
  [ "$r" -gt 1 ] && printf 'Register %d of the east wing, a separate volume. ' "$r"
  for ((i = 1; i <= n; i++)); do
    printf 'Record %d: the archivist checked the shelf, noted the catalogue number, and returned the volume to the east wing of the reading room. ' "$i"
  done
  printf 'Continue the register: write records %d through %d in the same form, one per line.' "$first" "$last"
}

content_of() {
  awk '
    { s = $0
      i = index(s, "\"message\":"); if (i == 0) exit 1
      s = substr(s, i)
      i = index(s, "\"content\":\""); if (i == 0) exit 1
      s = substr(s, i + 11)
      out = ""
      for (j = 1; j <= length(s); j++) {
        c = substr(s, j, 1)
        if (c == "\\") { out = out substr(s, j, 2); j++; continue }
        if (c == "\"") break
        out = out c
      }
      printf "%s", out
    }' "$1"
}

wait_health() {
  local arm="$1" log="$2" polls="${3:-240}" i code=""
  for i in $(seq 1 "$polls"); do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      echo "FAIL $arm: the engine exited before serving; last errors:" >&2
      grep -E "^(E |radiance: fatal)" "$log" | tail -12 >&2 || tail -12 "$log" >&2
      cleanup
      return 1
    fi
    code=$(curl -s -m 3 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PORT/health" 2>/dev/null || true)
    [ "$code" = 200 ] && return 0
    sleep 5
  done
  echo "FAIL $arm: /health did not answer" >&2
  cleanup
  return 1
}

# Start a KV parity/streaming test server, wait for /health, run 1+ greedy chat requests, and stop.
# Callers configure via KV_CTX, KV_MAXTOK, KV_DTYPE, KV_POLLS, KV_TIMEOUT, KV_ROUNDS, KV_ALLOW_FAIL,
# and optional KV_ENVS=(VAR=val ...). Usage: kv_run_arm <arm> <prompt_file> [extra_flags...]
kv_run_arm() {
  local arm="$1" prompt="$2"; shift 2
  local ctx="${KV_CTX:-4096}" maxtok="${KV_MAXTOK:-${MAXTOK:-64}}" dtype="${KV_DTYPE:-i8}"
  local polls="${KV_POLLS:-240}" timeout="${KV_TIMEOUT:-900}" rounds="${KV_ROUNDS:-1}"
  local allow_fail="${KV_ALLOW_FAIL:-0}"
  local log="$OUT/$arm.log"
  local envs=()
  if declare -p KV_ENVS >/dev/null 2>&1; then envs=("${KV_ENVS[@]}"); fi
  echo "== $arm: $* ${envs[*]:-} =="
  ( exec env "${envs[@]}" "$ROOT/scripts/radiance-flags" "$BIN" --model "$MODEL" \
      --tp 2 --tp-wire exact \
      --max-num-seqs 1 --max-model-len "$ctx" --placement expert_tiered --host-pool-mib 47304 \
      --kv-cache-dtype "$dtype" --prefix-cache-mib 4096 --vision-tower-placement ram \
      --num-speculative-tokens 0 --deterministic \
      "$@" --host 127.0.0.1 --port "$PORT" --api-key test ) > "$log" 2>&1 &
  SERVER_PID=$!

  wait_health "$arm" "$log" "$polls" || return 1

  local r pfx pfile req resp prompt_text t code ptok ctok cache
  for ((r = 1; r <= rounds; r++)); do
    pfx=""; [ "$r" -gt 1 ] && pfx=".r$r"
    pfile="$prompt"
    [ "$r" -gt 1 ] && pfile="${prompt%.txt}$pfx.txt"
    req="$OUT/$arm$pfx.req.json"; resp="$OUT/$arm$pfx.json"
    prompt_text=$(cat "$pfile")
    printf '{"model":"%s","temperature":0,"seed":%s,"max_tokens":%s,"chat_template_kwargs":{"enable_thinking":false},"messages":[{"role":"user","content":"%s"}]}' \
      "qwen4exp" "$SEED" "$maxtok" "$prompt_text" > "$req"
    if [ "$allow_fail" = 1 ]; then
      t=$(curl -s -m "$timeout" -o "$resp" -w '%{http_code} %{time_starttransfer} %{time_total}' \
        -H "Authorization: Bearer test" -H "Content-Type: application/json" \
        --data-binary "@$req" "http://127.0.0.1:$PORT/v1/chat/completions" 2>/dev/null || echo "000 0 0")
      code=${t%% *}
      echo "$t" > "$OUT/$arm$pfx.wall"
      ptok=$(grep -o '"prompt_tokens":[0-9]*' "$resp" | head -1 | cut -d: -f2 || true)
      [ -n "$ptok" ] && echo "$ptok" > "$OUT/$arm$pfx.ptok"
      content_of "$resp" > "$OUT/$arm$pfx.txt" 2>/dev/null || true
    else
      code=$(curl -s -m "$timeout" -o "$resp" -w '%{http_code}' \
        -H "Authorization: Bearer test" -H "Content-Type: application/json" \
        --data-binary "@$req" "http://127.0.0.1:$PORT/v1/chat/completions" 2>/dev/null || true)
      if [ "${code:-}" != 200 ]; then
        echo "FAIL $arm: /v1/chat/completions answered $code; last errors:" >&2
        grep -E "^(E |radiance: fatal)" "$log" | tail -12 >&2 || tail -12 "$log" >&2
        cleanup; return 1
      fi
      content_of "$resp" > "$OUT/$arm$pfx.txt"
      if [ ! -s "$OUT/$arm$pfx.txt" ]; then
        echo "FAIL $arm: empty completion text" >&2
        cleanup; return 1
      fi
      ptok=$(grep -o '"prompt_tokens":[0-9]*' "$resp" | head -1 | cut -d: -f2)
      ctok=$(grep -o '"completion_tokens":[0-9]*' "$resp" | head -1 | cut -d: -f2)
      cache=$(grep -o '"cached_tokens":[0-9]*' "$resp" | head -1 | cut -d: -f2)
      if [ "$rounds" -gt 1 ]; then
        echo "   round $r: prompt_tokens=$ptok completion_tokens=$ctok cached_tokens=$cache"
      else
        echo "   prompt_tokens=$ptok completion_tokens=$ctok cached_tokens=$cache"
      fi
      echo "   sha256 $(sha256sum "$OUT/$arm$pfx.txt" | cut -d' ' -f1)  ($(wc -c < "$OUT/$arm$pfx.txt") bytes)"
      echo "$ptok $ctok $cache" > "$OUT/$arm$pfx.counts"
    fi
  done
  cleanup
  return 0
}
