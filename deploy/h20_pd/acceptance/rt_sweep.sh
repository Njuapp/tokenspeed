#!/usr/bin/env bash
# Real-text closed-wave sweep against a running aggregated engine; run it on the engine's node 0.
# usage: rt_sweep.sh OUT DP "PER_GPU levels" WAVES ENGINE_LOG [ENGINE_LOG ...]
# Environment: URL (http://127.0.0.1:30000), BANK (prompts_8k.json), PYTHON (python3),
#   STAGGER_MS (2): request i is submitted i * STAGGER_MS after the release,
#   SECOND_HALF=1: request i takes prompt CC + i, so that an 8-GPU engine serves the other half of the
#   prompts a 16-GPU engine serves at the same per-GPU level.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT=$1; DP=$2; LEVELS=$3; WAVES=$4; shift 4
URL="${URL:-http://127.0.0.1:30000}"
BANK="${BANK:-prompts_8k.json}"
PY="${PYTHON:-python3}"
export no_proxy='*' NO_PROXY='*'
for PER in $LEVELS; do
    CC=$((PER * DP)); O="$OUT/cc$CC"; mkdir -p "$O"
    "$PY" "$HERE/realtext/bench_closed_wave.py" --url "$URL" --model deepseek-v4.1-flash --bank "$BANK" \
        --cc "$CC" --dp "$DP" --waves "$WAVES" --offset $(( ${SECOND_HALF:-0} * CC )) \
        --stagger-ms "${STAGGER_MS:-2}" --out "$O/bench" > "$O/bench_summary.txt" 2>&1 \
        || echo "bench rc=$?" >> "$O/bench_summary.txt"
    "$PY" "$HERE/realtext/check_spread_log.py" "$O/bench" "$CC" "$DP" "$@" >> "$O/bench_summary.txt" 2>&1
    grep -E "^EVEN_RESULT|rc=" "$O/bench_summary.txt"
done
"$PY" "$HERE/realtext/rt_table.py" "$OUT"
