#!/usr/bin/env bash
# One aggregated engine for the real-text acceptance: prefill and decode in the same
# `ts serve`, HTTP on node 0, no P node and no KV transfer.
#   EP=8  : one node, attention DP8 + MoE EP8
#   EP=16 : two nodes, DP16 + EP16 (run it on both, NODE_RANK=0 on the node at MASTER_IP)
# Environment: MODEL, EP, NODE_RANK (0), SELF_IP, MASTER_IP (EP=16), NET_IF (eth0), PORT (30000),
#   DIST_PORT (31000), MEGA_MOE_MAX_ROWS (2048), CHUNK (2048), GRAPH_CAPTURE_SIZES ("1 2 4 8 16 32"),
#   MEM_FRACTION (0.90), and for two nodes NCCL_HOME (NCCL 2.32.3, see DEPLOYMENT.md).
# Optional: TOKENSPEED_MOE_EXPERT_PLACEMENT, TOKENSPEED_MOE_LOAD_PROFILE (README.md),
#   TOKENSPEED_HOPPER_MEGA_MOE_CAPACITIES (default below: the six decode capacities).
set -euo pipefail
EP="${EP:?EP=8 or 16}"
NODE_RANK="${NODE_RANK:-0}"
SELF_IP="${SELF_IP:?address of this node}"
case "$EP" in
    8) NNODES=1; MASTER_IP="$SELF_IP" ;;
    16) NNODES=2; : "${MASTER_IP:?address of node 0}" ;;
    *) echo "EP must be 8 or 16" >&2; exit 2 ;;
esac
export D_HOST="$MASTER_IP"
export NCCL_SOCKET_IFNAME="${NET_IF:-eth0}" GLOO_SOCKET_IFNAME="${NET_IF:-eth0}"
source "$(dirname "$0")/../common.sh"
if (( NNODES > 1 )); then
    : "${NCCL_HOME:?Set NCCL_HOME to the nvidia/nccl package directory (NCCL 2.32.3)}"
    export NCCL_HOME
    export LD_LIBRARY_PATH="$NCCL_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
# Real acceptance and real routing unless asked otherwise: ROUTING_SIMULATION=balanced (with
# SIMULATED_ACCEPT_LEN, e.g. 4.0, because the text is then meaningless) compares the MoE kernels
# under an even expert load.
unset TOKENSPEED_SPEC_SIMULATED_ACCEPT_LEN TOKENSPEED_MOE_ROUTING_SIMULATION
if [[ -n "${ROUTING_SIMULATION:-}" ]]; then
    export TOKENSPEED_MOE_ROUTING_SIMULATION="$ROUTING_SIMULATION"
    export TOKENSPEED_SPEC_SIMULATED_ACCEPT_LEN="${SIMULATED_ACCEPT_LEN:?set SIMULATED_ACCEPT_LEN with ROUTING_SIMULATION}"
fi
echo "routing: ${TOKENSPEED_MOE_ROUTING_SIMULATION:-real}, acceptance: ${TOKENSPEED_SPEC_SIMULATED_ACCEPT_LEN:-real}" >&2
export TOKENSPEED_HOST_IP="$SELF_IP"
# 1 to 32 requests of six verify rows; without the list the engine builds the twelve
# power-of-two workspaces below the prefill chunk, per model (DEPLOYMENT.md).
export TOKENSPEED_HOPPER_MEGA_MOE_CAPACITIES="${TOKENSPEED_HOPPER_MEGA_MOE_CAPACITIES-8,16,32,64,128,192}"
MEGA_MOE_MAX_ROWS="${MEGA_MOE_MAX_ROWS:-2048}"
read -r -a GRAPH_SIZES <<< "${GRAPH_CAPTURE_SIZES:-1 2 4 8 16 32}"
run "$PYTHON" -m tokenspeed.cli serve \
    --model "$MODEL" \
    --served-model-name deepseek-v4.1-flash \
    --trust-remote-code \
    --host 0.0.0.0 \
    --port "${PORT:-30000}" \
    --engine-startup-timeout 7200 \
    --dtype bfloat16 \
    --seed 968340402 \
    --max-model-len 1048576 \
    --max-num-seqs $((32 * EP)) \
    --speculative-algorithm DSPARK \
    --disable-prefill-graph \
    --disable-kvstore \
    --disable-prefix-caching \
    --engram-host-table \
    --engram-host-table-layout shared \
    --gpu-memory-utilization "${MEM_FRACTION:-0.90}" \
    --disable-weight-loader-prefetch-checkpoints \
    --distributed-timeout-seconds 7200 \
    --decode-log-interval 20 \
    --tensor-parallel-size 1 \
    --data-parallel-size "$EP" \
    --world-size "$EP" \
    --nprocs-per-node 8 \
    --enable-expert-parallel \
    --all2all-backend none \
    --moe-backend mega_moe \
    --deepseek-v4-mega-moe-max-num-tokens "$MEGA_MOE_MAX_ROWS" \
    --chunked-prefill-size "${CHUNK:-2048}" \
    --max-cudagraph-capture-size "${GRAPH_SIZES[-1]}" \
    --cudagraph-capture-sizes "${GRAPH_SIZES[@]}" \
    --nnodes "$NNODES" \
    --node-rank "$NODE_RANK" \
    --dist-init-addr "$MASTER_IP:${DIST_PORT:-31000}" \
    "$@"
