#!/usr/bin/env bash
# D with the fused Hopper MXFP4 MegaMoE: one 8-GPU node (DP8/EP8, NVSHMEM) or
# two nodes as one logical D worker (DP16/EP16, FlashInfer's NCCL GIN path).
#   D_NNODES=2 NODE_RANK=0|1 D_LOCAL_HOST=<this node> bash decode_mega.sh
source "$(dirname "$0")/common.sh"
D_NNODES="${D_NNODES:-1}"
NODE_RANK="${NODE_RANK:-0}"
D_LOCAL_HOST="${D_LOCAL_HOST:-$D_HOST}"
case "$D_NNODES" in 1|2) ;; *) echo "D_NNODES must be 1 or 2" >&2; exit 2;; esac
[[ "$NODE_RANK" =~ ^[0-9]+$ ]] && (( NODE_RANK < D_NNODES )) || exit 2
WORLD_SIZE=$((8 * D_NNODES))
# Row capacity per rank of the MegaMoE workspaces (6 verify rows per request).
MEGA_MOE_MAX_ROWS="${MEGA_MOE_MAX_ROWS:-96}"
if (( D_NNODES > 1 )); then
    # The GIN arena links NCCL's device bitcode: it has to be the NCCL that
    # nccl4py was built for (see DEPLOYMENT.md), not only the one torch loads.
    : "${NCCL_HOME:?Set NCCL_HOME to the nvidia/nccl package directory (NCCL 2.32.3)}"
    export NCCL_HOME
    export LD_LIBRARY_PATH="$NCCL_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
if [[ "${TRACE_BATCHES:-1}" == 1 ]]; then
    export H20_PD_BATCH_TRACE="${H20_PD_BATCH_TRACE:-$HERE/decode-node${NODE_RANK}-batches.jsonl}"
else
    unset H20_PD_BATCH_TRACE
fi
export PYTHONPATH="$HERE/observer:$PYTHONPATH"
if [[ -n "${SIMULATED_ACCEPT_LEN:-}" ]]; then
    export TOKENSPEED_SPEC_SIMULATED_ACCEPT_LEN="$SIMULATED_ACCEPT_LEN"
else
    unset TOKENSPEED_SPEC_SIMULATED_ACCEPT_LEN
fi
export TOKENSPEED_HOST_IP="$D_LOCAL_HOST"
GRAPH_MAX="${GRAPH_MAX:-32}"
read -r -a GRAPH_SIZES <<< "${GRAPH_CAPTURE_SIZES:-1 2 4 8 16 32}"
if (( D_NNODES > 1 )); then
    DIST_INIT_ADDR="$D_HOST:13580"
else
    DIST_INIT_ADDR="127.0.0.1:13580"
fi
run "$PYTHON" -m tokenspeed.cli serve \
    --headless \
    --model "$MODEL" \
    --served-model-name deepseek-v41-flash \
    --trust-remote-code \
    --dtype bfloat16 \
    --seed 968340402 \
    --max-model-len 1048576 \
    --max-num-seqs "$MAX_NUM_SEQS" \
    --speculative-algorithm DSPARK \
    --disable-prefill-graph \
    --disable-kvstore \
    --engram-host-table \
    --engram-host-table-layout shared \
    --gpu-memory-utilization 0.85 \
    --disable-weight-loader-prefetch-checkpoints \
    --decode-log-interval 1 \
    --enable-log-request-stats \
    --distributed-timeout-seconds 7200 \
    --disaggregation-transfer-backend mooncake \
    --disaggregation-layerwise-interval 0 \
    --data-parallel-address "$D_HOST" \
    --tensor-parallel-size 1 \
    --data-parallel-size "$WORLD_SIZE" \
    --nnodes "$D_NNODES" \
    --node-rank "$NODE_RANK" \
    --world-size "$WORLD_SIZE" \
    --enable-expert-parallel \
    --all2all-backend none \
    --moe-backend mega_moe \
    --deepseek-v4-mega-moe-max-num-tokens "$MEGA_MOE_MAX_ROWS" \
    --chunked-prefill-size 8192 \
    --disable-prefix-caching \
    --max-cudagraph-capture-size "$GRAPH_MAX" \
    --cudagraph-capture-sizes "${GRAPH_SIZES[@]}" \
    --disaggregation-mode decode \
    --data-parallel-rpc-port 18511 \
    --host "$D_LOCAL_HOST" \
    --port 18347 \
    --dist-init-addr "$DIST_INIT_ADDR" \
    "$@"
