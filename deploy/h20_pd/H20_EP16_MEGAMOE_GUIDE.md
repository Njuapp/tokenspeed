# H20 / Hopper 跨机 EP16 MXFP4 MegaMoE 使用指南

本指南面向希望在 **H20（78-SM Hopper）** 上部署、评测或二次开发 **DeepSeek-V4.1 Flash（MXFP4 专家权重）跨机 DP16/EP16（2×8 GPU）与单机 DP8/EP8（1×8 GPU）融合 MegaMoE** 的用户。

---

## 1. 仓库与分支配对

跨机 EP16 MXFP4 MegaMoE 需要以下两个仓库的配套分支同时安装（上游 FlashInfer 0.7.3 不包含跨机 NCCL GIN MXFP4 路径及本次优化）：

- **FlashInfer 分支**：[`Njuapp/flashinfer` — `perf/h20-mxfp4-ep16-internode`](https://github.com/Njuapp/flashinfer/tree/perf/h20-mxfp4-ep16-internode)
  - 基线：`12a77791`
  - 包含内容：SM90 MXFP4 跨机 NCCL GIN 通信接线、`FLASHINFER_MOE_EP_GIN_SMALL_LAUNCH=auto`（含 `THREAD_PUT`）、单次启动 fused staging（`fused_stage.py`）、`fc2_row_store`（含 `(256, 32, 256)` 与折叠 `(256, 64, 256)`）、K256 FC1 流水线与 FC2 H128 转换重叠、`internode_topk_reduce` 并行预取、以及大 batch / Prefill 的 swap-AB 2-phase `early_return` 与 `coop` 内联修复。
- **TokenSpeed 分支**：[`Njuapp/tokenspeed` — `perf/h20-mxfp4-ep16`](https://github.com/Njuapp/tokenspeed/tree/perf/h20-mxfp4-ep16)
  - 基线：`a9e8bdc`
  - 包含内容：Hopper MXFP4 MegaMoE 单机/跨机适配器、内置 78-SM EP8/EP16 双分布调优 tactics 表（含 EP16 `1024..8192` 的 `dispatch_warps=1` 以触发 `early_return`）、静态 EPLB 专家排布录制与求解套件、节点内 DSpark 草稿 MoE（`TOKENSPEED_DSPARK_NODE_LOCAL_MOE=1`）及真实文本端到端验收脚本。

---

## 2. 软硬件前置条件与安装

### 2.1 硬件与网络要求

- **GPU**：Hopper（SM90，内置调优表针对 78-SM H20；其他 SM 数自动退回 FlashInfer 启发式策略）。
- **单机 EP8**：1 节点 × 8 GPU，机内 NVLink 互联，使用 NVSHMEM 对称堆。
- **双机 EP16**：2 节点 × 8 GPU，机内 NVLink + 跨机 **GPUDirect RDMA（需加载 `nvidia_peermem`）**，每张 GPU 对应 1 张 RDMA NIC，且**两台机器上的 GPU 序号与 HCA 映射顺序必须一致**。
  - 跨机路径通过 **NCCL GIN** 传输（每个 token 仅跨 RDMA 一次到对端节点的同号 GPU，再在机内分发并归约回传），**不依赖 NVSHMEM 跨机**。
  - 若开启 `TOKENSPEED_DSPARK_NODE_LOCAL_MOE=1`，草稿模型在机内走 NVSHMEM，目标模型跨机走 NCCL GIN，二者在同一进程中共存。

### 2.2 关键依赖版本（务必严格匹配）

- **NCCL 2.32.3（`nvidia-nccl-cu13==2.32.3`）**：跨机 GIN 内核在编译期直接链接 NCCL 设备端 bitcode，**必须**与 `nccl4py==0.6.0` 版本严格一致。PyTorch 自带的 NCCL 通常版本不同，必须单独安装并通过 `NCCL_HOME` 与 `LD_LIBRARY_PATH` 显式指向该目录。
- **Python 依赖**：
  - `nvshmem4py-cu13==0.3.1`（单机 NVSHMEM 与节点内草稿 MoE）
  - `nccl4py==0.6.0` 与 `llvmlite`（跨机 NCCL GIN）
  - CUDA 13 运行时环境（旧宿主机驱动可通过 `H20_CUDA_COMPAT=1` 启用容器内 forward-compat 库，详见 `README.md`）

### 2.3 安装步骤（两台节点均需执行，保证环境完全一致）

```bash
# 1. 拉取两个配套分支
git clone -b perf/h20-mxfp4-ep16-internode https://github.com/Njuapp/flashinfer.git /workspace/flashinfer
git clone -b perf/h20-mxfp4-ep16 https://github.com/Njuapp/tokenspeed.git /workspace/tokenspeed

# 2. 安装跨机 GIN 与单机 NVSHMEM 所需依赖
pip install --no-deps nvidia-nccl-cu13==2.32.3
pip install nvshmem4py-cu13==0.3.1 nccl4py==0.6.0 llvmlite

# 3. 以可编辑模式安装 FlashInfer（或直接放入 PYTHONPATH 最前面）
pip install --no-build-isolation --no-deps -e /workspace/flashinfer

# 4. 安装 TokenSpeed 与 tokenspeed-kernel（按仓库根目录说明完成编译）
pip install --no-build-isolation --no-deps -e /workspace/tokenspeed
pip install --no-build-isolation --no-deps -e "/workspace/tokenspeed/tokenspeed-kernel/python[hopper-mega-moe-cu13,hopper-mega-moe-internode]"
```

### 2.4 启动前环境自检（强烈建议在两台节点分别运行）

```bash
# 定位单独安装的 NCCL 2.32.3 目录
export NCCL_HOME="$(python3 -c 'import nvidia.nccl, os; print(os.path.dirname(nvidia.nccl.__file__))')"
export LD_LIBRARY_PATH="$NCCL_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

python3 - <<'PY'
import ctypes, os, torch
import flashinfer
from flashinfer.moe_ep import Sm90_Fp8_Mxfp4_Bf16_PullCutedsl_MegaMoeConfig
from nccl.core.device.cute import Gin

lib = ctypes.CDLL(os.path.join(os.environ["NCCL_HOME"], "lib", "libnccl.so.2"))
ver = ctypes.c_int()
lib.ncclGetVersion(ctypes.byref(ver))
cfg = Sm90_Fp8_Mxfp4_Bf16_PullCutedsl_MegaMoeConfig()
print("NCCL_HOME:", os.environ["NCCL_HOME"])
print("NCCL version code:", ver.value, "(expect 23203 for 2.32.3)")
print("FlashInfer path:", flashinfer.__file__)
print("Has internode GIN config:", hasattr(cfg, "enable_nccl_gin") and hasattr(cfg, "ranks_per_node"))
print("GPU:", torch.cuda.get_device_name(0), "SMs:", torch.cuda.get_device_properties(0).multi_processor_count)
PY

# 检查 RDMA 与 nvidia_peermem
lsmod | grep nvidia_peermem || echo "WARNING: nvidia_peermem not loaded"
ibv_devinfo -l 2>/dev/null || true
```

确认输出满足：
- `NCCL version code: 23203`
- `Has internode GIN config: True`
- `nvidia_peermem` 已加载且每节点有 8 张可用 RDMA 设备

---

## 3. 快速开始

所有启动脚本位于 `/workspace/tokenspeed/deploy/h20_pd/`，请先进入对应目录。

### 场景 A：聚合引擎（Prefill + Decode 同机运行，最易上手与验收）

适合直接提供 HTTP `/generate` 接口，或进行端到端真实文本性能评测。脚本为 `deploy/h20_pd/acceptance/serve_aggregated.sh`。

#### 1) 双机 DP16 / EP16 启动（推荐配置）

在 **Node 0（主节点，`IP0`）** 上运行：

```bash
cd /workspace/tokenspeed/deploy/h20_pd/acceptance

export MODEL=/models/DeepSeek-V4.1-Flash-1017
export TS_ROOT=/workspace/tokenspeed
export PYTHON=$(which python3)
export NCCL_HOME="$(python3 -c 'import nvidia.nccl, os; print(os.path.dirname(nvidia.nccl.__file__))')"
export NET_IF=eth0                       # 按实际管理网口修改

# 推荐性能配置（默认全开内核优化，无需额外 FlashInfer 开关）
export TOKENSPEED_DSPARK_NODE_LOCAL_MOE=1
export TOKENSPEED_HOPPER_MEGA_MOE_CAPACITIES="8,16,32,64,128,192"
# 强烈建议挂载静态 EPLB 纯置换文件（见第 4 节）
# export TOKENSPEED_MOE_EXPERT_PLACEMENT=/path/to/ep16_perm.json

EP=16 NODE_RANK=0 SELF_IP=$IP0 MASTER_IP=$IP0 \
  bash serve_aggregated.sh > node0.log 2>&1 &
```

在 **Node 1（从节点，`IP1`）** 上运行完全相同的环境变量，仅修改 `NODE_RANK=1` 与 `SELF_IP=$IP1`：

```bash
cd /workspace/tokenspeed/deploy/h20_pd/acceptance

export MODEL=/models/DeepSeek-V4.1-Flash-1017
export TS_ROOT=/workspace/tokenspeed
export PYTHON=$(which python3)
export NCCL_HOME="$(python3 -c 'import nvidia.nccl, os; print(os.path.dirname(nvidia.nccl.__file__))')"
export NET_IF=eth0

export TOKENSPEED_DSPARK_NODE_LOCAL_MOE=1
export TOKENSPEED_HOPPER_MEGA_MOE_CAPACITIES="8,16,32,64,128,192"
# export TOKENSPEED_MOE_EXPERT_PLACEMENT=/path/to/ep16_perm.json

EP=16 NODE_RANK=1 SELF_IP=$IP1 MASTER_IP=$IP0 \
  bash serve_aggregated.sh > node1.log 2>&1 &
```

> **重要提醒**：`TOKENSPEED_DSPARK_NODE_LOCAL_MOE=1`、`TOKENSPEED_MOE_EXPERT_PLACEMENT` 与 `TOKENSPEED_HOPPER_MEGA_MOE_CAPACITIES` 必须在**两个节点的所有进程中保持完全一致**。如果某节点漏设 `TOKENSPEED_DSPARK_NODE_LOCAL_MOE`，引擎会在初始化阶段主动报错退出，避免死锁。

#### 2) 单机 DP8 / EP8 对照启动

```bash
cd /workspace/tokenspeed/deploy/h20_pd/acceptance

export MODEL=/models/DeepSeek-V4.1-Flash-1017
export TS_ROOT=/workspace/tokenspeed
export PYTHON=$(which python3)
export NET_IF=eth0
export TOKENSPEED_HOPPER_MEGA_MOE_CAPACITIES="8,16,32,64,128,192"
# export TOKENSPEED_MOE_EXPERT_PLACEMENT=/path/to/ep8_perm.json

EP=8 NODE_RANK=0 SELF_IP=$IP0 \
  bash serve_aggregated.sh > ep8.log 2>&1 &
```

#### 3) 等待就绪与烟测

首次启动会执行 CuTe DSL 内核编译、权重预处理与 CUDA Graph 捕获（通常需数分钟），在 Node 0 上等待服务就绪并发送烟测请求：

```bash
until curl -sf http://127.0.0.1:30000/readiness > /dev/null; do sleep 10; done
echo "Engine is ready!"

curl --fail http://127.0.0.1:30000/generate \
  -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-v4.1-flash","text":"What is 17 + 26? Answer with just the number.","sampling_params":{"temperature":0,"max_new_tokens":16},"stream":false}'
```

启动日志健康检查：
- 开启 `TOKENSPEED_DSPARK_NODE_LOCAL_MOE=1` 时，两节点日志中应出现 `HOPPER_MEGA_MOE_OWN_GROUP ... ep_size=8 ranks_per_node=8 ... path=nvshmem`（说明草稿模型已走节点内 NVSHMEM）。
- 不应出现 `ptxas warning ... C7504`（寄存器上限失效警告）或 NCCL/CUDA 异常。

---

### 场景 B：PD 分离部署（1P1D / 2P1D 中的双机 DP16/EP16 Decode）

使用 `deploy/h20_pd/decode_mega.sh` 启动无头 Decode 节点，配合 `gateway.sh`（SMG）和 `prefill.sh`（P 节点）。

1. **D Node 0（同时运行 SMG 网关）**：

```bash
cd /workspace/tokenspeed/deploy/h20_pd

export MODEL=/models/DeepSeek-V4.1-Flash-1017
export TS_ROOT=/workspace/tokenspeed
export PYTHON=$(which python3)
export SMG_RUNTIME=/opt/gateway-runtime
export D_HOST=$IP0
export NCCL_SOCKET_IFNAME=eth0
export GLOO_SOCKET_IFNAME=eth0
export NCCL_HOME="$(python3 -c 'import nvidia.nccl, os; print(os.path.dirname(nvidia.nccl.__file__))')"

# 推荐性能参数
export TOKENSPEED_DSPARK_NODE_LOCAL_MOE=1
# MEGA_MOE_MAX_ROWS=96 覆盖 16 req/GPU（每请求 6 verify 行）；需跑 32 req/GPU 时设为 192
export MEGA_MOE_MAX_ROWS=192
export TOKENSPEED_HOPPER_MEGA_MOE_CAPACITIES="8,16,32,64,128,192"
# export TOKENSPEED_MOE_EXPERT_PLACEMENT=/path/to/ep16_perm.json

# 先启动 SMG（2P1D 时改为 P_COUNT=2）
bash gateway.sh > gateway.log 2>&1 &

# 再启动 D Node 0
D_NNODES=2 NODE_RANK=0 D_LOCAL_HOST=$IP0 \
  bash decode_mega.sh > d0.log 2>&1 &
```

2. **D Node 1（不要启动第二个 SMG）**：

```bash
cd /workspace/tokenspeed/deploy/h20_pd

export MODEL=/models/DeepSeek-V4.1-Flash-1017
export TS_ROOT=/workspace/tokenspeed
export PYTHON=$(which python3)
export D_HOST=$IP0
export NCCL_SOCKET_IFNAME=eth0
export GLOO_SOCKET_IFNAME=eth0
export NCCL_HOME="$(python3 -c 'import nvidia.nccl, os; print(os.path.dirname(nvidia.nccl.__file__))')"

export TOKENSPEED_DSPARK_NODE_LOCAL_MOE=1
export MEGA_MOE_MAX_ROWS=192
export TOKENSPEED_HOPPER_MEGA_MOE_CAPACITIES="8,16,32,64,128,192"
# export TOKENSPEED_MOE_EXPERT_PLACEMENT=/path/to/ep16_perm.json

D_NNODES=2 NODE_RANK=1 D_LOCAL_HOST=$IP1 \
  bash decode_mega.sh > d1.log 2>&1 &
```

3. **P 节点**：按 `DEPLOYMENT.md` 启动 `prefill.sh`（指向 `D_HOST`）。启动前可使用 `DRY_RUN=1 bash decode_mega.sh` 仅打印完整命令而不占卡。

---

## 4. 静态 EPLB 专家排布（强烈推荐）

真实文本路由存在明显热点集中，使用静态 EPLB 排布文件将热点专家均衡分配到各个 EP rank，可在 H20 上为 8–32 req/GPU 带来约 **2–3%** 的额外步长收益。

> **H20 实测建议**：优先使用**纯置换（permutation，不加 `--replicas`）**文件。在 H20 上增加副本槽位（replica）会增加单卡活跃专家数并占用每层每卡 ~0.7 GB 显存，反而比纯置换慢 1.7–5.2%。

### 完整 4 步流程

```bash
cd /workspace/tokenspeed/deploy/h20_pd/acceptance

# 第 1 步：录制负载（两节点均设置 TOKENSPEED_MOE_LOAD_PROFILE 到各自可写或共享目录，
# 注意必须保持 --disable-prefill-graph，serve_aggregated.sh 默认已开启）
export TOKENSPEED_MOE_LOAD_PROFILE=/tmp/moe_profile_ep16
export TOKENSPEED_MOE_LOAD_PROFILE_INTERVAL=50
# 启动引擎后，用独立于评测集的真实文本语料跑 2~3 轮（如每卡 10 req），
# 静置约 1 分钟后再补发一轮短请求以确保图回放统计落盘。

# 第 2 步：校验录制文件（确认不含 padding filler 行且与真实解码行数一致）
python3 placement/check_profile.py /tmp/moe_profile_ep16 --bench <录制波次输出目录>

# 第 3 步：求解静态 EPLB 排布文件（推荐纯置换；如需副本可加 --replicas 8 --replica-threshold 0.25）
python3 placement/solve_placement.py /tmp/moe_profile_ep16 \
  --ep-size 16 --modes decode --allow-graph-replay-profile \
  --output /shared/ep16_perm.json

# 第 4 步：两节点挂载同一个排布文件启动服务
export TOKENSPEED_MOE_EXPERT_PLACEMENT=/shared/ep16_perm.json
```

---

## 5. 关键环境变量与参数速查

### 5.1 TokenSpeed 服务侧开关

| 环境变量 | 默认值 | 建议 / 说明 |
| --- | --- | --- |
| `NCCL_HOME` | 无 | **双机必配**：指向 `nvidia-nccl-cu13==2.32.3` 安装目录，并将其 `$NCCL_HOME/lib` 置入 `LD_LIBRARY_PATH` 最前。 |
| `TOKENSPEED_DSPARK_NODE_LOCAL_MOE` | 未设置（关闭） | **双机强烈推荐设为 `1`**：将 DSpark 3 层草稿 MoE 留在各自节点 8 卡 NVSHMEM 内运行，目标模型保持 EP16 GIN；每步减少 0.2–0.4 ms，接受长度不变。所有 rank 必须一致。 |
| `TOKENSPEED_HOPPER_MEGA_MOE_CAPACITIES` | 2 的幂阶梯 | **含 Prefill 时强烈推荐设为 `8,16,32,64,128,192`**（限制值 `MEGA_MOE_MAX_ROWS` 会自动追加）。跨机时每个 workspace 会创建独立 NCCL communicator 与 CPU 轮询线程；不设该项在 `limit=2048` 时会建 24 个轮询线程争抢 CPU 核导致变慢。 |
| `TOKENSPEED_MOE_EXPERT_PLACEMENT` | 未设置 | **生产推荐**：指向静态 EPLB 排布 JSON 文件，所有 rank 必须完全一致。 |
| `TOKENSPEED_HOPPER_MEGA_MOE_TUNED_TACTICS` | `1`（开启） | 默认启用内置 78-SM DSV4.1-Flash 的 EP8/EP16 双分布调优 tactics 表（含 EP16 `1024..8192` 的 `adw=1` 以开启 `early_return`）。设为 `0` 可回退 FlashInfer 启发式策略做 A/B。 |
| `TOKENSPEED_HOPPER_MEGA_MOE_FC2_ACT_SCALE_K` | 未设置（自动） | 可固定为 `128` 或 `64`。未设置时遵循 FlashInfer 默认（384 专家 top-6 用 `128`，草稿 128 专家或带副本排布用 `64`）。 |
| `MEGA_MOE_MAX_ROWS` | `decode_mega.sh` 为 `96`；`serve_aggregated.sh` 为 `2048` | 透传给 `--deepseek-v4-mega-moe-max-num-tokens`。Decode 并发 `R` req/GPU 需要至少 `6 * R` 行（DSpark verify=6）。 |

### 5.2 FlashInfer 内核侧开关（全部默认处于最优状态，一般无需手动设置）

| 环境变量 | 默认值 | 说明（仅用于 A/B 对比或排障） |
| --- | --- | --- |
| `FLASHINFER_MOE_EP_GIN_SMALL_LAUNCH` | `auto` | `auto` 在跨机 `max_tokens_per_rank < 256` 时自动启用 5 项小 batch 跨机优化（`EARLY_PAY`、`SCHED_PUTS`、`LATE_RET_WAIT`、`REDUCE_SPLIT`、`THREAD_PUT`）；可选 `auto` / `on` / `off`。 |
| `FLASHINFER_MEGA_FUSED_STAGE` | `1` | 单次启动 CuTe DSL 融合 staging（BF16→FP8 量化 + 路由重排）；设为 `0` 退回多 kernel Torch 路径。 |
| `MEGA_K256_FC1_PIPE` | 自动（`N<64` 用 `1`，`N>=64` 用 `2`） | K256 FC1 主循环流水线模式；可手动设为 `0` / `1` / `2` 做对照。 |
| `MEGA_FC2_H128_N32_OVERLAP` | `1` | 在 `N<=32` 且寄存器预算 `>=176` 时重叠 FC2 H128 类型转换；设为 `0` 关闭。 |
| `FLASHINFER_MOE_EP_GIN_NODE_DEDUP` | `auto` | 大 batch 跨机节点级去重策略；可选 `auto` / `on` / `off`。 |
| `FLASHINFER_MOE_EP_NCCL_INLINE_BITCODE` | `1` | 内联链接 NCCL GIN 设备端 bitcode；设为 `0` 禁用内联（会显著变慢，仅排障用）。 |
| Swap-AB `early_return`（2-phase） | 自动触发 | 无需环境变量。跨机且 `max_tokens_per_rank >= 1024` 且 `active_dispatch_warps == 1` 时自动启用；TokenSpeed 内置 EP16 tactics 表已对 `1024..32768` 配置好。 |

---

## 6. 验证测试与基准复现

### 6.1 FlashInfer 跨机与单机正确性测试

**16 卡跨机 MXFP4 MegaMoE 测试**（在两个节点上同时执行）：

```bash
export NCCL_HOME="$(python3 -c 'import nvidia.nccl, os; print(os.path.dirname(nvidia.nccl.__file__))')"
export LD_LIBRARY_PATH="$NCCL_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

cd /workspace/flashinfer
torchrun --nnodes 2 --node_rank "$NODE_RANK" --nproc_per_node 8 \
  --master_addr "$MASTER_IP" --master_port 29560 \
  -m pytest tests/moe_ep/test_moe_ep_sm90_pull_mxfp4_mega_internode.py -q
```

预期：**16/16 全部通过**。

**单机多卡正确性测试**：

```bash
cd /workspace/flashinfer
# 8 卡测试（除显式要求 world_size==4 的 bulk_offsets 用例外）
torchrun --standalone --nproc_per_node 8 \
  -m pytest tests/moe_ep/test_moe_ep_sm90_pull_mxfp4_mega_multirank.py -k "not bulk_offsets" -q

# 4 卡测试（覆盖 bulk_offsets）
torchrun --standalone --nproc_per_node 4 \
  -m pytest tests/moe_ep/test_moe_ep_sm90_pull_mxfp4_mega_multirank.py -k "bulk_offsets" -q
```

### 6.2 FlashInfer 独立跨机内核 Benchmark

```bash
# 两节点同时执行（测试 DSV4.1-Flash 形状：H=5120, I=2304, E=384, top-k=6）
cd /workspace/flashinfer
torchrun --nnodes 2 --node_rank "$NODE_RANK" --nproc_per_node 8 \
  --master_addr "$MASTER_IP" --master_port 29561 \
  benchmarks/bench_moe_ep_sm90_mxfp4_internode.py \
  --mode internode \
  --tokens 6,12,24,48,96,192,1024,2048,4096 \
  --hidden 5120 --intermediate 2304 --num-experts 384 --top-k 6 \
  --kernel-profile
```

> **计时规范提醒**：跨路径对比（如 EP16 vs EP8）请始终开启 `--kernel-profile`，并以最后启动 rank 的纯内核耗时（`kernel_min_rank_us`）为主指标，避免宿主机侧 CUDA Event 计时引入 ~20 μs 的 launch 偏差。

### 6.3 端到端真实文本闭环评测

在运行聚合引擎的 Node 0 上执行（使用 8K 真实文本提示词库 `prompts_8k.json`，真实 DSpark 接受率）：

```bash
cd /workspace/tokenspeed/deploy/h20_pd/acceptance

# 可按需从 ShareGPT V3 生成 8K prompt 题库
# python3 realtext/make_prompts.py --model "$MODEL" --sharegpt /path/to/ShareGPT_V3.json --out prompts_8k.json

BANK=prompts_8k.json bash rt_sweep.sh ./rt_out_ep16 16 "1 2 4 8 16 32" 5 node0.log node1.log
```

---

## 7. 参考验收成绩（78-SM H20 实测）

测试环境：2×8 卡 78-SM 限核 Hopper（对标 H20，InfiniBand，每卡 1 张 RDMA NIC），DeepSeek-V4.1 Flash（MXFP4，DSpark 真实接受率），8K 真实文本提示词，静态 EPLB 纯置换排布，`TOKENSPEED_DSPARK_NODE_LOCAL_MOE=1`。

### 7.1 端到端真实文本 Decode 步长（ms / step，越低越好）

| 每卡并发 (req/GPU) | 升级后 EP8 (ms) | 本分支 EP16 (ms) | EP16 相对 EP8 | 本分支 EP16 吞吐 (tok/s/GPU) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 18.92 | 19.46 | +2.9% | 204.3 |
| 2 | 22.01 | **21.78** | **-1.0%** | 350.6 |
| 4 | 27.08 | **25.35** | **-6.4%** | 554.1 |
| 8 | 32.25 | **30.68** | **-4.9%** | 863.6 |
| 16 | 48.09 | **44.31** | **-7.9%** | 1219.9 |
| 32 | 73.83 | 74.53 | +0.9% | 1436.5 |

> 说明：1 req/GPU 下 EP8 受益于上游单节点专用路径（`solo_dispatch_preamble + early_cta_exit + single_barrier_tail`）；核心服务区间 **2–16 req/GPU 下 EP16 全面领先升级后 EP8（-1.0% 至 -7.9%）**，且相比早期 EP16 基线提速 **3.4%–6.3%**。

### 7.2 大 Batch / Prefill 跨机 `early_return` 加速（纯内核 `kernel_min_rank_us`）

| Tokens/rank | 关闭 `early_return` (μs) | 开启 `early_return` (μs) | 加速 | 数值一致性 |
| ---: | ---: | ---: | ---: | --- |
| 1024 | 2385.6 | **2173.5** | **-8.9%** | 逐位一致 |
| 2048 | 4339.7 | **3902.6** | **-10.1%** | 逐位一致 |
| 4096 | 8279.7 | **7364.1** | **-11.1%** | 逐位一致 |

---

## 8. 常见问题与排障

1. **启动报 `NCCL_HOME` 缺失或 NCCL GIN bitcode 链接失败 / 运行极慢**
   - 检查 `echo $NCCL_HOME` 与 `$NCCL_HOME/lib/libnccl.so.2` 版本是否为 `2.32.3`（`23203`）。
   - 确认 `LD_LIBRARY_PATH` 中 `$NCCL_HOME/lib` 排在 PyTorch 自带 `nvidia/nccl/lib` 之前。
2. **开启 Prefill 后（`MEGA_MOE_MAX_ROWS=2048`）跨机 Decode 明显变慢**
   - 检查是否漏设 `TOKENSPEED_HOPPER_MEGA_MOE_CAPACITIES="8,16,32,64,128,192"`。不设时会为所有 2 的幂容量各建一个 NCCL communicator，导致 CPU 轮询核耗尽。
3. **启动时因 `TOKENSPEED_DSPARK_NODE_LOCAL_MOE` 报错退出**
   - 检查两个节点上是否都导出了完全相同的 `TOKENSPEED_DSPARK_NODE_LOCAL_MOE=1`。该校验是刻意的防挂死保护。
4. **双机启动卡在初始化 / RDMA 通信超时**
   - 确认两节点 `MASTER_IP` / `D_HOST` 均指向 Node 0，且 `NCCL_SOCKET_IFNAME` / `GLOO_SOCKET_IFNAME` / `NET_IF` 对应实际可互通网口。
   - 确认两节点均已加载 `nvidia_peermem`，无残留旧 GPU 进程占用端口（`30000` / `31000` / `13580` / `18511`）。
5. **首次启动耗时较长（数分钟）**
   - CuTe DSL 首次按 `(shape, capacity, tactic)` 编译内核并做 Graph 捕获属于正常现象。确认编译缓存目录位于高速可写盘上，避免放在低配额 NFS 主目录。
6. **在 16 req/GPU 下出现 `CUDA error` 或显存不足**
   - 检查 `--gpu-memory-utilization`（聚合引擎默认 `0.90`，PD Decode 默认 `0.85`）以及是否误挂载了含大量副本槽位的 placement 文件（每副本每卡约占 0.7 GB）。
