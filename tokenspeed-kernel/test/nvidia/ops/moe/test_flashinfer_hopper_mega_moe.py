# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Run on Hopper with torchrun --standalone --nproc-per-node=2 -m pytest.

The internode case needs two nodes: on each of them
``torchrun --nnodes 2 --node_rank <0|1> --nproc_per_node <GPUs> --master_addr ...
-m pytest`` (nccl4py and FlashInfer's internode MXFP4 path installed).

The expert id map case runs under either launch with two or more ranks;
``-k expert_id_map`` selects it alone.
"""

import math
import os
from dataclasses import dataclass

import pytest
import torch
import torch.distributed as dist
from tokenspeed_kernel.ops.moe import moe_apply, moe_plan, moe_process_weights
from tokenspeed_kernel.platform import current_platform


@dataclass
class _Clamp:
    limit: float
    alpha: float


class _Experts(torch.nn.Module):
    def __init__(self, group):
        super().__init__()
        self.tp_size = 1
        self.ep_rank = group.rank()
        self.ep_size = group.size()
        self.num_local_experts = 4
        self.num_experts = self.num_local_experts * self.ep_size
        self.top_k = 1
        self.hidden_size = self.intermediate_size = 512
        self.swiglu_arg = _Clamp(limit=10.0, alpha=1.0)
        self._moe_backend_state = None
        # E2M1 code 2 is one. Make the down projection rank-dependent so
        # that a local-only computation cannot satisfy the reference.
        for name, rows, cols, value in (
            ("w13_weight", 1024, 256, 0x22),
            ("w2_weight", 512, 256, 0x22),
            ("w13_weight_scale", 1024, 16, 118),
            ("w2_weight_scale", 512, 16, 118 + self.ep_rank),
        ):
            self.register_buffer(
                name,
                torch.full(
                    (self.num_local_experts, rows, cols),
                    value,
                    device="cuda",
                    dtype=torch.uint8,
                ),
            )


@pytest.mark.skipif(
    not current_platform().is_hopper or int(os.environ.get("WORLD_SIZE", 1)) != 2,
    reason="requires two Hopper ranks under torchrun",
)
def test_hopper_mega_moe_remote_expert_graph():
    pytest.importorskip("nvshmem.core")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    try:
        group = dist.group.WORLD
        experts = _Experts(group)
        plan = moe_plan(
            "mxfp4",
            activation="swiglu",
            routing_mode="precomputed_topk",
            a2a_backend="none",
            ep_size=2,
            ispp=512,
            hidden=512,
            swiglu_form="standard",
            activation_clamped=True,
            expert_id_repeats=False,
            num_experts=8,
            top_k=1,
            process_group=group,
            persistent_max_num_tokens_per_gpu=8,
            fast_math=True,
            combine_order="rank",
            features=frozenset(),
            solution="mega_moe",
        )
        with torch.inference_mode():
            moe_process_weights(plan, experts)
        remote = 1 - group.rank()
        for rows in (2 + group.rank(), group.rank()):
            x = torch.ones(rows, 512, dtype=torch.bfloat16, device="cuda")
            ids = torch.full((rows, 1), 4 * remote, dtype=torch.int32, device="cuda")
            scores = torch.full((rows, 1), 0.5, device="cuda")

            def forward():
                return moe_apply(
                    plan,
                    x,
                    experts,
                    None,
                    scores,
                    ids,
                    max_num_tokens_per_gpu=3,
                    do_finalize=True,
                )

            with torch.inference_mode():
                forward()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                y = forward()
            scores.fill_(0.25)
            graph.replay()
            # FC1 produces gate=up=1; FC2 sums 512 copies of SiLU(1).
            expected = torch.full_like(x, 0.25 * 2**remote / (1 + math.exp(-1)))
            torch.testing.assert_close(y, expected, atol=0.025, rtol=0)
        experts._moe_backend_state.layer.destroy()
    finally:
        dist.destroy_process_group()


def _internode_job() -> bool:
    world = int(os.environ.get("WORLD_SIZE", 1))
    return world > int(os.environ.get("LOCAL_WORLD_SIZE", world))


@pytest.mark.skipif(
    not current_platform().is_hopper or not _internode_job(),
    reason="requires Hopper ranks on two nodes under torchrun",
)
def test_hopper_mega_moe_internode_graph():
    """An EP group across two nodes: every rank routes to the same-index rank
    of the other node, on an explicit EP process group as the runtime passes."""
    pytest.importorskip("nccl.core.device.cute")
    world = int(os.environ["WORLD_SIZE"])
    per_node = int(os.environ["LOCAL_WORLD_SIZE"])
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    try:
        group = dist.new_group(ranks=list(range(world)))
        experts = _Experts(group)
        plan = moe_plan(
            "mxfp4",
            activation="swiglu",
            routing_mode="precomputed_topk",
            a2a_backend="none",
            ep_size=world,
            ispp=512,
            hidden=512,
            swiglu_form="standard",
            activation_clamped=True,
            expert_id_repeats=False,
            num_experts=4 * world,
            top_k=1,
            process_group=group,
            persistent_max_num_tokens_per_gpu=8,
            fast_math=True,
            combine_order="rank",
            features=frozenset(),
            solution="mega_moe",
        )
        # What MoELayer derives from the mapping (expert.py).
        plan["ep_ranks_per_node"] = per_node
        with torch.inference_mode():
            moe_process_weights(plan, experts)
        rank = group.rank()
        remote = (rank + per_node) % world
        for rows in (2 + rank % 3, rank % 2):
            x = torch.ones(rows, 512, dtype=torch.bfloat16, device="cuda")
            ids = torch.full((rows, 1), 4 * remote, dtype=torch.int32, device="cuda")
            scores = torch.full((rows, 1), 0.5, device="cuda")

            def forward():
                return moe_apply(
                    plan,
                    x,
                    experts,
                    None,
                    scores,
                    ids,
                    max_num_tokens_per_gpu=4,
                    do_finalize=True,
                )

            with torch.inference_mode():
                forward()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                y = forward()
            scores.fill_(0.25)
            graph.replay()
            # FC1 produces gate=up=1; FC2 sums 512 copies of SiLU(1), scaled by
            # the owner's rank-dependent down-projection scale.
            expected = torch.full_like(x, 0.25 * 2**remote / (1 + math.exp(-1)))
            torch.testing.assert_close(y, expected, rtol=0.02, atol=0)
        experts._moe_backend_state.layer.destroy()
    finally:
        dist.destroy_process_group()


def _placed_experts(group, slot_experts):
    """Experts whose output depends on the logical expert each local slot holds.

    Logical expert ``e`` scales its down projection by ``2 ** (e % 16)``,
    whichever rank and slot hold it.
    """
    experts = _Experts(group)
    scales = torch.tensor(
        [118 + expert % 16 for expert in slot_experts], dtype=torch.uint8, device="cuda"
    )
    experts.w2_weight_scale.copy_(scales[:, None, None])
    return experts


@pytest.mark.skipif(
    not current_platform().is_hopper or int(os.environ.get("WORLD_SIZE", 1)) < 2,
    reason="requires at least two Hopper ranks under torchrun",
)
def test_hopper_mega_moe_expert_id_map_graph():
    """Experts permuted over the EP ranks and routed by their logical ids.

    Two layers on one EP group hold the same logical experts: one in
    contiguous slots without a map, one permuted with ``plan["expert_id_map"]``.
    The same rows and logical ids must give the same output from both, in an
    eager forward and when a captured graph replays other ids.
    """
    world = int(os.environ["WORLD_SIZE"])
    per_node = int(os.environ.get("LOCAL_WORLD_SIZE", world))
    pytest.importorskip("nccl.core.device.cute" if _internode_job() else "nvshmem.core")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    try:
        group = dist.new_group(ranks=list(range(world)))
        rank = group.rank()
        num_experts = 4 * world
        # Slot p holds logical expert (p + 5) % n, so the four slots of a rank
        # hold experts of two contiguous owners and no expert keeps its slot.
        slot_experts = [(slot + 5) % num_experts for slot in range(num_experts)]
        id_map = [0] * num_experts
        for slot, expert in enumerate(slot_experts):
            id_map[expert] = slot

        def build(local_experts):
            experts = _placed_experts(group, local_experts)
            plan = moe_plan(
                "mxfp4",
                activation="swiglu",
                routing_mode="precomputed_topk",
                a2a_backend="none",
                ep_size=world,
                ispp=512,
                hidden=512,
                swiglu_form="standard",
                activation_clamped=True,
                expert_id_repeats=False,
                num_experts=num_experts,
                top_k=1,
                process_group=group,
                persistent_max_num_tokens_per_gpu=8,
                fast_math=True,
                combine_order="rank",
                features=frozenset(),
                solution="mega_moe",
            )
            # What MoELayer derives from the mapping (expert.py).
            plan["ep_ranks_per_node"] = per_node
            with torch.inference_mode():
                moe_process_weights(plan, experts)
            return plan, experts

        layers = [
            build(range(4 * rank, 4 * rank + 4)),
            build(slot_experts[4 * rank : 4 * rank + 4]),
        ]
        # What the runtime sets for an expert placement file.
        layers[1][0]["expert_id_map"] = torch.tensor(
            id_map, dtype=torch.int64, device="cuda"
        )
        for rows in (8 - rank % 3, rank % 2):
            x = torch.ones(rows, 512, dtype=torch.bfloat16, device="cuda")
            # Over the group, both sets of ids reach every expert, local and
            # remote, and a row's replayed id differs from its captured one.
            steps = torch.arange(rows, dtype=torch.int32, device="cuda")[:, None]
            ids = (4 * rank + 1 + 3 * steps) % num_experts
            replay_ids = (ids + 1) % num_experts
            scores = torch.full((rows, 1), 0.5, device="cuda")

            def forward():
                # Copied: FlashInfer pools equal workspaces across layers.
                return [
                    moe_apply(
                        plan,
                        x,
                        experts,
                        None,
                        scores,
                        ids,
                        max_num_tokens_per_gpu=8,
                        do_finalize=True,
                    ).clone()
                    for plan, experts in layers
                ]

            def check(outputs, routed, score):
                contiguous, mapped = outputs
                # FC1 produces gate=up=1; FC2 sums 512 copies of SiLU(1),
                # scaled by the routed expert's down-projection scale.
                scale = torch.pow(2.0, (routed % 16).float())
                expected = (score * scale / (1 + math.exp(-1))).expand(-1, 512)
                # The tolerances of the cases above: absolute for the small
                # outputs, relative for the large ones. Experts differ by 2x.
                torch.testing.assert_close(
                    contiguous, expected.to(contiguous.dtype), rtol=0.02, atol=0.025
                )
                torch.testing.assert_close(mapped, contiguous, rtol=0.02, atol=0.025)

            with torch.inference_mode():
                check(forward(), ids, 0.5)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                outputs = forward()
            ids.copy_(replay_ids)
            scores.fill_(0.25)
            graph.replay()
            check(outputs, replay_ids, 0.25)
        for _, experts in layers:
            experts._moe_backend_state.layer.destroy()
    finally:
        dist.destroy_process_group()
