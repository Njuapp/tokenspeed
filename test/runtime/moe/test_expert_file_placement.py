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

"""The expert placement file and the load profile, on CPU tensors.

A placement of 8 experts in 2 layers over EP 4 (two slots per rank) is small
enough to write every expectation out: what each rank's slots hold, the id
map a rank routes by, which files are refused and why, and the digest the EP
ranks compare.
"""

from __future__ import annotations

import copy
import json

import pytest
import torch

from tokenspeed.runtime.moe.expert_file_placement import (
    EXPERT_PLACEMENT_ENV,
    LOAD_MODES,
    LOAD_PROFILE_ENV,
    PLACEMENT_FORMAT,
    PLACEMENT_FORMAT_REPLICAS,
    PROFILE_FORMAT,
    ExpertLoadProfile,
    dummy_forwards,
    expert_placement_identity,
    expert_placement_path,
    load_expert_placement,
    with_dummy_forwards,
)

NUM_EXPERTS = 8
NUM_LAYERS = 2
EP_SIZE = 4
# [layer][slot] -> logical expert; rank r owns slots [2 * r, 2 * r + 2).
ROWS = [
    [5, 0, 7, 2, 1, 6, 3, 4],
    [3, 2, 1, 0, 7, 6, 5, 4],
]


def _file_data() -> dict:
    """A permutation file as the solver writes it, its ``meta`` included."""
    return {
        "format": PLACEMENT_FORMAT,
        "num_experts": NUM_EXPERTS,
        "num_layers": NUM_LAYERS,
        "ep_sizes": [EP_SIZE, 8],
        "physical_to_logical": copy.deepcopy(ROWS),
        "meta": {"solver": "test"},
    }


def _write(tmp_path, data, name: str = "placement.json") -> str:
    path = tmp_path / name
    path.write_text(json.dumps(data))
    return str(path)


def _load(
    path: str,
    *,
    num_layers: int = NUM_LAYERS,
    num_experts: int = NUM_EXPERTS,
    ep_size: int = EP_SIZE,
):
    """Load ``path`` for the test model unless a dimension is overridden."""
    return load_expert_placement(
        path, num_layers=num_layers, num_experts=num_experts, ep_size=ep_size
    )


def test_permutation_file_loads(tmp_path):
    path = _write(tmp_path, _file_data())
    placement = _load(path)

    assert placement.path == path
    assert placement.ep_size == EP_SIZE
    assert placement.num_layers == NUM_LAYERS
    assert placement.num_logical_experts == NUM_EXPERTS
    # A permutation has one slot per expert.
    assert placement.num_physical_experts == NUM_EXPERTS
    assert [list(row) for row in placement.physical_to_logical] == ROWS


def test_file_loads_for_every_listed_ep_size(tmp_path):
    placement = _load(_write(tmp_path, _file_data()), ep_size=8)

    assert placement.ep_size == 8
    # One slot per rank: rank r holds slot r.
    assert [placement.local_slot_logical_experts(0, rank) for rank in range(8)] == [
        [expert] for expert in ROWS[0]
    ]


def test_rank_slots_hold_the_rows_experts(tmp_path):
    placement = _load(_write(tmp_path, _file_data()))

    assert placement.local_slot_logical_experts(0, 0) == [5, 0]
    assert placement.local_slot_logical_experts(0, 1) == [7, 2]
    assert placement.local_slot_logical_experts(1, 3) == [5, 4]
    local = NUM_EXPERTS // EP_SIZE
    for layer, row in enumerate(ROWS):
        held = []
        for rank in range(EP_SIZE):
            slots = placement.local_slot_logical_experts(layer, rank)
            # Slot p of the layer belongs to rank p // local and holds row[p].
            assert slots == row[rank * local : (rank + 1) * local]
            held.extend(slots)
        assert held == row


def test_id_map_names_the_slot_that_holds_each_expert(tmp_path):
    placement = _load(_write(tmp_path, _file_data()))

    first = placement.id_map(0, 0, torch.device("cpu"))
    assert first.dtype == torch.int32
    assert first.tolist() == [1, 4, 3, 6, 7, 0, 5, 2]
    local = NUM_EXPERTS // EP_SIZE
    for layer, row in enumerate(ROWS):
        for rank in range(EP_SIZE):
            id_map = placement.id_map(layer, rank, torch.device("cpu")).tolist()
            # Without replicas every rank routes an expert to its one slot.
            assert id_map == [row.index(expert) for expert in range(NUM_EXPERTS)]
            # The loader fills rank r's slots with the experts routed there.
            for expert, slot in enumerate(id_map):
                owner, local_slot = divmod(slot, local)
                held = placement.local_slot_logical_experts(layer, owner)
                assert held[local_slot] == expert
            assert sorted(
                expert for expert, slot in enumerate(id_map) if slot // local == rank
            ) == sorted(placement.local_slot_logical_experts(layer, rank))


def _duplicate_expert(data):
    data["physical_to_logical"][1][0] = data["physical_to_logical"][1][1]


def _expert_out_of_range(data):
    data["physical_to_logical"][0][3] = NUM_EXPERTS


def _short_row(data):
    data["physical_to_logical"][0].pop()


def _long_row(data):
    data["physical_to_logical"][1].append(0)


def _non_integer_id(data):
    data["physical_to_logical"][0][0] = "5"


def _boolean_id(data):
    # True == 1 would pass a value comparison; ids must be integers.
    data["physical_to_logical"][0][4] = True


def _missing_layer_row(data):
    data["physical_to_logical"].pop()


def _rows_not_a_list(data):
    data["physical_to_logical"] = {"0": ROWS[0], "1": ROWS[1]}


def _other_expert_count(data):
    data["num_experts"] = 2 * NUM_EXPERTS


def _other_layer_count(data):
    data["num_layers"] = NUM_LAYERS + 1


def _ep_size_not_listed(data):
    data["ep_sizes"] = [8]


def _ep_sizes_not_a_list(data):
    data["ep_sizes"] = EP_SIZE


def _unknown_format(data):
    data["format"] = "tokenspeed-moe-expert-placement/0"


def _no_format(data):
    del data["format"]


@pytest.mark.parametrize(
    "damage,reason",
    [
        (_duplicate_expert, "layer 1 is not a permutation of 8 expert ids"),
        (_expert_out_of_range, "layer 0 is not a permutation of 8 expert ids"),
        (_short_row, "layer 0 does not list 8 expert ids"),
        (_long_row, "layer 1 does not list 8 expert ids"),
        (_non_integer_id, "layer 0 does not list 8 expert ids"),
        (_boolean_id, "layer 0 does not list 8 expert ids"),
        (_missing_layer_row, "physical_to_logical must hold 2 layer rows"),
        (_rows_not_a_list, "physical_to_logical must hold 2 layer rows"),
        (_other_expert_count, "placement is for 16 experts in 2 layers"),
        (_other_layer_count, "placement is for 8 experts in 3 layers"),
        (_ep_size_not_listed, "the model runs EP 4"),
        (_ep_sizes_not_a_list, "the model runs EP 4"),
        (_unknown_format, f"not a {PLACEMENT_FORMAT} or"),
        (_no_format, f"not a {PLACEMENT_FORMAT} or"),
    ],
)
def test_damaged_file_is_refused(tmp_path, damage, reason):
    data = _file_data()
    damage(data)
    path = _write(tmp_path, data)

    with pytest.raises(ValueError) as error:
        _load(path)

    # Every refusal names the variable and the file.
    assert str(error.value).startswith(f"{EXPERT_PLACEMENT_ENV}={path}: ")
    assert reason in str(error.value)


def test_file_for_another_model_is_refused(tmp_path):
    path = _write(tmp_path, _file_data())

    with pytest.raises(ValueError, match="the model has 16 in 2"):
        _load(path, num_experts=16)
    with pytest.raises(ValueError, match="the model has 8 in 40"):
        _load(path, num_layers=40)
    with pytest.raises(ValueError, match="solved for EP sizes .* runs EP 2"):
        _load(path, ep_size=2)


def test_experts_must_divide_over_the_ep_group(tmp_path):
    data = _file_data()
    data["ep_sizes"] = [1, 3]
    path = _write(tmp_path, data)

    with pytest.raises(ValueError, match="8 experts do not divide over EP 3"):
        _load(path, ep_size=3)
    # One rank has nothing to permute over.
    with pytest.raises(ValueError, match="8 experts do not divide over EP 1"):
        _load(path, ep_size=1)


def test_unreadable_file_is_refused(tmp_path):
    missing = str(tmp_path / "missing.json")
    with pytest.raises(ValueError, match="cannot read the placement") as error:
        _load(missing)
    assert str(error.value).startswith(f"{EXPERT_PLACEMENT_ENV}={missing}: ")

    truncated = tmp_path / "truncated.json"
    truncated.write_text(json.dumps(_file_data())[:-10])
    with pytest.raises(ValueError, match="cannot read the placement"):
        _load(str(truncated))

    not_an_object = _write(tmp_path, ROWS, name="rows.json")
    with pytest.raises(ValueError, match=f"not a {PLACEMENT_FORMAT} or"):
        _load(not_an_object)


def test_digest_follows_the_file_bytes(tmp_path):
    data = _file_data()
    first = _load(_write(tmp_path, data, name="a.json"))
    same_bytes = _load(_write(tmp_path, data, name="b.json"))

    assert same_bytes.sha256 == first.sha256
    assert same_bytes.digest == first.digest
    # Ranks compare it as a positive int64, with 0 meaning no placement.
    assert 0 < first.digest < 2**62

    other = _file_data()
    other["physical_to_logical"][1].reverse()
    assert _load(_write(tmp_path, other, name="c.json")).digest != first.digest

    # The same placement in other bytes is another file to the EP ranks.
    reformatted = tmp_path / "d.json"
    reformatted.write_text(json.dumps(data, indent=1))
    same_placement = _load(str(reformatted))
    assert same_placement.physical_to_logical == first.physical_to_logical
    assert same_placement.digest != first.digest


def test_identity_of_the_environment_file(tmp_path, monkeypatch):
    monkeypatch.delenv(EXPERT_PLACEMENT_ENV, raising=False)
    assert expert_placement_path() is None
    assert expert_placement_identity() is None
    monkeypatch.setenv(EXPERT_PLACEMENT_ENV, "")
    assert expert_placement_path() is None

    path = _write(tmp_path, _file_data())
    monkeypatch.setenv(EXPERT_PLACEMENT_ENV, path)
    identity = expert_placement_identity()

    assert expert_placement_path() == path
    assert identity.path == path
    assert identity.format == 1
    assert identity.num_slots == NUM_EXPERTS
    # The digest a model gets from loading the same bytes.
    assert identity.digest == _load(path).digest


def test_identity_tells_a_replica_file_apart(tmp_path, monkeypatch):
    # Three slots per rank: every rank also holds a copy of expert 0.
    row = [0, 1, 0, 2, 3, 0, 4, 5, 0, 6, 7, 0]
    home = [0, 1, 3, 4, 6, 7, 9, 10]
    data = {
        "format": PLACEMENT_FORMAT_REPLICAS,
        "num_experts": NUM_EXPERTS,
        "num_physical_experts": len(row),
        "num_layers": NUM_LAYERS,
        "ep_sizes": [EP_SIZE],
        "physical_to_logical": [row, row],
        "home_slot": [home, home],
    }
    path = _write(tmp_path, data, name="replicas.json")
    monkeypatch.setenv(EXPERT_PLACEMENT_ENV, path)

    identity = expert_placement_identity()
    assert identity.format == 2
    assert identity.num_slots == len(row)
    # More slots than experts: what a backend without replicas refuses.
    assert _load(path).num_physical_experts == len(row)


def test_identity_of_an_unreadable_file_is_refused(tmp_path, monkeypatch):
    path = str(tmp_path / "missing.json")
    monkeypatch.setenv(EXPERT_PLACEMENT_ENV, path)

    with pytest.raises(ValueError, match="cannot read the placement"):
        expert_placement_identity()


def test_load_profile_file_counts_routes_per_layer_and_mode(tmp_path, monkeypatch):
    # No GPU here: the counters only ask whether a CUDA graph is capturing.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    directory = tmp_path / "profile"
    profile = ExpertLoadProfile(str(directory), interval=1000)
    layers = [
        profile.counter(
            layer_index=layer, num_experts=NUM_EXPERTS, top_k=2, ep_rank=1, ep_size=4
        )
        for layer in range(NUM_LAYERS)
    ]
    for counter in layers:
        counter.allocate(torch.device("cpu"))
    decode, extend = LOAD_MODES.index("decode"), LOAD_MODES.index("extend")
    ids = torch.tensor([[0, 3], [3, 7], [5, 3]], dtype=torch.int32)

    layers[0].record(ids, decode)
    layers[0].record(ids[:1], decode)
    # A rank without rows still takes part in the launch.
    layers[0].record(ids[:0], extend)
    layers[1].record(ids[1:].to(torch.int64), extend)
    profile.write()

    data = json.loads((directory / "rank1.json").read_text())
    assert data["format"] == PROFILE_FORMAT
    assert data["rank"] == 1
    assert data["ep_size"] == 4
    group = data["groups"]["e8k2"]
    assert (group["num_experts"], group["top_k"], group["num_layers"]) == (8, 2, 2)
    first, second = group["layers"]
    assert (first["layer"], second["layer"]) == (0, 1)
    assert first["modes"]["decode"]["routes"] == [2, 0, 0, 4, 0, 1, 0, 1]
    assert first["modes"]["decode"]["rows"] == 4
    assert first["modes"]["decode"]["forwards"] == 2
    assert first["modes"]["extend"]["routes"] == [0] * NUM_EXPERTS
    assert first["modes"]["extend"]["forwards"] == 1
    assert set(second["modes"]) == {"extend"}
    assert second["modes"]["extend"]["routes"] == [0, 0, 0, 2, 0, 1, 0, 1]
    assert second["modes"]["extend"]["rows"] == 2
    assert first["modes"]["decode"]["padding_rows"] == 0
    assert data["counts_padding_rows"] is False


def _one_layer_profile(directory, top_k, device):
    profile = ExpertLoadProfile(str(directory), interval=1000)
    counter = profile.counter(
        layer_index=0, num_experts=NUM_EXPERTS, top_k=top_k, ep_rank=0, ep_size=4
    )
    counter.allocate(device, 64)
    return profile, counter


def _decode_counts(profile, directory):
    profile.write()
    data = json.loads((directory / "rank0.json").read_text())
    (group,) = data["groups"].values()
    return group["layers"][0]["modes"]["decode"]


def test_load_profile_leaves_out_filler_rows_of_a_padded_replay(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    directory = tmp_path / "profile"
    profile, counter = _one_layer_profile(directory, 1, torch.device("cpu"))
    decode = LOAD_MODES.index("decode")
    # Four requests of two rows each; request r's rows take expert r, and a
    # filler request's rows take expert 7.
    live = torch.tensor([[0], [0], [1], [1], [2], [2], [3], [3]])
    padded = torch.tensor([[0], [0], [1], [1], [7], [7], [7], [7]])

    # A graph of four requests replayed with two live ones.
    profile.mark_padded(2, 4)
    counter.record(padded, decode)
    # The same replay feeds a stack with five rows per request.
    counter.record(torch.tensor([[0]] * 5 + [[1]] * 5 + [[7]] * 10), decode)
    profile.clear_padded()
    counts = _decode_counts(profile, directory)
    assert counts["routes"] == [7, 7, 0, 0, 0, 0, 0, 0]
    assert (counts["rows"], counts["padding_rows"]) == (14, 14)

    # An idle rank replays the graph with filler rows only.
    profile.mark_padded(0, 4)
    counter.record(torch.full((8, 1), 7), decode)
    profile.clear_padded()
    counts = _decode_counts(profile, directory)
    assert counts["routes"] == [7, 7, 0, 0, 0, 0, 0, 0]
    assert (counts["rows"], counts["padding_rows"]) == (14, 22)

    # Without a mark every row counts: an unpadded replay, an eager forward.
    profile.mark_padded(4, 4)
    counter.record(live, decode)
    profile.clear_padded()
    counter.record(live, decode)
    counts = _decode_counts(profile, directory)
    assert counts["routes"] == [11, 11, 4, 4, 0, 0, 0, 0]
    assert (counts["rows"], counts["padding_rows"]) == (30, 22)


@pytest.mark.parametrize("live, padded", [(-1, 4), (5, 4), (0, 0)])
def test_load_profile_refuses_an_impossible_padding(tmp_path, live, padded):
    profile, _ = _one_layer_profile(tmp_path / "profile", 1, torch.device("cpu"))

    with pytest.raises(ValueError, match="live rows"):
        profile.mark_padded(live, padded)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA graph")
def test_captured_graph_follows_the_padding_of_each_replay(tmp_path):
    directory = tmp_path / "profile"
    device = torch.device("cuda")
    profile, counter = _one_layer_profile(directory, 2, device)
    decode = LOAD_MODES.index("decode")
    # Four requests of two rows; request r's rows take experts (r, r + 4).
    ids = torch.tensor(
        [[r, r + 4] for r in range(4) for _ in range(2)],
        dtype=torch.int32,
        device=device,
    )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        counter.record(ids, decode)
    # The capture launches nothing.
    assert _decode_counts(profile, directory)["rows"] == 0

    expected = [0] * NUM_EXPERTS
    padding = 0
    # Marking and clearing must not wait for the stream the graph runs on.
    torch.cuda.set_sync_debug_mode("error")
    try:
        for live in (4, 1, 0, 3):
            profile.mark_padded(live, 4)
            graph.replay()
            profile.clear_padded()
            for request in range(live):
                expected[request] += 2
                expected[request + 4] += 2
            padding += 2 * (4 - live)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    torch.cuda.synchronize()
    counts = _decode_counts(profile, directory)
    assert counts["routes"] == expected
    assert (counts["rows"], counts["padding_rows"]) == (16, padding)


def test_dummy_forwards_count_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    directory = tmp_path / "profile"
    profile = ExpertLoadProfile(str(directory), interval=1000)
    counter = profile.counter(
        layer_index=0, num_experts=NUM_EXPERTS, top_k=1, ep_rank=0, ep_size=4
    )
    decode = LOAD_MODES.index("decode")
    ids = torch.tensor([[0], [1], [2]])

    # A warm-up may run before the layer's counters exist.
    with profile.dummy_forwards():
        counter.record(ids, decode)
        counter.record(ids, decode)
    counter.record(ids, decode)

    counts = _decode_counts(profile, directory)
    assert counts["routes"] == [1, 1, 1, 0, 0, 0, 0, 0]
    assert (counts["rows"], counts["padding_rows"]) == (3, 6)


def test_dummy_forwards_nest_and_outrank_a_mark(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    directory = tmp_path / "profile"
    profile, counter = _one_layer_profile(directory, 1, torch.device("cpu"))
    decode = LOAD_MODES.index("decode")
    ids = torch.tensor([[0], [1], [2]])

    with profile.dummy_forwards():
        with profile.dummy_forwards():
            counter.record(ids, decode)
        # The inner block left; the outer one still holds.
        counter.record(ids, decode)
        # A graph replayed during a warm-up feeds dummy rows as well.
        profile.mark_padded(3, 3)
        counter.record(ids, decode)
        profile.clear_padded()
        counter.record(ids, decode)
    counter.record(ids, decode)

    counts = _decode_counts(profile, directory)
    assert counts["routes"] == [1, 1, 1, 0, 0, 0, 0, 0]
    assert (counts["rows"], counts["padding_rows"]) == (3, 12)


def test_counters_allocated_inside_a_forward_can_be_marked(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    directory = tmp_path / "profile"
    profile = ExpertLoadProfile(str(directory), interval=1000)
    counter = profile.counter(
        layer_index=0, num_experts=NUM_EXPERTS, top_k=1, ep_rank=0, ep_size=4
    )
    decode = LOAD_MODES.index("decode")
    ids = torch.tensor([[0], [1], [2], [3]])

    # A serving forward runs under inference mode; the graph owner marks
    # outside it.
    with torch.inference_mode():
        counter.record(ids, decode)
    profile.mark_padded(1, 2)
    with torch.inference_mode():
        counter.record(ids, decode)
    profile.clear_padded()

    counts = _decode_counts(profile, directory)
    assert counts["routes"] == [2, 2, 1, 1, 0, 0, 0, 0]
    assert (counts["rows"], counts["padding_rows"]) == (6, 2)


def test_profile_refuses_a_layer_fed_gathered_rows(tmp_path):
    profile = ExpertLoadProfile(str(tmp_path / "profile"), interval=1000)

    with pytest.raises(ValueError, match="gathered rows of its EP group"):
        profile.counter(
            layer_index=3,
            num_experts=NUM_EXPERTS,
            top_k=1,
            ep_rank=0,
            ep_size=4,
            own_rows=False,
        )


def test_dummy_forwards_without_a_profile_do_nothing(monkeypatch):
    monkeypatch.delenv(LOAD_PROFILE_ENV, raising=False)
    calls = []

    @with_dummy_forwards
    def warm_up(value):
        calls.append(value)
        return value + 1

    with dummy_forwards():
        assert warm_up(1) == 2
    assert calls == [1]
