#!/usr/bin/env python3
"""Check a load profile before a placement is solved from it.

usage: check_profile.py PROFILE_DIR [--bench DIR ...] [--mode decode]

  ROWS     per rank: real rows and filler rows of the target model's first layer
  ACCOUNT  with --bench (output directories of realtext/bench_closed_wave.py): the real rows against six rows
           per decode cycle the clients saw (stream events after a request's first). Give only the waves
           whose steps the profile holds: it is written at eager forwards, so the short wave sent last to
           flush it is not in the file.
  CONC     route concentration: effective experts (1 / sum of squared shares) and the hottest experts' share

A profile written by a tree that counts filler rows (padded graph replays, warm-ups on dummy input; they all
take one expert set per layer) has no "counts_padding_rows": false; the first line says so, and ACCOUNT then
shows more rows than the clients' decode cycles explain.
"""
import argparse
import glob
import json
import os
import sys

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("profile")
ap.add_argument("--bench", nargs="*", default=[])
ap.add_argument("--mode", default="decode")
ap.add_argument("--rows-per-cycle", type=int, default=6)
a = ap.parse_args()

profile = {}
for path in sorted(glob.glob(os.path.join(a.profile, "rank*.json"))):
    data = json.load(open(path))
    profile[data["rank"]] = data
if not profile:
    sys.exit(f"no rank*.json in {a.profile}")
first = profile[min(profile)]
group = max(first["groups"], key=lambda k: first["groups"][k]["num_experts"])
num_experts = first["groups"][group]["num_experts"]
layers = [entry["layer"] for entry in first["groups"][group]["layers"]]
counting = sorted(r for r, d in profile.items() if d.get("counts_padding_rows", True))
print(
    f"PROFILE {a.profile}: ranks {sorted(profile)}, group {group}, mode {a.mode}; "
    + (
        f"ranks {counting} COUNT FILLER ROWS (old recorder)"
        if counting
        else "filler rows left out"
    )
)


def mode_of(data, layer):
    for entry in data["groups"][group]["layers"]:
        if entry["layer"] == layer:
            return entry["modes"].get(a.mode) or {}
    return {}


dropped = sum(
    entry.get("dropped", 0)
    for data in profile.values()
    for entry in data["groups"][group]["layers"]
)
if dropped:
    print(
        f"DROPPED {dropped} launches (summed over layers and ranks) were not counted: counters missing "
        "under a graph capture, so every replay of that graph is missing"
    )
real = filler = 0
for rank in sorted(profile):
    entry = mode_of(profile[rank], layers[0])
    rows, pad = entry.get("rows", 0), entry.get("padding_rows", 0)
    real += rows
    filler += pad
    print(
        f"ROWS rank {rank:2d}: real {rows:9d} filler {pad:9d} forwards {entry.get('forwards', 0)} "
        f"graph captures {entry.get('graph_captures', 0)}"
    )
print(
    f"ROWS all ranks: real {real}, filler {filler} ({filler / max(1, real + filler):.1%} of the rows fed)"
)
if a.bench:
    requests = events = 0
    for directory in a.bench:
        for path in sorted(
            glob.glob(os.path.join(directory, "**", "*.jsonl"), recursive=True)
        ):
            for line in open(path):
                record = json.loads(line)
                if isinstance(record, dict) and record.get("events"):
                    requests += 1
                    events += len(record["events"])
    expect = a.rows_per_cycle * (events - requests)
    print(
        f"ACCOUNT clients: {requests} requests, {events - requests} decode cycles = {expect} rows; "
        f"profile {real} real rows; difference {real - expect:+d} ({(real - expect) / max(1, expect):+.3%})"
    )
effective, shares = [], {6: [], 24: [], 48: [], 96: []}
for layer in layers:
    routes = [0] * num_experts
    for data in profile.values():
        for expert, count in enumerate(mode_of(data, layer).get("routes", [])):
            routes[expert] += count
    total = sum(routes)
    if not total:
        continue
    ordered = sorted(routes, reverse=True)
    effective.append(total * total / sum(c * c for c in ordered))
    for k in shares:
        shares[k].append(sum(ordered[:k]) / total)
if effective:
    mean = lambda values: sum(values) / len(values)
    print(
        f"CONC effective experts {mean(effective):.0f} of {num_experts} (min {min(effective):.0f}, "
        f"max {max(effective):.0f}); hottest 6 / 24 / 48 / 96 take "
        + " / ".join(f"{100 * mean(shares[k]):.1f}" for k in (6, 24, 48, 96))
        + "% of the routes"
    )
