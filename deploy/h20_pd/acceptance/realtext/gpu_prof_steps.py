#!/usr/bin/env python3
"""Decode-step timeline of an engine GPU profile, over every rank's trace.

Input: a directory of torch-profiler traces written by gpu_prof.py (one per rank,
`*-DP<rank>-TP0.trace.json.gz`), NUM_STEPS decode steps each.

Every rank launches the MegaMoE kernel 43 times per step (target layers and the draft
model). Between two launches a rank runs its own attention and the rest. For launch i
of a step, on rank r, all inside that rank's own clock:

    dur_r(i)   time inside the MegaMoE kernel (includes waiting for peers)
    gap_r(i)   from the end of launch i to the start of launch i+1
    busy_r(i)  GPU kernel time of everything else in that gap
    interval   dur + gap, start of launch i to start of launch i+1

The ranks run in lockstep, so the interval is what the step pays for a layer.

usage: gpu_prof_steps.py DIR NUM_STEPS [--json OUT.json] [--label NAME]
"""
import argparse
import bisect
import glob
import gzip
import json
import re
import statistics as st


def med(x):
    return st.median(x) if x else float("nan")


def load(path, steps):
    with gzip.open(path, "rt") as f:
        d = json.load(f)
    ev = d["traceEvents"] if isinstance(d, dict) else d
    base = d.get("baseTimeNanoseconds", 0) / 1e3 if isinstance(d, dict) else 0.0
    k = sorted(
        (e for e in ev if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset") and "dur" in e),
        key=lambda e: e["ts"],
    )
    named = [e for e in k if "megamoe" in e["name"].lower()]
    other = [e for e in k if "megamoe" not in e["name"].lower()]
    # A launch is the main MegaMoE kernel plus any small MegaMoE-named kernel that follows it
    # (the newer FlashInfer tree runs a short second kernel after each launch).
    total = {}
    for e in named:
        total[e["name"]] = total.get(e["name"], 0.0) + e["dur"]
    main_name = max(total, key=total.get)
    moe, aux_us = [], 0.0
    for e in named:
        if e["name"] == main_name:
            moe.append(dict(ts=e["ts"], dur=e["dur"]))
        elif moe:
            moe[-1]["dur"] = e["ts"] + e["dur"] - moe[-1]["ts"]
            aux_us += e["dur"]
    n = len(moe) // steps
    assert n * steps == len(moe), (path, len(moe), steps)
    ots = [e["ts"] for e in other]
    cum = [0.0]
    for e in other:
        cum.append(cum[-1] + e["dur"])
    start = [e["ts"] for e in moe]
    dur = [e["dur"] for e in moe]
    gap, busy, count = [], [], []
    for i in range(len(moe) - 1):
        a, b = start[i] + dur[i], start[i + 1]
        lo, hi = bisect.bisect_left(ots, a), bisect.bisect_left(ots, b)
        gap.append(b - a)
        busy.append(cum[hi] - cum[lo])
        count.append(hi - lo)
    return dict(n=n, base=base, start=start, dur=dur, gap=gap, busy=busy, count=count,
                aux_names=sorted(x for x in total if x != main_name), aux_us=aux_us / max(1, len(moe)),
                host=d.get("host_name", "?") if isinstance(d, dict) else "?")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("steps", type=int)
    ap.add_argument("--json")
    ap.add_argument("--label", default=None)
    a = ap.parse_args()
    files = {}
    for p in glob.glob(a.dir + "/*.trace.json.gz"):
        m = re.search(r"-DP(\d+)-TP", p)
        files[int(m.group(1))] = p
    ranks = sorted(files)
    R = {r: load(files[r], a.steps) for r in ranks}
    n = R[ranks[0]]["n"]
    S = a.steps
    L = S * n - 1  # launches that have a following launch
    label = a.label or a.dir
    hosts = sorted({R[r]["host"].split(".")[0] for r in ranks})
    print(f"== {label}: {len(ranks)} ranks on {hosts}, {S} steps, {n} MegaMoE launches per step")
    r0 = R[ranks[0]]
    if r0["aux_names"]:
        print(f"   each launch also runs {len(r0['aux_names'])} short MegaMoE-named kernel(s), {r0['aux_us']:.1f} us per launch, counted inside the launch: "
              + "; ".join(x[:110] for x in r0["aux_names"]))

    # Lockstep check: the interval of one launch should agree across ranks.
    iv = {r: [R[r]["dur"][i] + R[r]["gap"][i] for i in range(L)] for r in ranks}
    dev = [max(iv[r][i] for r in ranks) - min(iv[r][i] for r in ranks) for i in range(L)]
    print(f"   interval spread across ranks per launch: median {med(dev):.0f} us, p90 {sorted(dev)[9 * L // 10]:.0f} us")

    def per_pos(key, r):
        x = R[r][key] if key != "interval" else iv[r]
        return [med([x[s * n + i] for s in range(S) if s * n + i < L]) for i in range(n)]

    pos = {key: {r: per_pos(key, r) for r in ranks} for key in ("dur", "gap", "busy", "interval", "count")}
    # Across ranks, per launch: who is late and by how much.
    gap_max = [max(R[r]["gap"][i] for r in ranks) for i in range(L)]
    gap_med = [med([R[r]["gap"][i] for r in ranks]) for i in range(L)]
    gap_min = [min(R[r]["gap"][i] for r in ranks) for i in range(L)]
    dur_max = [max(R[r]["dur"][i] for r in ranks) for i in range(L)]
    dur_med = [med([R[r]["dur"][i] for r in ranks]) for i in range(L)]
    dur_min = [min(R[r]["dur"][i] for r in ranks) for i in range(L)]
    busy_max = [max(R[r]["busy"][i] for r in ranks) for i in range(L)]
    busy_med = [med([R[r]["busy"][i] for r in ranks]) for i in range(L)]
    ivm = [med([iv[r][i] for r in ranks]) for i in range(L)]

    def by_pos(x):
        return [med([x[s * n + i] for s in range(S) if s * n + i < L]) for i in range(n)]

    P = dict(interval=by_pos(ivm), dur_max=by_pos(dur_max), dur_med=by_pos(dur_med), dur_min=by_pos(dur_min),
             gap_max=by_pos(gap_max), gap_med=by_pos(gap_med), gap_min=by_pos(gap_min),
             busy_max=by_pos(busy_max), busy_med=by_pos(busy_med))
    step = sum(P["interval"])
    print(f"   step {step / 1e3:.2f} ms = sum over {n} launches of the interval (median over steps and ranks)")
    for key in ("dur_min", "dur_med", "dur_max", "gap_min", "gap_med", "gap_max", "busy_med", "busy_max"):
        print(f"   sum per step {key:9s} {sum(P[key]) / 1e3:7.2f} ms   per launch {sum(P[key]) / n:6.1f} us")
    for key in ("interval", "dur_min", "dur_med", "dur_max", "gap_min", "gap_med", "gap_max", "busy_med"):
        print(f"   by position {key:9s}", " ".join(f"{v:.0f}" for v in P[key]))
    # Per rank totals: which ranks arrive last (largest gap) and wait least (smallest dur).
    print("   per rank, sum per step (ms): " + " | ".join(
        f"r{r} dur {sum(pos['dur'][r]) / 1e3:.2f} gap {sum(pos['gap'][r]) / 1e3:.2f} busy {sum(pos['busy'][r]) / 1e3:.2f}"
        for r in ranks))
    # How often each rank has the largest gap of a launch (the one the others wait for).
    late = {r: 0 for r in ranks}
    for i in range(L):
        late[max(ranks, key=lambda r: R[r]["gap"][i])] += 1
    print("   share of launches where the rank has the largest gap: " + " ".join(f"r{r}:{100 * late[r] / L:.0f}%" for r in ranks))
    if a.json:
        json.dump(dict(label=label, ranks=ranks, hosts=hosts, n=n, steps=S, P=P, step_us=step,
                       per_rank={str(r): {k: pos[k][r] for k in pos} for r in ranks}), open(a.json, "w"))


if __name__ == "__main__":
    main()
