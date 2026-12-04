"""Per-launch durations of the MegaMoE kernel in a trace: by position within a step (40 target layers + draft).
usage: gpu_prof_moe.py NUM_STEPS TRACE.json.gz [TRACE ...]"""
import gzip, json, statistics, sys

steps = int(sys.argv[1])
for path in sys.argv[2:]:
    with gzip.open(path, "rt") as f:
        d = json.load(f)
    ev = d["traceEvents"] if isinstance(d, dict) else d
    named = sorted(
        (e for e in ev if e.get("cat") == "kernel" and "megamoe" in e.get("name", "").lower()),
        key=lambda e: e["ts"],
    )
    # A launch is the main kernel plus the short MegaMoE-named kernel that follows it (FlashInfer
    # trees from PR 5374 head 12a7779 on run one after every launch); it lasts until that one ends.
    total = {}
    for e in named:
        total[e["name"]] = total.get(e["name"], 0.0) + e["dur"]
    main = max(total, key=total.get)
    k = []
    for e in named:
        if e["name"] == main:
            k.append({"ts": e["ts"], "dur": e["dur"]})
        elif k:
            k[-1]["dur"] = e["ts"] + e["dur"] - k[-1]["ts"]
    n = len(k) // steps
    durs = sorted(e["dur"] for e in k)
    pos = [[k[s * n + i]["dur"] for s in range(steps)] for i in range(n)]
    pm = [statistics.median(p) for p in pos]
    gaps = [k[i + 1]["ts"] - (k[i]["ts"] + k[i]["dur"]) for i in range(len(k) - 1)]
    name = path.split("/")[-1]
    print(
        f"== {name}: {len(k)} launches, {n} per step; median {statistics.median(durs):.0f} us, "
        f"mean {statistics.mean(durs):.0f}, p10 {durs[len(durs) // 10]:.0f}, p90 {durs[9 * len(durs) // 10]:.0f}; "
        f"sum per step {sum(durs) / steps / 1000:.2f} ms; median gap between launches {statistics.median(gaps):.0f} us"
    )
    print("   median by position in step:", [round(x) for x in pm])
