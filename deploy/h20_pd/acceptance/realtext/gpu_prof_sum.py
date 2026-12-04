"""Summarize torch-profiler chrome traces of decode steps: GPU kernel time by name, per step.
usage: gpu_prof_sum.py NUM_STEPS TRACE.json.gz [TRACE ...]"""
import collections, gzip, json, re, sys

steps = int(sys.argv[1])
for path in sys.argv[2:]:
    with gzip.open(path, "rt") as f:
        d = json.load(f)
    ev = d["traceEvents"] if isinstance(d, dict) else d
    k = [e for e in ev if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset") and "dur" in e]
    if not k:
        print(path, "no GPU events"); continue
    t0, t1 = min(e["ts"] for e in k), max(e["ts"] + e["dur"] for e in k)
    by = collections.defaultdict(lambda: [0, 0.0])
    for e in k:
        name = re.sub(r"<.*", "", e["name"])[:70]
        by[name][0] += 1; by[name][1] += e["dur"]
    busy = sum(v[1] for v in by.values())
    print(f"== {path.split('/')[-1]}: {len(k)} GPU events over {(t1 - t0) / 1000:.1f} ms; {steps} steps -> "
          f"{(t1 - t0) / 1000 / steps:.2f} ms per step, kernel time {busy / 1000 / steps:.2f} ms per step")
    for name, (n, dur) in sorted(by.items(), key=lambda x: -x[1][1])[:16]:
        print(f"   {dur / 1000 / steps:8.3f} ms/step  {n / steps:7.1f} launches/step  {dur / n:8.1f} us each  {name}")
