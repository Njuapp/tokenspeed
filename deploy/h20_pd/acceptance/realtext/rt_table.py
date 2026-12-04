"""Table of a real-text sweep: per level, over the measured waves that are VALID and evenly spread.
usage: rt_table.py RUN_DIR [RUN_DIR ...]   (each holds cc<N>/bench/summary.json and cc<N>/bench_summary.txt)
step_ms = TPOT x accept = time per decode cycle of a request (independent of the acceptance length).
"""
import glob, json, os, re, statistics, sys

for run in sys.argv[1:]:
    rows = []
    for d in sorted(glob.glob(f"{run}/cc*"), key=lambda p: int(re.sub(r"\D", "", os.path.basename(p)))):
        try:
            summ = json.load(open(f"{d}/bench/summary.json"))
        except OSError:
            continue
        even = None
        for line in open(f"{d}/bench_summary.txt"):
            if line.startswith("EVEN_RESULT"):
                even = json.loads(line[len("EVEN_RESULT "):])
        uneven = set(even["uneven_waves"]) if even else set()
        ok = [w for w in summ["waves"] if w["status"] == "VALID" and f"wave{w['wave']}" not in uneven]
        if not ok:
            rows.append((summ["cc"], summ["dp"], 0, None)); continue
        use = ok[:3] if len(ok) >= 3 else ok
        tps = statistics.median(w["throughput_tok_s"] for w in use)
        acc = statistics.median(w["accept"] for w in use)
        step = statistics.median(w["tpot_ms"] * w["accept"] for w in use)
        rows.append((summ["cc"], summ["dp"], len(ok), (tps, acc, step, [round(w["tpot_ms"] * w["accept"], 2) for w in ok])))
    print(f"== {run}")
    print("per_gpu  cc   even_waves  tok/s   tok/s/gpu  tpot_ms  accept  step_ms   step_ms of every even wave")
    for cc, dp, n, r in rows:
        if r is None:
            print(f"{cc//dp:>6} {cc:>4} {n:>6}   no even valid wave"); continue
        tps, acc, step, steps = r
        print(f"{cc//dp:>6} {cc:>4} {n:>6}{'' if n>=3 else '*'}   {tps:>8.1f} {tps/dp:>9.1f} {cc*1000/tps:>8.2f} {acc:>7.3f} {step:>8.2f}   {steps}")
