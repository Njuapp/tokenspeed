"""Per-rank spread of each wave of bench_closed_wave.py, read from the engine's own decode batch log.

The gateway's /get_loads is refreshed too slowly on this stack to catch short waves, so the spread is taken
from the engine: every `--decode-log-interval` decode batches each attention-DP rank logs
"Decode batch. #dp-rank: R, #running-req: N". A rank's share of a wave is the largest N it logged during the
wave; a wave is even when every rank's share is CC / DP. The result is the median over the first 3 measured
waves that are VALID and even (the same rule as check_spread.py).
usage: check_spread_log.py BENCH_DIR CC DP ENGINE_LOG [ENGINE_LOG ...]
"""

import calendar
import glob
import json
import os
import re
import sys
import time

bench, cc, dp = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
line_re = re.compile(
    r"(\d{4})-(\d\d)-(\d\d)T(\d\d):(\d\d):(\d\d)\.(\d+)Z.*Decode batch\. #dp-rank: (\d+), #running-req: (\d+)"
)
decode = []
for path in sys.argv[4:]:
    with open(path, errors="replace") as f:
        for line in f:
            m = line_re.search(line)
            if m:
                y, mo, d, h, mi, s = (int(x) for x in m.groups()[:6])
                t = calendar.timegm((y, mo, d, h, mi, s)) + float("0." + m.group(7))
                decode.append((t, int(m.group(8)), int(m.group(9))))
decode.sort()
names = [os.path.basename(p)[:-6] for p in glob.glob(f"{bench}/*.jsonl")]
ends = sorted((os.path.getmtime(f"{bench}/{w}.jsonl"), w) for w in names)
previous, even_waves = None, set()
for end, wave in ends:
    start = previous or end - 3600
    share = [0] * dp
    lines = 0
    for t, rank, running in decode:
        if start < t <= end and rank < dp:
            share[rank] = max(share[rank], running)
            lines += 1
    even = lines > 0 and share == [cc // dp] * dp
    if even:
        even_waves.add(wave)
    print(
        f"SPREAD {wave}: {lines} decode log lines; per-rank share {share} (sum {sum(share)}); "
        f"{'even' if even else 'NOT even' if lines else 'no log line'}"
    )
    previous = end
summary = json.load(open(f"{bench}/summary.json"))
measured = summary["waves"]
uneven = [f"wave{w['wave']}" for w in measured if f"wave{w['wave']}" not in even_waves]
ok = [
    w for w in measured if w["status"] == "VALID" and f"wave{w['wave']}" in even_waves
][:3]
result = {
    "cc": cc,
    "per_gpu": cc // dp,
    "measured_waves": len(measured),
    "uneven_waves": uneven,
    "even_valid_waves_used": [w["wave"] for w in ok],
}
if len(ok) == 3:
    med = sorted(ok, key=lambda w: w["throughput_tok_s"])[1]
    result.update(
        median_throughput_tok_s=round(med["throughput_tok_s"], 1),
        median_tpot_ms=round(med["tpot_ms"], 2),
        median_accept=round(med["accept"], 3),
        throughput_per_gpu=round(med["throughput_tok_s"] / summary["dp"], 1),
        spread_pct=round(
            100 * (max(w["throughput_tok_s"] for w in ok) / min(w["throughput_tok_s"] for w in ok) - 1), 2
        ),
    )
else:
    result["status"] = "fewer than 3 evenly spread valid waves: run again or raise WAVES"
print("EVEN_RESULT " + json.dumps(result))
