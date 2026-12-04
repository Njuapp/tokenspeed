"""Profile the GPU kernels of N decode steps at a fixed load, through the engine's own torch profiler.
usage: gpu_prof.py URL DP PER_GPU OUT_DIR BANK [NUM_STEPS]
Holds PER_GPU * DP requests in decode (real-text bank, greedy), waits until every request streams, then
POST /start_profile {"activities": ["GPU"], "num_steps": N} and /stop_profile; traces land in OUT_DIR."""
import json, os, sys, threading, time, urllib.request

url, dp, per, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
bank_path = sys.argv[5]
steps = int(sys.argv[6]) if len(sys.argv) > 6 else 40
cc = dp * per
os.makedirs(out, exist_ok=True)
bank = json.load(open(bank_path))["prompts"]
first = [None] * cc
done = [None] * cc
tokens = [0] * cc

def post(path, body, timeout=120):
    req = urllib.request.Request(url + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as f:
        return f.read().decode(errors="replace")

def one(i):
    body = {"input_ids": bank[i % len(bank)]["prompt_token_ids"], "stream": True,
            "sampling_params": {"max_new_tokens": 3000, "temperature": 0, "ignore_eos": True}}
    time.sleep(i * 0.002)
    req = urllib.request.Request(url + "/generate", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        for raw in r:
            line = raw.decode(errors="replace").strip()
            if line.startswith("data:") and line[5:].strip() != "[DONE]":
                if first[i] is None:
                    first[i] = time.time()
                tokens[i] = json.loads(line[5:]).get("meta_info", {}).get("completion_tokens", tokens[i])
    done[i] = time.time()

try:
    post("/flush_cache", {})
except Exception:
    pass
ts = [threading.Thread(target=one, args=(i,)) for i in range(cc)]
[t.start() for t in ts]
while any(f is None for f in first):
    time.sleep(0.5)
time.sleep(5)
a = (time.time(), sum(tokens))
time.sleep(4)
b = (time.time(), sum(tokens))
print("steady tok/s before profiling: %.1f" % ((b[1] - a[1]) / (b[0] - a[0])), flush=True)
print("start_profile:", post("/start_profile", {"output_dir": out, "num_steps": steps, "activities": ["GPU"],
                                                 "with_stack": False, "record_shapes": False})[:300], flush=True)
time.sleep(12)
try:
    print("stop_profile:", post("/stop_profile", {})[:300], flush=True)
except Exception as e:
    print("stop_profile:", repr(e)[:200], flush=True)
[t.join() for t in ts]
print("files:", sorted(os.listdir(out))[:40])
