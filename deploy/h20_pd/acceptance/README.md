# EP8 against EP16: real-text acceptance of the Hopper MegaMoE

One aggregated engine (prefill and decode in the same `ts serve`, no P node) serves real text with real
DSpark acceptance. The comparison is attention DP8 + MoE EP8 on one node against DP16 + EP16 on two, at the
same number of requests per GPU.

Files: `serve_aggregated.sh` (engine), `rt_sweep.sh` (load), `realtext/` (client, spread check, table,
profiler helpers), `placement/solve_placement.py` (static expert placement from a load profile).

## Method

- Workload: 160 prompts of exactly 8192 tokens cut from ShareGPT V3 (`realtext/make_prompts.py`, seed 42),
  1024 output tokens, greedy, `ignore_eos`, streaming over `/generate`. A second bank (seed 43, no prompt in
  common, though it is cut from the same corpus and 2% of its 32-token windows also occur in the first) is
  used only to record the load profile a placement is solved from.
- A wave releases `per GPU x GPUs` requests together. The window runs from "every request has its first
  token" to "the first request finishes"; prefill is outside it. Per level: a 32-token warm-up wave, one
  discarded wave, then the measured waves; the result is the median of the first three valid, evenly spread
  ones.
- The gateway places requests itself. `--stagger-ms 2` (request i is submitted 2i ms after the release)
  makes most waves even; a wave counts only if every rank logged exactly `per GPU` running requests
  (`realtext/check_spread_log.py` reads the engine's `Decode batch. #dp-rank` lines, because the gateway's
  `/get_loads` is refreshed too slowly for short waves).
- **Step time** = TPOT x acceptance length = time of one decode cycle. The waves of a level repeat within
  0.1-0.5% and repeated runs within 0.3-0.4%. It depends on the text far less than throughput does, but not
  zero: the second half of the prompts gives up to 0.9% other step times at 2 and 4 requests per GPU.
  Throughput follows the acceptance length, which differs by several percent between prompt sets and, at
  EP16, between placement files. Compare step times; for throughput give the 8-GPU engine both halves of the
  prompts the 16-GPU engine serves (`SECOND_HALF=1`).
- Engine settings are those of `decode.sh` minus the PD parts, with `--chunked-prefill-size 2048`, graph
  sizes 1 2 4 8 16 32 and `TOKENSPEED_HOPPER_MEGA_MOE_CAPACITIES=8,16,32,64,128,192`.

```bash
# node 0 (and node 1 with NODE_RANK=1 for EP16)
EP=16 NODE_RANK=0 SELF_IP=$IP0 MASTER_IP=$IP0 NET_IF=eth0 MODEL=/models/DeepSeek-V4.1-Flash-1017 \
    bash serve_aggregated.sh > node0.log 2>&1 &
until curl -sf http://127.0.0.1:30000/readiness > /dev/null; do sleep 10; done
BANK=prompts_8k.json bash rt_sweep.sh out 16 "1 2 4 8 16 32" 5 node0.log node1.log
```

## Static expert placement

`TOKENSPEED_MOE_EXPERT_PLACEMENT=<file>` on every EP rank permutes each layer's experts over the ranks and
can keep copies of the hottest experts on every rank (replica slots). The ranks compare the file before they
load a weight.

1. Record: start the engine with `TOKENSPEED_MOE_LOAD_PROFILE=<dir>` and
   `TOKENSPEED_MOE_LOAD_PROFILE_INTERVAL=50`, with the serving graph sizes. Serve the held-out bank (we used
   three waves at 10 requests per GPU), wait a minute, then send one more short wave so the counters of the
   graph-replayed steps are written.
2. Check: `python3 placement/check_profile.py <dir> --bench <output of the three waves>`. The real rows must
   equal six rows per decode cycle the clients saw (ours: +0.004% at EP16, +0.007% at EP8). The files of
   the results below were solved from these two recordings, made before the last review changes to the
   recorder, which do not touch the decode counts; with the final recorder only the EP8 recording was
   repeated (+0.007% again).
3. Solve: `python3 placement/solve_placement.py <dir> --ep-size 16 --modes decode
   --allow-graph-replay-profile --replicas 8 --replica-threshold 0.25 --output rt16-r8.json`. Without
   `--replicas` the file is a permutation and serves EP16 and EP8 alike; a file with replicas is for one EP
   size and needs a profile recorded at that size. `--replica-threshold 0.25` copies an expert to every rank
   when it holds more than a quarter of a rank's mean load, `0` always copies the `--replicas` hottest. The
   solver's "quota" columns belong to another device and can be ignored.
4. Serve with the file. Each replica slot costs one expert's weights per layer on every GPU (about 0.7 GB
   for the 40 layers).

**Filler rows (fixed 2026-11-27).** A decode graph is replayed at the batch size of the busiest rank,
rounded up to a captured size, so a rank with fewer running requests, or none, feeds filler requests of six
rows each, and the warm-up forwards before every graph capture feed dummy rows. All of them take one fixed
expert set per layer (one to three variants, depending on the layer). The recorder used to count them. The
profiles the 2026-11-26 files were solved from, recorded with graph sizes 1-16, held 20% (EP16) and 18%
(EP8) filler rows, enough for the filler experts to look like each layer's hottest and for `--replicas` to
copy them. With the serving graph sizes, as step 1 asks, 45% (EP16) and 44% (EP8) of the rows the ranks fed
were filler. The recorder now leaves them out (`padding_rows` in the profile says how many), the profile
says so with `"counts_padding_rows": false`, and the solver refuses a profile without that key unless
`--allow-padding-rows` is given. Rows of a running request all count, also those that verify rejected draft
tokens. Limits: prefill graph replays are not marked, so record with `--disable-prefill-graph` (the engine
warns); an MoE backend that does not own the EP exchange feeds every rank the gathered rows of its group,
and the engine then refuses to record.

## Results (2026-11-27)

All tests ran on H100 80 GB cards limited to 78 SMs, standing in for H20; no real H20 was measured (driver
535 with the CUDA 13 forward-compatible libraries, InfiniBand, one RDMA NIC per GPU). Step time in ms at 1 /
2 / 4 / 8 / 16 / 32 requests per GPU. The placement files are solved from the profile without filler rows.

| Routing | EP8 | EP16 | EP16 against EP8 |
| --- | --- | --- | --- |
| Balanced (simulated, fixed acceptance 4.0; 2026-11-26) | 25.41 / 30.15 / 31.59 / 34.14 / 45.32 / 68.70 | 25.37 / 26.09 / 27.94 / 31.45 / 45.25 / 73.80 | -0.2 / -13.5 / -11.6 / -7.9 / -0.2 / +7.4% |
| Real text, permutation | 20.82 / 24.10 / 28.52 / 34.09 / 50.13 / 76.34 | 23.14 / 25.13 / 28.52 / 34.20 / 49.40 / 82.12 | +11.1 / +4.3 / 0.0 / +0.3 / -1.5 / +7.6% |
| Real text, replicas of the experts above a quarter of a rank's load | 20.92 / 24.23 / 28.58 / 34.23 / 50.38 / 76.59 | 23.45 / 25.60 / 29.18 / 34.75 / 50.13 / 83.86 | +12.1 / +5.7 / +2.1 / +1.5 / -0.5 / +9.5% |
| Real text, the 8 hottest experts of a layer on every rank | 21.26 / 24.99 / 29.75 / 35.54 / 51.22 / 77.84 | 23.80 / 26.12 / 29.95 / 35.54 / 51.66 / 86.70 | +12.0 / +4.5 / +0.7 / 0.0 / +0.9 / +11.4% |
| Real text, permutation from the old profile (with filler rows), same day and nodes | 21.04 / 24.43 / 28.87 / 34.81 / 51.82 / 78.79 | 23.26 / 25.38 / 29.01 / 35.08 / 50.81 / 84.71 | +10.5 / +3.9 / +0.5 / +0.8 / -1.9 / +7.5% |
| Real text, no placement (2026-11-26, other workspace capacities) | 20.84 / 24.18 / 28.54 / 34.71 / 51.87 / 78.98 | 23.29 / 25.46 / 29.06 / 35.73 / 52.15 / 86.90 | +11.8 / +5.3 / +1.8 / +2.9 / +0.5 / +10.0% |

- With an even expert load EP16 is faster per GPU from 2 to 8 requests per GPU, as the kernel benchmark
  says.
- On real text it is not, whichever placement. With a permutation the two are level at 4 and 8 requests per
  GPU, EP16 is 1-2% ahead at 16 and behind elsewhere; with replica files it is never clearly ahead. The
  ratios are good to about half a point: EP8 serves the first half of the prompts EP16 serves, and with
  both halves the permutation row reads +11.0 / +3.9 / +0.4 / +0.2 / -1.5 / +7.5%. The engine's own GPU
  profile (2026-11-26) shows why: the whole difference between the two engines is MegaMoE kernel time. Real
  routing is concentrated (the six hottest experts of a layer take 12% of the routes and 48 take 41%, about
  150 "effective" experts of 384), so a launch touches fewer experts than a balanced one, the EP8 kernel is
  already cheap, and halving the experts per GPU saves less than the cross-node cost of a launch at low
  load; see the next section. The three draft launches of a step cost 65-80 us more each at EP16 and gain
  nothing.
- **What the profile fix is worth.** Against the permutation solved from the old profile, on the same nodes
  in the same session, the new one is 1.0 / 1.3 / 1.2 / 2.1 / 3.3 / 3.1% faster per step at EP8 and 0.5 /
  1.0 / 1.7 / 2.5 / 2.8 / 3.1% at EP16. Both gain alike, so EP16 against EP8 stays where it was. At EP8 and
  1-4 requests per GPU this only brings the engine level with no placement file, which the old permutation
  was about 1% behind; from 8 requests per GPU the new permutation is 2-3% faster than none (no-placement
  run of 2026-11-26). Per launch of a target layer (step difference / 40) it saves 3 / 12 / 35 us at EP16
  and 5 / 9 / 42 us at EP8 at 1 / 4 / 16 requests per GPU; the replay's best-case permutation (next section;
  another file, solved from the replayed recording itself) had 10 / 15 / 38 and 0.5 / 8 / 37. One workload:
  the profile and the serving bank are cut from the same corpus at the same prompt length, and the profile
  was recorded at one load level.
- **Copies that take traffic cost time.** The threshold file (0-7 copies per layer at EP16, 3.5 on average;
  0-3 at EP8, 1.0 on average) is 1.7-2.5% slower than the permutation on the same nodes at EP16, and
  0.4-0.7% at EP8, which is no more than twice the spread between repeated runs. Eight copies per layer are
  3.3-5.2% slower at EP16 (1-16 requests per GPU) and 2.1-4.4% at EP8. Copies do keep routes on their own
  GPU (the solver's figures for EP16: 93.7% of the routes leave their GPU with the permutation, 85.2% with
  the threshold file, 80.0% with eight copies). The reason for the cost is taken from the kernel replay of
  the next section, not measured in these engines: a launch's time follows the experts that have rows on a
  GPU, and a copy that receives a row is one more; the tactic table is also keyed by the routed experts,
  not by the slot count. The EP8 replica engines ran with memory fraction 0.97, the others with 0.90; no
  run separates that setting from the copies.
- At EP8 the placement is exact: with a permutation or a replica file every request's token stream equals
  that of EP8 without a file (character-identical text with the 2026-11-26 files; identical token counts
  per decode cycle at 1 and 2 requests per GPU with those of 2026-11-27). At EP16 the text depends on the
  file: one file repeats exactly across engines, node pairs and days, but between two files every request
  diverges within the first decode cycles (acceptance at 1 request per GPU: 3.98, 3.81, 3.86 and 3.82 with
  the four files).
  Likely cause, not traced: a token's experts on the other node are summed there and return as one BF16
  partial sum, so moving experts between nodes regroups the sum. Step time normalizes this; throughput of
  two files at EP16 does not compare.
- Repeatability. The old permutation measured again a day later is within 0.3% of 2026-11-26 at every level
  (EP16 with the same settings; the earlier EP8 run had another workspace setting and another node). The EP16
  permutation row is the second engine start on its node pair; the first gave 23.07 / 25.08 / 28.52 / 34.16
  / 49.41 and none at 32. On the node pair of the replica runs the permutation gave 23.05 / 25.04 / 28.48 /
  34.10 / 49.28 / 81.94 (the last from one wave), at EP8 on the node of the replica runs 20.78 / 24.12 /
  28.48 / 34.07 / 50.17 / 76.27: all within 0.4%. The replica ratios above use these runs.
- At EP16 only 18 of 79 measured waves of 512 requests (32 per GPU) had a window with every request running
  on evenly loaded ranks. That column is the median of the first three such waves: 3 of 13 for the new
  permutation, 3 of 21 for the old one, 3 of 5 and 8 of 21 for the two replica files.
- The no-placement row is of 2026-11-26. Its EP8 run compares with the rows above within about 0.3%. Its
  EP16 run used the default workspace ladder, which costs about 1% at 1-4 requests per GPU and 0.3-0.5% at 8
  and 16, and its value at 32 is not comparable.
- EP8 with 8 replica slots needs `--gpu-memory-utilization 0.97` on 80 GB cards (at 0.90 the cache budget is
  negative); EP16 holds half the expert weights per GPU and fits at 0.90.
- The tuned tactic table against FlashInfer's own choice, EP8, real text (2026-11-26): 0 / 0 / -0.2 / -1.4 /
  +0.3 / -2.5%.

What would move EP16 ahead on real text, in order of size: a cheaper cross-node exchange in the kernel
(halving the 65-80 us per launch is worth about 5% of a step at 4 requests per GPU and 3% at 16), keeping
the draft model's MoE inside a node (about 0.2 ms per step), and one NCCL communicator for all workspaces
instead of one each (their progress threads poll a core apiece; about 1%).

## FlashInfer PR 5374 at `12a7779` (2026-11-30)

The results above ran on FlashInfer PR 5374 at `2756820` plus the internode MXFP4 change. On 2026-11-29 the PR
moved to `12a7779` (merge of main with a new directory layout, a port of the kernel repository's Hopper
changes, one dispatch dedup). The change was moved to that head and both trees were run in one session: the
permutation placement of the table above, each of two EP8 nodes with both trees (one in each order), EP16 with
both trees on one pair.

| Step ms | EP8 (mean of the two nodes) | EP16 | EP16 against EP8 |
| --- | --- | --- | --- |
| `2756820` | 20.82 / 24.13 / 28.49 / 34.12 / 50.19 / 76.29 | 23.05 / 25.05 / 28.51 / 34.21 / 49.38 / 82.11 | +10.7 / +3.8 / +0.1 / +0.2 / -1.6 / +7.6% |
| `12a7779` | 20.85 / 24.11 / 28.37 / 33.74 / 49.82 / 76.14 | 23.04 / 25.03 / 28.45 / 33.93 / 49.65 / 81.90 | +10.5 / +3.8 / +0.3 / +0.5 / -0.3 / +7.6% |
| New against old | +0.2 / -0.1 / -0.4 / -1.1 / -0.7 / -0.2% | -0.1 / -0.1 / -0.2 / -0.8 / +0.6 / -0.3% | |

- **Speed is the same.** A step moves by -1.4% to +0.2% at EP8 (per node) and -0.8% to +0.6% at EP16. EP16
  against EP8 reads as before, except at 16 requests per GPU, where EP16's 1.5% lead becomes a tie. The old
  tree repeats its 2026-11-27 runs within 0.1% at EP8 and 0.4% at EP16.
- **The tuned table still holds.** Kernel benchmark, balanced and power-law routes, two rounds with the trees
  alternating: every tuned and default tactic is within -2.5% to +3.1% of the old head at EP8 and -2.5% to
  +1.4% at EP16. At the new head the tuned entries are still at or ahead of FlashInfer's own choice: at EP8
  1.9% / 3.0% / 4.6% faster at 32 / 64 / 192 rows on balanced routes (1.1% / 1.0% / 6.3% on power-law ones);
  at EP16 4.5% and 3.2% faster at 8 and 16 rows on balanced routes and within 0.3% at the other capacities
  (power-law: within 2.5% either way, one round per tree and order). The table was checked against that
  choice, not searched again. FlashInfer's own choice no longer uses dispatch dedup (EP8 capacities 16, 32
  and 128 change).
- **Outputs are not token-identical between the heads.** A tree repeats itself token for token at 1 and 2
  requests per GPU (above that only part of the requests repeat, on either tree). Old against new, no
  request of an EP8 level emits the same token counts per step, and 1 to 6 per level at EP16. Greedy
  continuations of four prompts share 323 / 75 / 13 / 0 characters with the old tree's (the old tree's own EP8
  and EP16 engines share 406 / 0 / 0 / 0). The texts read normally and FlashInfer's tests against an
  independent reference pass; output quality was not evaluated beyond that.
- **Acceptance length follows the text**, so throughput at low load moves with it: at EP8 the new head
  accepts +5.8 / +12.6 / -2.7 / -0.7 / +1.2 / +2.0% of the old head's tokens per step (8 and 16 requests in the
  first two levels), at EP16 within 1.2%. That is why the comparison is in step time.
- **FC2 activation scales.** The new head picks 64 channels per scale for the draft model (128 experts,
  top-3) where the old one used 128. `TOKENSPEED_HOPPER_MEGA_MOE_FC2_ACT_SCALE_K=128` on the new head (EP8, 1
  and 2 requests per GPU): same greedy texts as without it, step time within 0.1%, acceptance within 0.1%.
  It is not what separates the two heads.
- At 32 requests per GPU and EP16, 5 of 13 measured waves were even on the new tree and 4 of 13 on the old.

## Route imbalance and the cross-node path (2026-11-27)

Real decode launches were recorded inside two EP8 engines (an in-graph ring buffer of the logical top-k
ids, every fourth layer, 1 / 4 / 16 requests per GPU) and replayed in FlashInfer's kernel benchmark
(`benchmarks/bench_moe_ep_sm90_mxfp4_internode.py --route-sets <replay.pt>`, random weights), launches with
filler rows removed. An EP16 launch takes one engine's ranks as ranks 0-7 and the other's as 8-15. Time of
a launch in us at 6 / 24 / 96 rows per GPU:

| Routes | EP8 | EP16 | EP16 minus EP8 |
| --- | --- | --- | --- |
| Balanced | 379 / 443 / 468 | 338 / 349 / 438 | -41 / -94 / -30 |
| Real, permutation from the old profile (with filler rows) | 240 / 377 / 601 | 279 / 361 / 554 | +40 / -17 / -47 |
| Real, permutation solved without filler rows (best case) | 239 / 369 / 564 | 270 / 346 / 516 | +31 / -24 / -48 |
| Real, 8 replicas of the truly hot experts (best case) | 250 / 401 / 597 | 290 / 385 / 572 | +40 / -16 / -26 |

"Best case": solved from the first half of the same recording whose second half is replayed, and the waves
repeat the same prompts. The replay is kinder to EP16 than the engines: for the second row 40 launches
differ by +1.6 / -0.7 / -1.9 ms, the engines' steps by +2.2 / +0.1 / -1.0 ms (old-profile row of the table
above). About 0.2 ms of
the 0.6-0.9 ms are the three draft launches of a step, which the replay does not have. The rest was traced
on 2026-11-30 (last section): the replay's event timing counts about 20 us of host launch time in every EP8
sample and almost none in an EP16 sample, so **the "EP16 minus EP8" column of this table favours EP16 by
about 20 us**. The rows compare placements at one EP size correctly.

- **Imbalance makes ranks wait; it does not add transfer.** Every token row crosses to the other node once,
  whatever its routes (five puts per rank and launch, sizes fixed by the row count). In the stamped replay
  the rows are all fetched by 99 / 98 / 128 us on real routes against 100 / 101 / 114 on balanced ones (the
  14 us at 16 requests per GPU are busier ranks fetching more rows inside the node), and the tail after the
  slowest rank's GEMM (node barrier, reduce, return) is 42 / 50 / 67 against 45 / 48 / 64 us. What grows is
  the spread of the GEMMs: the slowest rank finishes 43 / 40 / 53 us after the median one, against 7 / 8 /
  10, and every rank of both nodes waits for it. At 1 and 4 requests per GPU the slow rank is the one with
  the most active experts (6-7 us each), not the one with the most rows. At 16 every rank's GEMM is also
  slower than on balanced routes (67 us on the median rank), because a hot expert takes several token
  tiles; no placement removes that.
- **EP16 is a little more exposed than EP8.** Per launch the busiest rank holds 1.67 / 1.48 / 1.39 times the
  mean routes at EP16 and 1.47 / 1.32 / 1.26 at EP8 with the permutation from the old profile; 1.47 / 1.26 /
  1.16 and 1.36 / 1.19 / 1.09 with the new permutation (the trace is held out for it; load statistics only,
  not replayed in the kernel); 1.39 / 1.21 / 1.11 and 1.33 / 1.16 / 1.07 with the best-case permutation,
  which against the old file is worth 10 / 15 / 38 us per launch at EP16 and 0.5 / 8 / 37 at EP8: 7-9 us
  more for EP16 at 1 and 4 requests per GPU, nothing more at 16.
- **Weights not read against the cross-node cost.** Below about 100 rows per GPU the launch time grows by
  6-7 us per expert that has at least one row on the busiest GPU (one expert is 18.8 MB of weights, 5.6 us
  at the 3.35 TB/s an H100 is specified for). Real launches touch 21 / 39 / 47 experts on the busiest GPU at
  EP8 and 17 / 23 / 24 at EP16, about 30 / 110 / 160 us less. The cross-node path costs 79 / 85 / about 105
  us (two nodes against the same load per GPU on one node, balanced routes). So in the kernel the saving
  covers a third of the cost at 1 request per GPU and exceeds it at 4 and 16; in the engines it is enough
  only around 16 requests per GPU. Break-even needs 11-16 / 12-17 / 15-21 more active experts per GPU at
  EP8 than at EP16; balanced routing gives 24 from 2 requests per GPU.
- **Replicas do not help this kernel**, even solved for the truly hot experts: every GPU then holds more
  active experts (25 against 20 at 4 requests per GPU and EP16). One policy tested: the same eight experts
  on every rank.

`TOKENSPEED_MOE_ROUTING_SIMULATION=balanced` (through `ROUTING_SIMULATION=balanced SIMULATED_ACCEPT_LEN=4.0`
of `serve_aggregated.sh`) is the balanced run: every expert of a launch receives the same number of rows.
The text is then meaningless, which is why the acceptance is fixed.

Kernel time inside the engine: `realtext/gpu_prof.py` holds a load, records 40 decode steps with the
engine's torch profiler (`/start_profile`), and `realtext/gpu_prof_moe.py` / `gpu_prof_sum.py` summarize the
per-rank traces. `realtext/gpu_prof_steps.py <trace dir> 40` reads every rank's trace of one profile and
gives the step as a timeline: per MegaMoE launch (positions 0-39 the target model's layers, 40-42 the draft
model's) the kernel's duration, the gap to the next launch and the other kernels' time in it, across ranks.

## The same routes with FP8 weights (kernel replay, 2026-11-30)

FlashInfer PR 5374 built and measured its cross-node path with FP8 blockwise weights; the MXFP4 kernel used
here inherits it. To see whether EP16 against EP8 depends on the weight format, the replay above was
repeated with the FP8 x FP8 kernel (`--weights fp8_blockwise` of the same benchmark, PR head `12a7779`).
Routes: the recorded launches through the permutation placement of the results table (the trace is held
out for it), 120 launches per level, the same ones at both EP sizes. Each EP size ran its best tactic of
its scans, which is the same for both (swap-AB tile (256, 16, 128), cluster (1, 2, 1), tail split,
atomic-counter scheduling). The options only a single node can use (dispatch and rank dedup, batched or
rotated pulls, token-back by the dispatch warps) were tried at EP8 on the same routes and none is faster.
MXFP4 ran with the tactics the engines run (EP16: the table of the adapter; EP8: the adapter's table at 24
rows and FlashInfer's own choice at 6 and 96 rows). Two rounds; a cell repeats within 5 us. Duration of the
kernel of a launch in us at 6 / 24 / 96 rows per GPU, slowest rank, taken from the torch profiler
(`--kernel-profile`), the clock of an engine GPU profile:

| Weights | Routes | EP8 | EP16 | EP16 against EP8 |
| --- | --- | --- | --- | --- |
| FP8 blockwise | Real, permutation | 293 / 508 / 663 | 321 / 429 / 542 | +9.8% / -15.7% / -18.1% |
| MXFP4 | Real, permutation | 217 / 344 / 540 | 268 / 342 / 521 | +23.8% / -0.5% / -3.4% |
| FP8 blockwise | Balanced | 543 / 630 / 644 | 430 / 440 / 499 | -20.9% / -30.1% / -22.6% |
| MXFP4 | Balanced | 356 / 417 / 443 | 335 / 345 / 436 | -5.9% / -17.3% / -1.6% |
| MXFP4, target-model launch in the engines' GPU profile | The engines' own real text | 205 / 346 / 540 | 263 / 339 / 529 | +28.1% / -1.9% / -2.0% |

(The first version of this table was event-timed and read +4.5% / -18.1% / -20.0% for FP8 and +13.2% /
-4.9% / -9.1% for MXFP4; see the last section for why that favoured EP16.)

- **With FP8 weights EP16 is ahead from 4 requests per GPU on real routes** (16% and 18% per launch at 4 and
  16), and still 10% behind at 1. An FP8 expert is 35.4 MB against 18.8 MB, so an expert with rows costs
  more, and EP8 holds more of them per GPU (16 / 34 / 45 on average against 12 / 20 / 23): from MXFP4 to FP8
  a launch grows by 76 / 164 / 123 us at EP8 and by 53 / 87 / 21 us at EP16. The cross-node cost is the
  same. It is the account of "weights not read against the cross-node cost" above with twice the weights.
- **A rough split of a launch** (least squares over the 12 cells of a weight format: two route kinds, three
  load levels, two EP sizes; errors up to 40-69 us): MXFP4 is 149 us + 4.7 us per expert with rows on the
  GPU + 1.4 us per row + 65 us across nodes; FP8 is 163 + 9.4 + 0.7 + 51. On real routes EP16 has 3.7 /
  12.8 / 21.6 fewer experts with rows per GPU, which saves 18 / 60 / 101 us with MXFP4, level with the
  cross-node cost, and 35 / 120 / 203 us with FP8.
- **Kernel level only.** The checkpoint stores FP4 experts. As FP8 they would take about 30 GiB more per GPU
  at EP8, where the MXFP4 engine has 19 GiB left after loading both models (before workspaces and the KV
  cache), so one node cannot hold them; EP16 can (about 15 GiB more, where 34 GiB are left).
- **Estimated, not measured:** with the 40 target-model launches of a step at the FP8 kernel's times, the
  EP8 / EP16 steps of the 2026-11-30 table would be 23.9 / 25.2 ms (+5.3%), 35.0 / 31.9 ms (-8.7%) and
  54.7 / 50.5 ms (-7.7%). For MXFP4 the replayed kernel and the kernel inside the engines now agree (next
  section); that the FP8 kernel behaves the same inside an engine is assumed.
- **FP8 is not the faster choice.** FP8 at EP16 against MXFP4 at EP8 is +48% / +25% / +1% per launch.
- FlashInfer's own FP8 choice on 78 SMs: at EP16 the 128-row capacity (native M64N256, cluster 2x2) runs
  1282 us against 542; elsewhere it is 1% to 10% behind the scanned tactic.
- Not measured: per-tensor FP8, placements with replicas, other load levels, the draft model's shape, an
  engine.

## Where the engines and the replay differ (2026-11-30)

The replay used to say EP16 is 20 to 48 us per launch better against EP8 than the engines' steps do. A GPU
profile of the engines (`realtext/gpu_prof.py`, every rank's trace, 40 steps, EP16 once and EP8 on each
node, this placement) and the replay with the kernel timed alone account for it. EP16 minus EP8 per step in
ms at 1 / 4 / 16 requests per GPU: step +2.55 / -0.04 / -0.27; the 40 target-model launches +2.31 / -0.26 /
-0.43; the three draft-model launches +0.21 / +0.20 / +0.22 (68-74 us each); everything between the
launches +0.03 / +0.03 / -0.05. Engine minus replay, in us per launch (step difference over 40):

| Source | 1 | 4 | 16 requests per GPU |
| --- | --- | --- | --- |
| Host launch time inside the replay's EP8 sample | +20 | +16 | +19 |
| The replay ran EP8 on the 2026-11-27 tactic file | 0 | 0 | +15 |
| Kernel-benchmark environment against the engines' | 0 | +1 | +8 |
| The three draft-model launches (not in the replay) | +5 | +5 | +6 |
| Everything between the launches | +1 | +1 | -1 |
| The replay's layers against all 40 | -2 | -3 | -1 |
| Not explained | +8 | -3 | +1 |
| Sum | +33 | +17 | +46 |

- **Host time.** The benchmark times a launch between two device events. That sample is longer than the
  kernel the profiler sees in the same run by 26-28 us at EP8 and by 7-8 us at EP16 (FP8: 24-25 and 7-8);
  with other device work queued before the launch both are 7-8 us. An engine replays a CUDA graph and has
  no such time. So every EP16-against-EP8 comparison made with the event timing of this benchmark (and of
  the earlier `bench_mxfp4_v*.py`) favours EP16 by about 20 us; comparisons of tactics at one EP size are
  not affected. Why the EP16 sample hides it is an inference: the cross-node rendezvous before the launch
  still runs on the device while the host queues the kernel.
- **EP8 tactic.** At 96 rows the replay's EP8 file held the default of 2026-11-27 (dispatch dedup); the
  engines on the new FlashInfer head run FlashInfer's current choice there, which is 15-20 us faster.
- **Ruled out:** ranks waiting for a late rank (the work between two launches differs by 6-11 us across
  ranks at either EP size); an idle transport or cold caches (with other work queued before the launch the
  EP16 kernel changes by -4 to +3 us, the EP8 kernel gets 6-9 us slower); the layer mix.
- Replay with the kernel alone, in the engines' environment, against the engines at the replay's layers:
  EP8 216 / 344 / 534 against 204 / 343 / 541 us, EP16 268 / 343 / 523 against 264 / 340 / 531. The 12 us at
  one request per GPU at EP8 are not explained.
- One profile per EP size and level; these figures were not checked by an independent reader.
