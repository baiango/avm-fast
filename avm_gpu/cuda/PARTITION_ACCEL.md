# Speeding up partition / mode evaluation (measured)

Target: 12.5 s of `pick_sb_modes` per 10 frames (640x360, cpu-used 8, encode
18.6 s, md5 92d2683b) -> 3 s.

## Where the time is (`AV2_RD_PROF=1`)

```
pick_sb_modes                    12540.6 ms  100%   777,262 mode trials, 15,535 blocks
  inter mode RD                   8153.5 ms   65%
    evaluate_inter_predictor      4311.1 ms   34%   62,566 trials
      av2_enc_build_inter_predictor 3123.6 ms 24.9% 297,227 calls (10.5 us avg; 46 us @128x128)
      motion_mode_rd              2390.6 ms   19%
      av2_txfm_search             1446.9 ms   11.5%
      process_compound_inter_mode  908.3 ms    7.2%
  intra mode RD                   4370.7 ms   35%
    intra sby                     2618.6 ms   21%
    intra-in-inter                1106.9 ms    8.8%
    intra sbuv                     762.2 ms    6.1%
  model_rd_sb_fn (RD estimate)     115.3 ms    0.9%   <- nothing to win
128x128 blocks alone: 3.58 s for 294 picks (68.7 trials/pick, 182 us/trial)
```
Compute-bound: ~62 Gop/s in the convolve, ~12 GB/s of traffic (15-30x under the
box's memory ceiling).

## Routes tested and their measured outcomes

1. **Speed-feature pruning** - dead. The good-mode speed table has no branch
   above `speed >= 6`: cpu-used 7/8/9 produce byte-identical, equally fast
   encodes (12,991 ms partition for both 8 and 9), and 10+ is rejected by the
   option parser. An `AV2_FAST_RD` overlay of `part/intra/inter/tx` groups from
   a higher speed is therefore an exact no-op (0.00% BD-rate, 0% time).
   Best tree-level knob: `--min-partition-size=32`, ~11% faster, and it aborts
   ("same superblock recoded twice") at QP 27.
2. **Exact memoisation of repeated trials** - impossible. The 6,876 "duplicate"
   inter trials are the warm-start re-run (whole block re-searched against
   `best_rd.rdcost` after the `warmstart_bound` pass fails). Their results differ
   in 67% of pairs; a key that includes the mutable `PredictorSearchState`
   yields zero hits.
3. **GPU** - excluded at this granularity. A batched inter predictor is
   bit-exact (603/603 tuples, 13 classes) and costs 1.1 us/trial of kernel time
   vs 4.23 us for the CPU convolve, but: per-call dispatch is 46 us; batched with
   residency + result download it is 7.4 us/trial (break-even N~13), pageable
   it is 14.9 us/trial (no break-even). Worst, there is no batch to form: RD
   keeps ~1.2 candidates per block, and an SSE shortlist of K=4 captures the
   full-RD winner 100% of the time while pruning nothing.
4. **Threading (SVT-AV1's segment model, already in this tree)** - the only
   route that reaches 3 s. 5-QP matched-PSNR rate deltas vs single-thread:

```
config                          encode   partition (derived)   rate @ matched PSNR
single-thread                   18.60 s  12.5 s                baseline
--threads=16 --row-mt           14.2 s    ~8.1 s                -3.7%  (-12.8..+6.7)
+ --tile-columns=1 (32 thr)     10.8 s    ~4.7 s                +9.9%  (-1.7..+32.3)
+ --tile-columns=2               9.98 s   ~3.9 s               +10.5%  (0.0..+29.9)
+ --tile-columns=3               9.22 s   ~3.1 s               +19.9%  (+9.8..+41.0)
```
Conclusion: 3 s is reachable by configuration at ~20% rate on this clip (17.7
kbps, 10 frames - the worst case for tile overhead); inside a 10% budget the
best point is `--tile-columns=1` (~4.7 s) and `--row-mt` alone (~8.1 s) is
essentially free. The spreads are wide because this clip's rate control gives
non-monotonic R-D points at 10 frames; a longer clip would tighten them, and
tile overhead should shrink sharply at 1080p and above.
