# AV2_GPU_QUEUE_DEFER_SB — superblock-level deferral (the remaining lever)

M2's speed bar (GPU faster than CPU on the encoder's own work) is not met. This
file is the measured design for the one remaining change, so the next session
can start implementing instead of re-deriving it.

## Why it is the only lever

Everything below is measured on the RTX 3080, 640x360, 10 frames, cpu-used 8:

| quantity | value |
|---|---|
| pristine encode | 18.4–18.9 s |
| queue, memo + DEFER | 25.08 s, 73,505 dispatches, 75,200 searches |
| queue, plain | ~35.6 s |
| searches per dispatch | 1.02 |
| round trip per dispatch | ~62 us (the completion spin is 3.6–4.5 s of the gap) |
| kernel cost per search | 36–50 ns at queue width 1024 (gate) |
| pre[1] pooling | 1.7% of searches, 35 of 73,540 dispatches saved |
| tile speculation (earlier attempts) | 1.7–7.6% hits — the mv window is `ref_mv`-derived and part of the exact key, so guessing it can only miss |
| **batch ceiling** (`AV2_GPU_QUEUE_BATCH_STATS=1`) | **2,234 superblocks, 386,394 searches, mean 173.0, max 14,128; 1,223 SBs >= 64, 717 SBs >= 100 |

The ceiling says the searches exist in batches of ~173 per superblock; the RD
loop merely issues them one at a time. At ~2,200 dispatches (386,394 / 173) and
the gate's ~25 us, dispatch latency becomes ~0.06 s instead of ~4.5 s, against
~0.8 s of CPU work for the same population — the first configuration that can
beat pristine.

## Correction (measured against the code, before implementing)

The ceiling above counts searches **summed over the blocks of a superblock**. It
is *not* a batch available at one call site, and the earlier premise "their
block/start mv/ref mv/window/ladder are known when the block is reached" is only
true for the **first** search of each (block, reference):

- `av2_single_motion_search()` (`motion_search_facade.c:170-237`) builds its
  candidate list `cand[m].fmv` *before* the search loop, so one call knows
  several starts - but that path is never entered on these clips (its call
  counter stays zero).
- The hot path, `av2_simple_motion_search*()`, issues exactly one full-pel search
  per (block, reference); its start is `av2_get_ref_mv(x, ref_idx)` for that
  reference only.
- `full_pixel_diamond()`'s second call uses `step_param + n`, where `n` is the
  first call's result - sequential by construction.

So at any given call site the batch is 1 search (or 2 with `pre[1]` compound,
which is the 1.7% measured). Reaching ~173 per dispatch therefore requires
evaluating **several blocks' searches before any of them is consumed** - i.e.
running the partition search's sibling nodes' full-pel searches first and
choosing afterwards. That is a larger change than this file first assumed: the
RD loop would evaluate candidates without pruning *and* keep the original
comparison order, so the stream stays identical, but the work doubles or worse
for the nodes pruning would have skipped.

## Measured: widening the span margin makes it slower, not better

`gpu_queue_geometry()` anchored its span 256 rows / 32 columns above the block,
which declined 122 of 125 blocks at the only multi-reference site. Widening the
column margin to the frame border (288) prices them - and is a loss:

```
10 frames, cpu-used 8, DEFER_SB on
margin 32   (122/125 declined)   24.8-28.8 s   73.5k dispatches   ~62 us  0 answers used
margin 288  (0 declined)         36.5 s       106,744 dispatches  145 us  0 answers used
```

Every search the wider window converts from the CPU mirror (~2 us) into a GPU
dispatch (~145 us with the larger span) costs time, and `answers used` stays 0
because the compound step runs `av2_refining_search_8p_c()`, which never enters
`diamond_search_sad()`. So the declines were protecting the encode, and the
margin stays at 32.

## Measured floor: the CPU search is 1.56 s, one dispatch is 46 us

`AV2_GPU_QUEUE_PROF=1` (10 frames, cpu-used 8): the CPU full-pel search costs
386,718 calls / 1,561.1 ms / 4.04 us per call. The queue prices the same
population in 73,486 dispatches at 46.0 us of wait each (3.38 s) plus 19.9 us of
host work (1.46 s) plus ~0.43 s of caller-side key work: ~4.9 s. Zero host work
and the gate's 25 us round trip would still be 1.84 s > 1.56 s. Break-even needs
<= 21 us per dispatch or <= 34,000 dispatches (>= 2.2 unique searches each), and
the largest batch measured anywhere in this encoder is 2.86 unique searches
(first pass; TPL's 7 are already memo hits). The completion wait also does not
depend on the polling: a driver fence instead of the spin measures identically.

## Measured: a block's DRL candidate set, prefetched at RD entry - inert

The one place a block's searches are all known at once is
`set_params_rd_pick_inter_mode()` (`av2/encoder/rdopt.c:9604`): every inter
reference's `ref_mv_stack` and plane are filled before the mode loop runs. A
prefetch there - one dispatch per block, one search per (reference, DRL index),
built through the very builder `av2_single_motion_search()` now uses, so the keys
match by construction - is exact (0 mismatches, md5 `92d2683b`) and does hit
(402 of 5,340 answers used, deeper ladder steps included), but it does not pay:

```
10 frames, cpu-used 8
  queue+memo            73,504 dispatches   3,378.5 ms wait   23.2 s
  queue+memo+prefetch   73,299 dispatches   3,380.0 ms wait   23.3 s   (-0.28%)
  prefetch              173 blocks, 5,340 searches (30.9 per dispatch),
                        402 answers used, 4,755 declined at the geometry's
                        column test (mcomp.c:2128), where this seam's window
                        starts further left than the span margin
```

Two reasons, both structural:

- RD pruning reads only ~2.3 of the ~17.4 (reference, DRL) searches a block
  offers, so a 30-search batch replaces ~2.3 dispatches at best.
- Removing the geometry wall (span margin 32 -> 288) prices every block and
  raises the batch's hit count to 11,131 of 148,271 - and still only cuts
  dispatches 106,650 -> 103,130 (-3.3%) while the wider span costs 30.6 -> 31.4 s,
  which is the margin loss DEFER.md already measured.

So the batch an encoder that prunes cannot exceed is small, and batching cannot
carry M2.

## Design

1. **Flag** `AV2_GPU_QUEUE_DEFER_SB=1`, default off. The default path must stay
   byte-identical (`md5 92d2683b`) at all times.
2. **Capture** (in `av2_rd_pick_inter_mode_sb`, `av2/encoder/rdopt.c:9445`, and
   the surrounding partition loop): for each block the RD loop is about to
   search, record the queue inputs — dense source block, start mv, ref mv
   (`mv_cost_params.full_ref_mv`), window (`mv_limits`), ladder (site table +
   per-step counts + `radius`) — into a per-superblock buffer. All of these are
   known at the moment the block is reached.
3. **Flush** once per 128x128 superblock (or when the buffer fills): one
   `avm_gpu_hook_search_queue()` call using the landed plane tables, per-search
   `plane_idx`, per-plane strides and `ref_spans`.
4. **Consume** through the existing exact memo: key = (src block, bsize, start
   mv, ref mv, window, ladder, plane, content signature). `diamond_search_sad`
   already looks the table up first; nothing in its control flow changes.
5. **Rollback** is free: an answer the RD pruning never consumes is simply never
   read. No encoder state changes from a speculative search.

## Verification checklist

- [ ] `AV2_GPU_QUEUE_CHECK=1` → 0 mismatches with `priced > 0` and 0 declined
- [ ] `ctest -R avm_gpu_cuda_` → 13/13
- [ ] 10 frames: md5 `92d2683b` for pristine, queue and queue+DEFER_SB
- [ ] report dispatch count and time; target ~2,200 dispatches
- [ ] `AV2_GPU_QUEUE_BATCH_STATS=1` distribution for context

## First step, measured: the two-plane prefetch cannot carry it

`AV2_GPU_QUEUE_DEFER_SB=1` (`avm_gpu_queue_prefetch_refs()` in `mcomp.c`, called
once per block from `av2_joint_motion_search()`) prices the block's full-pel
diamond for both materialised reference planes in one dispatch and leaves both
answers in the exact memo. Measured, 640x360 x10, cpu-used 8, memo on, md5
`92d2683b` both ways, two runs each:

```
queue + memo             73,484 / 73,502 dispatches   24.9 / 24.8 s
queue + memo + DEFER_SB  73,513 / 73,509 dispatches   24.5 / 24.8 s
  defer_sb: 3 blocks, 6 planes priced, 0 answers used, declines: geom0 122
```

That site is the only one in the encoder with both reference planes materialised
for a block, and it cannot form a batch:

- 122 of its 125 blocks decline the geometry the queue's own path uses - the
  block's column window starts further left than the span's 32-sample margin -
  so nothing can be priced for them;
- the other 3 price two answers that no search reads: the compound search there
  is `av2_refining_search_8p_c()`, an 8-point refinement that never enters
  `diamond_search_sad()` and therefore never consults the memo.

So the flag cost 3 dispatches and saved none: the step that pays is the one in
"Design" above - searches held in flight across blocks - not a second plane at a
call site.

## What is already landed for it (verified)

- `avm_gpu_cuda_diamond_multi`: plane pointer table + per-search `plane_idx` + per-plane strides (`f8b4ad26b5`)
- 16-slot resident planes with invalidate-on-key-change (`3a1fb1f376`)
- per-search plane pointers in the queue API (`14c4ad8004`)
- `AV2_GPU_QUEUE_DEFER` two-plane pooling (`a9c52a464c`)
- exact memo (`AV2_GPU_QUEUE_MEMO=1`, 71% hit rate), decline-reason counters, `priced > 0` guard
- RD term and downsampled SAD replicated in the kernel; CPU mirror in `gpu_sad_ladder()`

## The TPL block's batch: 7 independent searches, exact, dispatch-neutral

The probe priced the queue's population by site (`diamond_search_sad` call site,
640x360 x10): TPL 174,391 calls (24,973 of 73,482 dispatches), first pass 72,693
(42,388), partition RD 43,377 and intrabc 93,028 (the two never or rarely
priceable). Those two sites are the ones that could batch.

**Independence, measured** (`tpl_model.c`, `mode_estimation()`): a TPL block's
searches are indexed by `(rf_idx, idx)` over `INTER_REFS_PER_FRAME` references
and up to `refmv_count` centre mvs each. Every input of every one of them -
source block, reference plane, centre mv (which is also the reference mv), mv
window, ladder - is decided before any of them runs; only the neighbour
statistics that seed the centres belong to earlier blocks. On the clip, all
8,280 blocks issue exactly **7** searches (21.06 diamond calls), and 8,279 of
the 8,280 blocks pass the queue's own geometry.

| site | searches/block | diamond/block | dispatches (memo on) |
|---|---|---|---|
| TPL (`tpl_model.c`) | 7 on 8,279 of 8,280 blocks | 21.06 | 24,973 of 73,482 |
| first pass (`firstpass.c`) | 2.86 (1:23 2:1,081 3:7,175) | 8.78 | 42,388 of 73,482 |

So TPL batches without speculation; the first pass cannot - its block's searches
are predicated on `best_ref_mv`, the golden and the alt frame, and the clip never
forms more than 3 in one block.

**What was built** (`AV2_GPU_QUEUE_TPL=1`, default off). `mode_estimation()` is
split into a gather phase (every reference's centre mvs, pruning and refmv
count, stored) and its search phase, which is unchanged; between them
`tpl_queue_block()` builds each search's exact `FULLPEL_MOTION_SEARCH_PARAMS`
from the same `fullpel_setup()` the search itself uses and calls
`avm_gpu_queue_prefetch_block()`. That prices the block's searches - including
the ladder each one may walk (`step_param + n`, same start mv and window) - in
one `avm_gpu_hook_search_queue()` call and leaves the answers in the exact memo;
the caller then runs its searches in the original order and comparison, so an
unused answer is never read. The queue needed two per-search fields first:
the reference mv (`mvsad_err_cost()` is relative to it, and a block's searches
each have their own) and the ladder depth (`diamond_search_sad()` is entered at
a step_param, so each search walks its own number of steps).

**Measured** (640x360 x10, cpu-used 8, RTX 3080, all md5 `92d2683b`):

```
pristine                            18.71 s
queue + memo                        24.09 s   73,486 dispatches   45.9 us   71.0% hits
queue + memo + QUEUE_TPL            24.01 s   69,615 dispatches   44.8 us   75.8% hits
  queue tpl: 8,280 blocks, 289,800 searches (35.00 per dispatch), 0 declined
check mode, 4 frames, 1 thread      0 mismatches, 26,923 priced, 0 declined
```

Exact, and it removes 3,871 dispatches (5.3%) - and it does not move the clock:
four interleaved A/B pairs sit within +-0.2 s of each other both ways. The
mechanism is right and the population is not: 179,795 of the 253,281 lookups are
already memo hits, so of the 57,960 prefetched first calls only ~8,300 replace a
dispatch, and the 8,280 batch dispatches that do cost 44.8 us against 45.9 us for
a single-search dispatch. A dispatch at this span size is fixed cost, so a 5%
cut in dispatches cannot pay for the batch that achieves it. What is left is the
first pass (42,388 dispatches, 2.86 searches per block) and the RD loop, and
neither offers 4 independent searches per block.

## M2 as redefined: a search the GPU can reproduce, with a quality gate

Criterion changed (user): the GPU no longer has to match the original CPU search.
It has to match a MODIFIED CPU search bit-for-bit, and that search's rate may not
be more than 10% worse than pristine. All numbers below are 640x360, 10 frames,
cpu-used 8, QP 27/32/37 for the quality column; pristine is 18.0-18.7 s,
md5 92d2683b, search cost 1.56 s.

| design | flag | quality | search cost | verdict |
|---|---|---|---|---|
| batched field only, raw SAD | FIELD_SEARCH | +16.7% | 0.72 s field | fails gate |
| field candidates + start, by cost | + K sweep | +14.9% (K 8/16/32 identical) | 0.72 s | fails gate |
| field as diamond start, full ladder | FIELD_STEPS=0 | +13.6% | 0.72 + 0.9 s | fails gate |
| dual basin (baseline tail always) | FIELD_SEARCH | +7.8% | 1.50 + 0.72 s | passes |
| dual basin, margin 20% | 09f10fe419 | -0.44% | 1.50 + 0.73 s | passes |
| batched dual tails (md5-identical) | FIELD_BATCH | -0.44% | 1.59 + 0.73 s | passes, tails -12% |
| GPU field fill, exact | 94b174b528 | -0.44% | 0.66 s GPU (parity) | exact, not faster |
| row-above predictor, full tails | dbd591e886 | **-1.98%** | 1.82 + 0.78 s | passes, batch 8.0 |
| field only, row predictor (no tails) | FIELD_ONLY | +15.9% | 0.98 s + 0.73 fallback | fails gate |
| row predictor, 2-rung tails | FIELD_STEPS=2 | +13.2% | 1.46 + 0.87 s | fails gate |
| row predictor, 3-rung tails | FIELD_STEPS=3 | +16.0% | 1.60 + 0.85 s | fails gate |

What the measurements establish:

- The tails (predictor-relative ladder) carry ~18 BD-rate points: no field
  candidate set replaces them, and shortening them to 2-3 rungs costs ~15
  points. They are RD-dependent by construction, so they cannot be batched
  ahead of RD (17 candidates would be run to serve ~2.3).
- The row-above predictor is the one batching structure the dependency graph
  allows (mean batch 8.0 default, 16.4 at the QPs) and it IMPROVES rate
  (-1.98% vs -0.44%), but the searches still arrive one at a time, so nothing
  is dispatched together yet.
- The GPU field is bit-exact with its CPU reference (80,655 entries, 0
  mismatches, identical md5 at four settings) but at parity in time (660-740 ms
  vs 637 ms), and four kernel strategies were measured and rejected: warp per
  block, one thread per candidate, 16-bit vectorised loads (misaligned by
  candidate parity), shared-memory tiling (populated by 4x4/4x8 grids whose
  halo makes the tile useless: 1.26x traffic reduction overall).

So the only quality-qualified design costs 2.60 s of search against pristine's
1.56 s, and even with a free field it is 1.82 s. Being both faster than pristine
and inside the gate needs the design that drops the baseline tail (field-seeded
single tail: +13.6% BD-rate, 1.0-1.3 s with the GPU field) to gain ~3 rate points,
i.e. a stronger field (finer level-1 grid, or cost-ranked candidates spanning
more of the window), paid for in field time.
