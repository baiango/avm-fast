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