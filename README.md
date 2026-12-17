# avm-fast

This is a speed-oriented fork of the AVM reference encoder.

**What it is.** Upstream AVM, unmodified in behaviour, plus measured encoder-speed
work. The goal is fewer seconds per encode at equal quality, not a different
bitstream unless a change pays for itself in rate.

**Branch layout.**

| branch | contents |
|---|---|
| `cpu` (current) | upstream AVM at `1cfda4fa48`, plus CPU-side speed work |
| `vulkan` (tag `gpu-port-end`) | the completed GPU port and every GPU measurement, parked |

**What already measured out, so nobody repeats it.**

- A discrete GPU does not speed this encoder up. Batched prediction is 1.6x
  faster than the CPU at 1080p but is ~1% of that encode; at 640x360 the GPU is
  slower per tuple than the CPU's SIMD convolve. Full measurements are in
  `avm_gpu/cuda/README.md` on the `vulkan` branch.
- Speed tables saturate: cpu-used 7-9 are byte-identical to 6 here.
- **Encoding is multi-threaded by default, and the thread count does not
  change the bitstream.** Threads = `min(cores-1, 8)`, row-MT on, one tile.
  Row-MT is part of the coding path (it averages the above/left CDFs at
  superblock-row starts), so `-t 1` runs that same path with one worker and
  `-t 1` / `-t 2` / `-t 4` / `-t 8` produce byte-identical output. Tile columns
  are no longer derived from the thread count: they are used only when
  `--tile-columns=N` is given, and the old resolution-scaled layout is opt-in
  with `AV2_AUTO_TILES=1`. Measured cost of the default: **+0.38 % BD-rate**
  (median over three 1080p clips, QP 190/210/230) for ~1.5x wall-clock over the
  true serial path (`--row-mt=0`). Details and per-frame timings under
  *Defaults*.

**Defaults.** `avmenc` runs multi-threaded unless told otherwise: `max_threads`
defaults to `min(cores-1, 8)`, row-MT is on, and the frame is encoded as a
single tile. An explicit `--threads=N`, `--tile-columns=N` or `--row-mt=0`
overrides. `--tile-columns=0` means exactly one tile; `--tile-columns=N` tiles
the frame and thread-MT then codes the tiles in parallel (tile boundaries are
bit-exact across thread counts, but tiling itself costs rate at high QP).

Tile layout used to be a function of `max_threads` (2 tiles below 1080p, 8 at
1080p+), which made `-t 8 --tile-columns=0` silently encode 8 tiles while `-t 1`
used one: **+8.5 % bits** at QP 190 on 1080p. It is now independent of the
thread count. 1080p, 32 frames, QP 190, cpu-used 8:

| configuration | wall (16 frames) | speed | BD-rate vs true serial |
|---|---|---|---|
| `-t 1 --tile-columns=0 --row-mt=0` (true serial) | 61.9 s | 1.0x | 0 |
| `-t 8 --tile-columns=0` (new default: 1 tile + row-MT) | 33.3 s | 1.86x | **+0.38 %** median |
| `-t 8 --tile-columns=0 --row-mt=0` (exact) | 52.5 s | 1.18x | **0.000 %** |
| `-t 8 --tile-columns=0 AV2_AUTO_TILES=1` (old default: 8 tiles) | 21.2 s | 2.92x | ~**+8.5 %** at QP 190 |

**Tools switched off by default.** Every search-heavy tool was disabled one at
a time at QP 210 on detailed 1080p (34.5 dB) and the candidates were gated on
BD-rate at QP 190/210/230:

| tool off | speed | verdict |
|---|---|---|
| `--enable-cwp=0` | 1.22x | **free** |
| `--enable-bawp=0` | 1.20x | **free** |
| `--enable-opfl-refine=0` | 1.16x | **free** |
| the three together | **1.09x wall / 8 % less CPU** | **free** |
| `--enable-restoration=0` | 1.25x | +1.8 % BD-rate - kept on |
| `--enable-cdef=0`, `--enable-gdf=0`, `--enable-ccso=0`, `--enable-cctx=0`, `--enable-mv-traj=0` | 0.99-1.20x | neutral or negative |
| `--enable-tip=0`, `--enable-ref-frame-mvs=0` | 1.35x | -55 % rate: load-bearing, never disable |

CWP, BAWP and OPFL-refine are now off by default. Measured BD-rate with the
layout held fixed, QP 190/210/230, four sources (three photo stills with motion
plus one real video scene): **-0.167 / -0.422 / -0.114 / -0.143 %** - i.e. no
measurable cost, and slightly better on all four. Passing `--enable-cwp=1`
(etc.) restores them; the defaults live in `default_extra_cfg` because the
app-level config fields are not authoritative.

The BD-rate column is QP 190/210/230 on `lh1080_{a,b,c}` (`--limit=32`), per
clip: +0.95 % / +0.22 % / +0.38 %. Row-MT's CDF average at superblock-row
starts is the whole delta; it is a property of row-MT, not of the thread count
(`-t 1` and `-t 8` use the same path). The auto-tile layout is still available
for the ~2.4x mode, but it is no longer the default because of its high-QP cost.

The loop-filter pool (`AV2_LFMT`, below) runs while row-MT is active, using
`cores-2` workers; it is bit-identical (`AV2_LFMT=0/2/4/8` at 720p `7f326ba2`
and 1080p `840c1232`). With `--row-mt=0` it is the only parallel stage, which is
why that mode is ~1.16x rather than ~1.5x.

To reproduce the old byte-identical output exactly (verified, `3604862a`):

```
avmenc --good --cpu-used=8 -t 1 --tile-columns=0 --row-mt=0 ...
```

`-t 1 --tile-columns=0 --row-mt=0` and `-t 8` with the same tile/row-MT flags
produce the same md5 at every thread count. `AV2_ROWMT_SF=1` restores the old
thread-gated speed features (which made row-MT search differently);
`AV2_ROWMT_CANON=0` keeps row-MT off at one thread (the old `-t 1` output).

**Where the time goes** (1080p, 3 frames, cpu-used 8, single thread, 57 s):

```
av2_rd_pick_intra_mode_sb   36.3 s   98.5% of partition time (155,671 picks @ 233 us)
av2_rd_pick_inter_mode_sb    0.5 s    1.3%
loop restoration search      3.6 s
```

Intra mode RD turned out to be a dead end on this clip: the model-RD loop is 2 %
of the encode and the whole intra search ~6 % (see the saturation section), so
the lever is the serial loop-filter searches, not intra.

**Measured wins so far.** Headline at a delivery operating point: 720p video
(`p720_b`), **QP 235 = 30 dB**, 16 frames, three interleaved pairs.

| | wall | CPU | cores |
|---|---|---|---|
| unmodified AVM | 123.3 s | 116.7 s | 0.95 |
| this branch | **18.6 s** | **32.0 s** | **1.72** |
| | **6.64x** | **3.65x less** | |

And it is rate-neutral at that point: **BD-rate -0.109 % median, worst +0.394 %**
against pristine AVM (QP 235/245/255 on three 720p clips, per clip +0.394 /
-0.109 / -0.721 %).

Where the speed comes from, each measured separately:

| change | speed | BD-rate |
|---|---|---|
| kernels (CRC-32C, NEON transforms/convolve/GDF/WienerNS/2D-sr) | ~1.9x less CPU | 0 (bit-identical) |
| row-MT, 1 tile, all thread counts | 1.86x | ~+1 % at 720p |
| CWP + BAWP + OPFL-refine off | 1.09x | free |
| refineMV off + reduced tx-type set | 1.27x | +0.18 % median |
| `--tile-columns=3` (not default) | 2.92x | ~+8.5 % at QP 190 |

Earlier tables in this file quote an older 4-frame 720p benchmark and, in a few
places, a 2.79x figure measured with 8-tile tiling whose rate cost was
mis-attributed to threading (+8.5 % at QP 190, not +0.13 %). The numbers above
supersede them. Per-change contributions:

| commit | change | isolated gain | bitstream |
|---|---|---|---|
| `24a15372e4` | hardware CRC-32C in the transform-search cache (`__crc32cd`) - was a bit-by-bit software CRC costing 7.8 % of the encode | ~20 % | identical |
| `baf42e6ae2` | NEON directional intra prediction (IDIF z1/z2/z3, 5.5-5.7x in the kernel; 240,300 call exactness test, 0 mismatched pixels) | 5.4-5.6 % | identical |
| `3dd47e0366` | CCSO search: fold `edge_clf` 1 into 0, one finest-band BO histogram; 462 -> 113 picture traversals per plane-frame, 194 -> 55 ms of class work | 12.6 % | identical |
| `609257045d` | NEON symmetric nonsep convolve (11.2x in the kernel) and fp quantise (1.5x); 6,828,570 exactness checks, 0 mismatches | 11-17 % (user time) | identical |
| `1c6ddf7400` | hardware CRC-32C in the RD hash (4.8-6.2x) + NEON skip-SAD, all 29 sizes (1.3-3.1x); 2,407 + 32,776 exactness comparisons, 0 mismatches | 3.1-3.2 % (median) | identical |
| `b28d450778` | CCSO parameter search: per-FU SSD computed from class sums instead of 896 full-plane filter passes per plane-frame; 304 -> 74 ms/plane-frame | 27.2 % (user) | identical |
| `815b8b68f0` `2ed1a504db` `17ab2a3e07` `af547ca7f4` | loop-filter mode threading (`AV2_LFMT`): per-RU WienerNS statistics + frame-filter cost, CCSO class derivation, GDF block cost, CDEF per-filter-block MSE | 20 % wall (8.38 -> 6.70 s), 1.00 -> 1.40 cores | identical at 0/2/4/8 threads |
| `d10eae7626` `f8bd9cce22` `b01e721cfd` | NEON for the three forward-transform kernels that had none on arm64: DCT-32 (2.3-2.5x), cross-chroma rotation (1.74-1.78x), TCQ neighbour diagonal (8.8-9.4x); 4.80M + 32k + 21.6k `memcmp` comparisons, 0 mismatches | 3.3-3.6 % wall | identical |
| `8ef11d00e7` | NEON highbd 2D-sr for `w % 8 == 4`: every 20x20 padded motion-refinement window (16+2+2 border) fell back to C - 3.47M calls per 32-frame 1080p encode, 1.5 % of CPU. Kernel 9.46x; 2.38M exactness calls / 1.46G elements, 0 mismatches | 3.3-4.1 % wall (median 3.45 %, every pair) | identical |
| `46b2144ca8` | NEON `gdf_inference_unit` (was scalar C; rtcd had an AVX2 specialisation only): 8 pixels/iteration, per-class weights gathered with `vqtbl2q_u8`, int16 accumulate via `vmlal_s16`; 4.5-7.2x in the kernel | median 1.057x (agent), 1.13x in a clean A/B over GDF+cache | identical |
| `008f969708` | reuse the VQ shell-cost table when `nmv_context` is unchanged - it was rebuilt on 98.3 % of calls for an identical input; cache keyed by a full context copy, per precision, and validated against forced-invalidation configs | 2.2-2.5 % (agent), included above | identical |
| `d391a7233e` | NEON 16-point forward DCT-II (1.23-1.50x in the kernel; 3.01M calls / 1.10G elements, 0 mismatches) | end-to-end inside noise (0.6 % share) | identical |
| `7cf37be8a8` | `get_uv_mode_cost()` took `const ModeCosts` **by value** (19,628 bytes) inside the UV mode loop: 525 MB of `memcpy` per 4-frame encode, now passed by pointer | inside noise; the calls are gone from the profile | identical |
| `2446e13e8f` | inter: `ref_mv_idx_to_search` ran its curvature-fit pre-screen once per BAWP option, including two (explicit-scale) options that only exist for `NEWMV`/`NEARMV` and whose results are never read - ~80 % of that pre-screen is predictor construction | 2.3 % (user, 480p/8) | identical |
| `27e845d394` | NEON DIP: `resample_output` 6.0x, `av2_dip_matrix_multiplication` 3.6x (1.32M calls / 789M elements, 0 mismatches) | 1.2-1.3 % less user time | identical |
| `e61a48f2a9` | NEON CWP convolve `x`/`y`/`2d_copy`, 4.0-6.3x (1.59M calls / 27.3G elements, 0 mismatches) | 3.7 % wall, 2.6 % user | identical |
| `78de3dee43` | NEON bicubic gradient interpolation, 2.74x (4.85G elements, 0 mismatches) | inside noise (1.2 % share) | identical |
| `4ad5f78baa` | NEON MHCCP predict + neighbour fetch luma/chroma, 3.7-9.0x (1.51M calls / 1.87G elements, 0 mismatches) | ~0.9 % wall, at the noise floor | identical |
| `5e2725e6b6` | integer-MV reference measured in place instead of copied through `avm_highbd_convolve_copy` only to normalise a stride (642 MB/encode) | inside noise | identical |
| `27e845d394` | NEON DIP `resample_output` (6.0x) and `av2_dip_matrix_multiplication` (3.6x); 1.32M calls / 789M element comparisons, 0 mismatches | 1.2-1.3 % less user time (all three pairs) | identical |
| `e61a48f2a9` | NEON CWP `av2_highbd_cwp_convolve_{x,y,2d_copy}` (4.0x / 5.8x / 4.5-6.3x); 1.59M calls / 27.3G element comparisons, 0 mismatches | 2.6 % user, 3.7 % wall (median) | identical |
| `78de3dee43` | NEON OPFL `av2_bicubic_grad_interpolation_highbd` (2.74x); 1.00M calls / 4.85G element comparisons, 0 mismatches | inside noise (1.2 % share) | identical |
| `4ad5f78baa` | NEON MHCCP `mhccp_predict_hv_hbd` (6.4-9.0x) and the two reference fetches (5.8-6.6x, 3.7x); 1.51M calls / 1.87G element comparisons, 0 mismatches | 0.6-0.9 % (median, at the noise floor) | identical |

Every change keeps the stream byte-identical, so the total BD-rate is exactly
0.000 % - including the threading stages, which reproduce `a727ae57` at 0, 2, 4
and 8 threads. Reference streams: 720p `--limit=4` is `a727ae57...`; the 480p
32-frame reference `d997b948...` is the whole clip with **no** `--limit` (adding
`--limit=32` changes rate-control state and changes the stream, on the unmodified
encoder too); QP 27 and 37 are `f7a4ee3c...` and `a6fb1ec1...`.

## 300-recommendation batch (2026-12-18)

Applied on top of the upstream merge (`c851c67596`): a 300-item audit split into
30 workstreams of 10, one implementer per workstream, each working in an isolated
worktree on the serial, single-tile profile. **108 commits landed from 28 of the
30 streams.** Every landed change is bitstream-identical to the pre-batch tree on
`nasa`, `loral`, `adv_crop`, `tex_p320` and `adv_screen` x QP 190/235 x `-t 1/8`
(16/16 hashes), so BD-rate is exactly 0.000 % on the gated streams.

Timing against the pre-batch baseline, idle machine, three interleaved pairs,
`--good --cpu-used=8 --tile-columns=0`:

| clip / point | wall | CPU |
|---|---|---|
| `nasa` 720p, QP 235, 16 frames | **-11.6 %** | **-14.8 %** |
| `adv_crop` 1080p, QP 210, 4 frames | **-10.1 %** | **-10.0 %** |
| `adv_screen` 1080p, QP 210, 2 frames | **-26.8 %** | **-27.0 %** |

Every pair agreed in direction; per-pair spread was under 1 %. These are short
runs (`--limit` 16/4/2) and the usual delivery-point band has not been re-gated.

| stream | commits | best measured effect |
|---|---:|---|
| 01 motion search | 4 | endpoint cache hits 38 %, start score shared across restarts |
| 02 intraBC / hashes | 6 | -2.1 to -4.3 % user on screen content; -75 % source-hash computations |
| 03 inter mode RD | 4 | -0.07 to -0.11 % retired instructions (lazy model-RD slices, neighbour-mask cache) |
| 04 compound | 2 | NEON wedge SSE 1.2-1.4x (only with masked compound enabled); diffwtd in place |
| 05 interpolation | 4 | ref-indexed history; small, path mostly short-circuits at cu8 |
| 06 intra | 3 | DIP mode bitset, color-bin counting, deferred `log10f` |
| 07 partition | 4 | +0.33-0.45 % (all pairs), dead extended-partition paths guarded |
| 08 palette | 7 | -3.4 % on paletted content; k-means 1.6-2x in kernel |
| 09 transform search | 3 | -1.8 % combined |
| 10 trellis | 4 | state update 1.96x, context lookup 2.14x, rate-dist 1.4-1.6x |
| 12 RD prices | 5 | threshold update 1.32x, base multipliers tabulated, galloping delta-q walk |
| 13 CDF | 4 | ternary adaptation 3.18x, long alphabet 2.70x, palette perms 5.45x |
| 14 MV coding | 7 | cost path 1.3-2.2x, shell table rebuild 4.1-6.0x |
| 15 deblock | 2 | -2.6 % combined |
| 16 CDEF | 5 | greedy searches 36 -> 8 per frame; halo fill only |
| 17 CCSO | 5 | fused class derivation -20 % (serial probe) |
| 18 GDF | 6 | +6 % user / +7 % wall (5 pairs) |
| 19 restoration search | 2 | rate-before-filter rejection, in-place stats collapse |
| 20 LFMT workers | 4 | row-local private planes, cache-line padded results |
| 21 NEON convolve | 3 | **-7.4 %** (4-wide symmetric) + **-5.4 %** incremental (dual); kernels 3.7-5.6x |
| 22 NEON error metrics | 4 | +2.2 % user (all pairs); shared x4 SAD, full-row SAD dispatch |
| 24 NEON edge/blend | 3 | blend 2-6x, diffwtd mask 1.6-1.9x, flat-edge LPF 1.9x |
| 26 buffers / locality | 5 | -1 % (child-slot init); allocations -9.5 % |
| 27 scheduling | 5 | cache-line-isolated progress, resident worker lists, monotonic TPL tickets |
| 28 lookahead / RC | 5 | window sum 6.2x, TPL log2 48x, exp table 1.88x; RC targets unchanged |
| 29 build | 1 | **ThinLTO by default for Apple Clang Release** (`-DENABLE_THIN_LTO=OFF` to disable): -2.6 to -3.8 % user, text -10 % |
| 30 stream assembly | 1 | bulk-skip implicit palette tokens |

Held back because they measured consistently slower: `ws11-work` (coefficient
coding, +2-5 % CPU in every screen) and `ws23-work` (NEON transforms, +3.3 %
cumulative, 6/6 pairs). Their branches are kept for reference but are not merged.

As in the earlier audit, many proposed items were dead at `--cpu-used=8`:
extended partitions/SDP, TX partition search, causal warp, fractional-tool paths
and several kernels with **zero calls** (`avg-SAD`, `SATD`, `refineMV`). Those
were skipped after counter checks rather than implemented.

## CPU saturation: what threads can and cannot reach

A single-threaded encode used **1.0 of 10 cores**. The phase split on the 720p
clip (8.4 s, `sample` tally) explains both what is available and why it is not
more:

| phase | share | of the 8.4 s |
|---|---|---|
| partition search (`encode_frame_internal`) | 45 % | 3.8 s |
| loop restoration search | 24 % | 2.0 s |
| CCSO search | 10.5 % | 0.9 s |
| GDF | 9 % | 0.8 s |
| CDEF | 3 % | 0.3 s |
| intra luma + chroma | 6 % | 0.5 s |

The loop-filter searches are 46 % of the encode and are the only large-grained,
independent work in a frame: hundreds of restoration units, 896 CCSO class
derivations, 60 GDF blocks, 60-126 CDEF filter blocks per frame. Parallelising
them (`AV2_LFMT=<n>`) gives **20 % wall on this clip at 1.40 cores**, with the
bitstream unchanged.

Two things are *not* parallelisable there, and both were found by measurement
rather than assumed:

- the WienerNS **filter-search** pass merges each RU's filter with earlier RUs
  through `wienerns_bank`/`unit_stack`, and the PC-Wiener pass 4x4-classifies
  across RU boundaries, so both stay serial (this is why 24 % of the encode
  yields 11 % of wall, not 23 %);
- the restoration filter overwrites 4 rows above/below each stripe **in place**,
  so every parallel filter pass needs a private copy of the reconstructed plane.

Granularity is the whole game. Intra RD was tried first because it is 56 % of a
1080p encode: it made the encoder **1.45x slower** (2.1 cores busy, 8.2 -> 11.9 s)
because a block's mode batch is 10-40 us while the cheapest thread rendezvous is
a 20 us condvar (55 us for OpenMP) plus an 85 KB prediction-halo copy per worker.
On this clip intra is 6 %, so it also had only a 0.5 s ceiling. Threading pays
when the unit is ~100 us or more; per-block mode search is not.

`AV2_LFMT` is **on by default**: unset means `min(cores-1, 8)`, serial on 2
cores or fewer, and an explicit `AV2_LFMT=0` (or `1`) restores the serial path.
It also stays serial when `--threads`/row-mt is already in use (`max_threads >
1`), so the two thread pools never compete. One pool is created lazily per
encoder context and shared by all four stages, joined at teardown; it costs
+34 MB peak RSS at 720p, +12 MB at 480p. On macOS each worker raises its own QoS
class - `pthread_create()` otherwise inherits a lower class and the workers land
on efficiency cores.

The gain is content-dependent and should be quoted with the clip: **20 % on the
4-frame 720p clip above, 3.7 % on 32-frame 480p** (138.5 -> 133.4 s) and
**~12 % on 32-frame 720p** (four pairs, alternating which build runs first, so
load drift cannot bias the sign: 171.6/154.5 s threaded vs 186.2/178.1 s serial
in the serial-first pairs, 180.8/157.8 vs 196.4/182.7 threaded-first, median
1.12x; CPU rises only ~2 %, so the parallelism is efficient). A longer sequence
still shifts time into the partition search that stays serial, which is why the
gain is below the 4-frame keyframe-heavy figure.

One measurement hazard worth recording: the loop-filter stages look like ~1.5 %
of the *main thread* in an inclusive profile, because the work happens on the
worker threads and their samples do not attribute to the caller's stack. Reading
that as "threading cannot help realistic footage" is wrong - the end-to-end
measurement above is the only reliable number. Equally, ~93 % of worker samples
had no resolvable stack and looked like parking; they were NEON filter code that
fails to unwind, not idle threads. **In constant-quality mode the gain shrinks
to a few percent**: 720p 4 frames at `--end-usage=q --qp=27` is 65.5 s either way
(1.04x, user time flat - noise), and 480p 32 frames at cq27 is 140.0 -> 134.0 s
(-4.3 % wall, +2.4 % user). QP mode does ~8x more work in the partition search
(8684 kbps vs 62 kbps at the same cpu-used) while the loop-filter work grows only
with frame count, so the threaded share falls from 46 % to a few percent. Tiles
are the only lever that still scales there (`--threads=8 --row-mt=1
--tile-columns=1`: 72.3 -> 33.2 s at QP 27, 2.2x, ~2 cores) but they cost the
+0.3-0.6 % BD-rate above, so they are not used.

That same serial partition search is the ceiling: no amount of loop-filter
threading gets past ~1.4 cores, and the only
AVM path that spreads it is `--threads=N --row-mt=1 --tile-columns=1`, measured
at 1.7-2.2x wall, for **+0.13-0.56 % BD-rate** at 720p (see the tile table) -
the threading work above is free in rate, tiles are not.

**Where the remaining time actually goes** (32-frame 720p, main thread = 96 %
of wall, inclusive):

| item | % of main thread |
|---|---|
| inter mode search (`av2_rd_pick_inter_mode_sb`) | **75.0** |
| - `evaluate_inter_predictor` | 41.0 |
| -- `motion_mode_rd` | 23.4 |
| -- `av2_enc_build_inter_predictor` | 6.5 |
| -- `av2_compound_type_rd` | 6.2 |
| -- `av2_interpolation_filter_search` | 4.0 |
| - `av2_handle_intra_mode` (inside inter pick) | 18.7 |
| - `handle_newmv` (motion search) | 16.5 |
| - `ref_mv_idx_to_search` pre-screen | 7.3 |
| - `av2_txfm_search` | 5.1 |

So 89 % of the realistic encode is mode search, and its unit of work is one
candidate for one block - the 10-40 us granularity that already measured slower
than a thread rendezvous. The three ways left to attack it, each with its price:

| option | gain | cost |
|---|---|---|
| tiles / row-mt | 1.7-2.2x wall (plateau ~2.9 cores) | +0.13-0.56 % BD-rate at 720p, ~0-0.08 % at 480p; changes the bitstream |
| tighten the existing model-RD pool | ~6 % speed | ~+1 % BD-rate (below 0.1 % it gains nothing) |
| frame-level parallelism (encode each temporal level's independent frames concurrently) | several cores | bit-identical in principle, but needs per-frame encoder contexts, shared reference buffers and deterministic rate control - a restructuring, not a patch; not attempted |

**Tile counts and their cost.** Tiles are now the default (above), so the
remaining question is how many. Measured on 32 frames of 720p and 64 of 1080p,
`--good --cpu-used=8`, BD-rate at QP 32/37/42 against the serial baseline:

| config | 720p wall | 720p BD-rate | 1080p ms/frame | 1080p cores |
|---|---|---|---|---|
| serial, 1 tile | 172 s | - | 7134 | 1.15 |
| 2 tiles | 74-81 s | +0.126 % | 4230-4911 | 1.96 |
| 4 tiles | 61-71 s | +0.560 % | 3542 | 2.26 |
| 8 tiles | 60.2 s | (not measured) | 3019-3458 | 3.41 |

Below 1080p the knee is 2 tiles: 8 tiles buys no wall-clock over 4 and costs
rate. At 1080p the frame is large enough to feed 8 tiles, which is why the
default scales with width. Past 8 tiles the wall time plateaus while the rate
cost keeps rising.

**Profile after the threading** (same clip, workers on): the main thread runs
6.44 s of the 6.70 s wall while all threads together run 9.89 s, i.e. 1.53x
parallelism and **96 % of what remains is one thread**. That thread is no longer
spending its time on loop filters - the top of it is
`fwd_txfm_dct2_size32_c` 5.9 %, `av2_highbd_quantize_fp_neon` 4.2 %,
`_platform_memmove` 2.5 %, `av2_fwd_cross_chroma_tx_block_c` 2.0 %,
`avm_highbd_sse_neon` 2.0 %, `resample_output_c` 1.9 %, `diamond_search_sad`
1.5 % - per-block kernels inside the RD chain, not independent units. The
workers' own samples are exactly the stages already parallelised (CDEF filter,
convolve, WienerNS stats, GDF inference, CCSO derivation), so no new independent
work appeared. From this profile further loop-filter threading could recover at
most ~0.3 s; the remaining 6.4 s needs the partition search itself, which is
row/tile-parallel or not parallel at all.

**Profile after the NEON transforms**: transform-related main-thread work fell
from 8.4 % to 4.8 % of that thread. `fwd_txfm_dct2_size32_c` (7.0 % in that
tracing run) disappears and its NEON replacement costs 3.5 %; the cross-chroma
rotation goes 1.5 % -> 0.9 % and the TCQ diagonal update 1.8 % -> 0.1 %. The next
transform items are `fwd_txfm_dct2_size16_c` (~0.9 %) and then ADST/DCT-8 - the
same gap at smaller sizes. The rest of that list looking worse in the second
snapshot (`_platform_memmove` 4.1 -> 5.2 %, `__psynch_mutexwait` 6.5 -> 7.9 %) is
an artefact of shares: the main thread got shorter, so unchanged work is a
larger fraction of it.

**NEON `avm_mse_wxh_16bit_highbd`** (CDEF block SSE): the function had SSE2 and
AVX2 specialisations and no NEON. Ported (3.35x on 8x8, 1.68x on 4x4;
2,400,030 comparisons, 0 mismatches; stream byte-identical). End-to-end it is
**neutral - 0.999x median over three interleaved pairs** - because CDEF's block
SSE is only 2.3 % of work, so a 3.35x kernel buys under 1.6 % and that is below
measurement resolution. Kept as a completeness fix, not as a speed win.

**Default: CDEF disabled on skip blocks** (`enable_cdef_on_skip_txfm = 0`).
Found by sweeping every remaining tool switch at QP 210 and then gating on
BD-rate: it is the only one that was both free and fast.

| measurement | result |
|---|---|
| CPU (median of five interleaved pairs) | 15.3 -> 13.2 s, **13.7 % less** |
| wall | 9.8 -> 8.3 s, **1.18x** |
| BD-rate, QP 190/210/230 on three 720p clips | **-0.045 %** median, +0.082 % worst |

`--enable-cdef-on-skip-txfm=1` restores the old stream (`bea545a9`). The rest of
that sweep was rejected: the MV-signalling group (`adaptive-mvd`, `flex-mvres`,
`mvd-sign-derive`) is 1.16 % median / 2.48 % worst BD-rate for a similar speed,
`imp-msk-bld` showed no measurable speed, and `joint-mvd`, `diff-wtd-comp` and
`angle-delta` are bit-identical no-ops.

**Rejected: seeding motion search from the TPL MV field.** Motion estimation is
5.6 % of the critical (main) thread, and `cm->tpl_mvs_rows` already holds a
motion field computed in parallel by the TPL pass. Seeding the single-reference
search's start MV from it (rescaled to the current-to-ref span, as TIP does)
changed **nothing measurable**: 1,020,852 vs 1,020,873 diamond-search calls,
65,916,764 vs 65,916,963 SAD evaluations, and byte-identical streams
(`bea545a9`) at QP 190/210/230 on the first clip. The reason is structural: the
full-pel search runs a fixed step schedule from `search_site_config.radius`, so
a better start does not reduce the number of candidates evaluated. Making the
field useful would require *pruning* search around it, which changes decisions
and pays rate.

**Rejected: pruning motion estimation to fund quality tools.** The hypothesis
was that ME (5.6 % of the critical thread) is over-searched, so pruning it could
pay for re-enabling CWP/BAWP/OPFL-refine or refineMV at net-zero rate. Measured
beyond the stock cpu-used-6 settings:

| prune level | BD-rate vs default | wall |
|---|---|---|
| `SUBPEL_TREE_PRUNED_EVENMORE` | +0.000 % (bit-identical) | 1.00x - no-op |
| + `FAST_BIGDIA` | +0.777 % | 0.964x (slower) |
| + `FAST_DIAMOND` | +0.625 % | 0.975x (slower) |

The subpel level is a no-op because `use_fullpel_costlist = 0` makes
`PRUNED_MORE` and `EVENMORE` take the same branch, and the fast full-pel
patterns are slower than the stock `NSTEP` + bsize-dependent `DIAMOND` for
32-px-and-up blocks. Re-enabling the tools on top does restore the rate
(`refinemv` +0.004 %, cwp/bawp/opfl +0.012 % median) but every combination is
7.8-16.4 % slower, so nothing met the >= 2 % faster bar. Hence the ME search at
this preset is already at its efficient point; the disabled tools were the cheap
ones, and the expensive ones are carrying the encode.

**Where the time actually goes at 30 dB (the correction that reframes everything).**
Almost all inter blocks are skip at that quality (8-byte payloads), so the encode
is dominated by keyframes:

```
p720_b/c (16 frames, QP 210): one keyframe = 16.9 s of the ~37 s encode
  inside that keyframe: diamond_search_sad 10.9 %, DV validity checks 16.3 %,
  get_vq_mvd_cost 2.9 %  ->  ~30 % of keyframe time is intraBC DV search
```

This is why `--enable-cdef-on-skip-txfm=0` was worth 13.7 % (it removed
per-filter-block work that was almost entirely dead at this quality) and why the
remaining candidates do little: at 30 dB the search work is concentrated in
keyframe intraBC. A full audit of work spent on skip / zero-residual / lossless
blocks found everything else already short-circuited (`encodemb.c:1263`,
`tokenize.c:298`, `pickcdef.c:478`, `rdopt.c:10091`, `tx_search.c` skip gate,
`encodetxb.c:3537`), and the four candidates that still spend known-dead work
measured <2 %: skip_mode tx search (~1 %), winner-mode TX re-evaluation (never
runs at QP 210; 111 invocations at QP 150/190, 0 RD improvements), TIP weighted
search (~1 %), and LR frame-filter class search (starting at 1 class was 10 %
*slower* - a different filter triggers recodes).

**Default: explicit warp-model search disabled** (`enable_warp_delta = 0`).
Found by the full CLI-flag sweep as the only flag that was both fast and free at
30 dB:

| measurement | result |
|---|---|
| CPU (median of 3 pairs, QP 235) | 41.8 -> 35.4 s, **15.2 % less** |
| BD-rate, QP 235/245/255 on three 720p clips | **+0.177 %** median, +1.043 % worst |
| per clip | p720_a +1.043 %, p720_b -1.599 %, p720_c +0.177 % |

`--enable-warp-delta=1` restores the old stream. The same sweep rejected 30+
other switches, including `--enable-warp-causal=0` (passes alone at -3.7 % CPU,
but the pair with warp-delta costs +0.604 %), `--enable-wiener-nonsep=0` (-13 %
CPU, +0.594 % median / +2.599 % worst), `--enable-low-complexity-decode=1`
(+1.569 %), `--enable-intrabc=0` (+9.16 %), `--enable-deblocking=0` (slower and
more rate), and around twenty switches that are bit-identical no-ops.

**Default: SMS vertical pruning at 720p + selective ref pruning at speed 6**
(`2d5d60a934`, from the speed-feature sweep). Incremental cost +0.110 % median
BD-rate (worst +0.373 %) for 1.033x CPU at the higher band.

With every default in place the **cumulative** cost against pristine AVM,
measured at 30 dB (QP 235/245/255 on three 720p clips), is now:

| clip | BD-rate vs pristine |
|---|---|
| p720_a | +0.394 % |
| p720_b | -0.109 % |
| p720_c | -0.721 % |
| **median** | **-0.109 %**, worst +0.394 % |

i.e. six disabled tools and one disabled search feature later, the branch is
rate-neutral against unmodified AVM at a delivery-quality operating point.

**Rejected as a default: intraBC local-range only** (`--enable-intrabc-ext=2`).
Free on natural video at 30 dB (-0.051 / 0.000 / 0.000 %) for ~2.7 % CPU, but it
costs **+3.9 %** on tiled/screen content where intraBC is load-bearing, and it
loses the entire 3.8 % that the extended search range provides there. Available
as a flag, not a default.

**Checked: no other missed fast paths behind `assert`.** The 20x20 convolve
bug was found because a compiled-out `assert(w % 8 == 0)` documented a SIMD
requirement that the caller silently violated. A build with assertions live
(`RelWithDebInfo` + `-UNDEBUG`, `-O2`) encodes 1080p/32, 720p/32 and 720p QP 32
with exit 0, so no other invariant is being violated in release. A census of
NEON code that calls its own `_c` sibling finds only four left
(`avm_highbd_convolve8_horiz_c`, `..._vert_c`, `av2_highbd_cwp_convolve_2d_c`,
`avm_sum_squares_2d_i16_c`), so the fallback class is closed - further kernel
gains have to come from functions that were never vectorised at all.
`gdf_inference_unit_c` (11.4 % of work) was the largest and is now NEON
(`46b2144ca8`); what is left in scalar C is `compute_stats_for_wienerns_filter`
(4.9 %), `ccso_derive_fused_rows` (3.6 %) and `_platform_memmove` (3.1 %).

**Known caveat in the NEON convolve.** The pre-existing `w == 4` highbd
convolve path reads samples as `int16_t` while the C reference reads `uint16_t`,
so the two disagree for raw values above 2^15. That is outside the kernel's
contract (highbd samples are `0 .. 2^bd - 1`, `bd <= 12`) and predates this work,
but it is recorded here rather than left to be rediscovered.

**Where the forward-transform work stops.** After DCT-16 (`d391a7233e`) the rest
of the forward path sits under the 0.5 % stopping threshold and was deliberately
left in C: `adst_size16` ~0.3 %, `fdst16` / `dct2_size8` / `adst_size8` ~0.1 % or
less, the size-4 family and `idtx` unsampled. There is no 64-point forward kernel
to port - 64-length transforms are downsampled to the 32-point kernels. Every
type not ported still routes to `_c` through the same dispatcher, so the C path
stays intact and selectable.

**Where the remaining SIMD actually is.** Auditing `av2/common/av2_rtcd_defs.pl`
for functions specialised for AVX2 but not neon, then cross-checking against the
trace, gives **63 such functions, 33 of them hot**: ~9 % of the main thread. Top
of the list: `resample_output` 120 ms, `mhccp_predict_hv_hbd` 54,
`av2_highbd_cwp_convolve_2d_copy` 49, `av2_bicubic_grad_interpolation_highbd` 48,
`av2_trellis_loop_diagonal_st8` 46, `av2_highbd_cwp_convolve_x` 42,
`av2_decide_states_q1` 39, `av2_highbd_cwp_convolve_y` 34,
`av2_mhccp_implicit_fetch_neighbor_luma_420` 30,
`av2_dip_matrix_multiplication` 30. They cluster into families (MHCCP, CWP
convolve, TCQ, DIP, opfl), which is what makes them worth doing in batches.

Porting four of those families (`27e845d394`, `e61a48f2a9`, `78de3dee43`,
`4ad5f78baa`) took them from **8.7 % to 1.8 % of the main thread**:
`resample_output` 91 -> 19 ms, `mhccp_predict_hv_hbd` 60 -> 10, bicubic gradient
33 -> 12, the three CWP convolves 23 -> 4, MHCCP fetch 36 -> 7, DIP matmul 20 -> 3
- 5.42M calls and 34.8G element comparisons, 0 mismatches, all four reference
streams unchanged. Kernel gains were 2.7-9.0x, but only CWP resolved end-to-end
(3.7 % wall); at 0.3-1.2 % shares the others are honestly inside noise.

Two notes from that port worth keeping. `av2_mhccp_derive_multi_param_hv` was
abandoned after vectorising it 1.19x: the reference accumulates `A^T A` in
`int32`, which overflows for bd 12 once the set reaches 512 samples, so outside
that region there is no defined value to be bit-exact with. And two kernels needed
guards rather than straight ports - `mhccp_predict_hv_hbd` falls back to C when
the adaptive operand shifts do not fit 29 bits, and the CWP residuals wrap in
`uint16`, matched with wrapping 16-bit arithmetic.

What remains is `av2_trellis_loop_diagonal_st8` + `av2_decide_states_q1` at 2.2 %
(~85 ms); the AVX2 specialisation there replaces the whole diagonal loop, so it is
a reimplementation rather than a leaf port, plus `refinemv_highbd_pad_mc_border`
at 0.26 %.

**The first five families, ported** (`27e845d394` `e61a48f2a9` `78de3dee43`
`4ad5f78baa`). Nine of those kernels now have NEON and no longer appear on the
main thread. Combined, they were **8.7 % of the main-thread samples** and are
now **1.8 %**, measured by sampling the same 720p `--limit=4` encode with
`/usr/bin/sample` before and after (sum of a leaf symbol's samples over every
call-graph node, out of ~3040 samples):

| kernel | before | after | speedup |
|---|---|---|---|
| `resample_output_c` | 91 (3.00 %) | 19 (0.62 %) | 6.0x |
| `mhccp_predict_hv_hbd_c` | 60 (1.98 %) | 10 (0.33 %) | 6.4-9.0x |
| `av2_bicubic_grad_interpolation_highbd_c` | 33 (1.09 %) | 12 (0.39 %) | 2.74x |
| `av2_highbd_cwp_convolve_{2d_copy,x,y}_c` | 23 (0.76 %) | 4 (0.13 %) | 4.0-6.3x |
| `av2_mhccp_implicit_fetch_neighbor_{luma_420,chroma}_c` | 36 (1.19 %) | 7 (0.23 %) | 3.7-6.6x |
| `av2_dip_matrix_multiplication_c` | 20 (0.66 %) | 3 (0.10 %) | 3.6x |

End-to-end (3-5 interleaved pairs each against the previous commit's binary,
720p `--limit=4 --good --cpu-used=8`): DIP 1.2-1.3 % less user time, CWP 2.6 %
user / 3.7 % wall, OPFL and MHCCP at the noise floor. Every kernel is gated on a
`memcmp` harness against the `_c` object from the same build - 5.42M calls and
34.8G element comparisons here, 0 mismatches - and all four reference streams are
unchanged after each commit.

Two of these needed a *guarded* design rather than a straight port, because the
reference kernel has no defined value to match for some inputs:

- `mhccp_predict_hv_hbd` multiplies through `mul_fixed32_adapt`, which strips
  `(bits_a + bits_b - 29) >> 1` bits from each operand. The NEON form is
  `sign(a) * ((|a| * b + 32768) >> 16)`, valid only when those strips are zero;
  the kernel bounds both bit lengths for the whole call and calls the scalar
  kernel when the bounds do not fit in 29 bits.
- `av2_mhccp_derive_multi_param_hv` accumulates `A^T A` and `A^T y` in `int32`
  and **overflows for bd 12 once the reference set has >= 512 samples**
  (`mid = 2048`, so `ATA[2][2] = count * 2^22`). A vector version is only exact in
  the non-overflowing region, so it would need the same guard - and it was
  measured at only **1.19x** (the scalar sample-collection loop dominates, the
  accumulation is nine multiply-adds per sample), i.e. ~4 ms of the 22 ms
  available. **Abandoned**, below the stopping threshold.

**Where the SIMD work stops.** Of the 63 AVX2-without-NEON functions, the
remaining hot ones are now `av2_trellis_loop_diagonal_st8` + `av2_decide_states_q1`
(**2.2 % of the main thread**, ~85 ms in the original tally) and
`refinemv_highbd_pad_mc_border` (0.26 %, ~19 ms). TCQ is the only large item left,
and it is not an independent kernel: `av2_decide_states_q1` is called from inside
`av2_trellis_loop_diagonal_st8`, so the AVX2 "specialisation" is a *replacement
of the whole loop*, not a leaf function - the same shape as the forward-transform
work rather than the one-function ports above. Everything not ported still routes
to `_c` through the dispatcher, so the C path stays intact and selectable.


**Realistic sequence lengths** (default settings, no `--limit`, cpu-used 6;
bitstream identical on both sides):

| clip | unmodified AVM | avm-fast | speedup |
|---|---|---|---|
| 720p, 4 frames | 15.4-16.1 s | 5.4-6.1 s | 2.65-2.87x |
| 720p, 32 frames | 282.0 s (8.8 s/frame, 0.11 fps) | 123.6 s (3.9 s/frame, 0.26 fps) | 2.28x |
| 480p, 32 frames | 197.0-203.4 s (6.3 s/frame) | 106.0-106.2 s (3.3 s/frame, 0.30 fps) | 1.85-1.92x |

The 4-frame figure is the benchmark the table above uses, not a production
estimate. The ratio falls with sequence length because inter frames cost ~3x the
per-frame time of keyframes and are dominated by the partition search that was
not touched, and it falls with resolution because 480p is only 14 % faster per
frame than 720p despite 2.25x fewer pixels - per-frame fixed costs, including the
loop-filter threading overhead, dominate at small frame sizes.

**Comparison with av2-enc, after syncing upstream.** The two branches sit on
different upstream commits (`0bafa3d252` here, `86a23026b0` there), so each is
measured against its own base rather than a shared one - a shared baseline mixes
upstream drift into the branch difference. QP 190/210/230, three 720p clips:

| | speed (QP210, 16 frames) | BD-rate vs own base |
|---|---|---|
| this branch | 13.1 s / 17.9 s CPU | **+1.24 %** median (worst +1.68) |
| av2-enc `e9ee412cce` | **7.4 s / 6.6 s CPU** | **+2.69 %** median (worst +8.48) |

Direct head-to-head at matched PSNR agrees: this branch needs 1.28 % less rate
(median; one clip is 0.12 % worse). So av2-enc is ~1.8x faster in wall and 2.7x
cheaper in CPU, and this branch codes ~1.4 points better. Against a single shared
baseline the ordering is the same (av2 +2.16 %, this branch +1.19 %), but the
per-base numbers are the fair ones.

**Rejected after measurement: the intraBC DV-check hoist.** Profiling put
`av2_is_dv_valid` + `av2_is_dv_in_local_range` at 8.7 % of work. Hoisting the
block/tile invariants into a per-search context is provably exact (1.40 billion
comparisons, 0 mismatches; bit-identical streams including forced-intraBC screen
content) but worth only **1.2-1.3 %**, inside noise and below the 2 % gate. The
profile share was mostly inlining/attribution, not removable cost. Kept on branch
`dv-check` only.

**How they were found:** `xctrace record --template 'Time Profiler'` on the encoder, then a per-function sample tally. The first profile's top item was a *hash* function at 7.8 %, not a transform: CRC-32C computed one bit per iteration. The pattern that pays in this encoder is **recomputation**, not pixel math - CCSO ran a full-plane statistics pass per candidate, and directional prediction had no NEON on arm64 at all.

**Profile after those three** (720p, flat, top item 2.8 %): `fwd_txfm_dct2_size32_c` 2.8 %, `av2_convolve_symmetric_highbd_c` 2.1 %, `_platform_memmove` 2.1 % (spread over a dozen callers), `ccso_try_chroma_filter` (now the largest CCSO item), `av2_highbd_quantize_fp_facade` 1.3 %.

**Rejected on measurement (do not retry):** NEON 8-bit intra predictors (0.5 % wall, store-bound), allocator arena (2 %), transform-tool pruning (IST off: +2 % BD-rate and slower in QP mode), forcing all SIMD off changes nothing.

**Frame-level parallelism: rejected on measurement.** The idea was to encode
frames that do not depend on each other concurrently - bit-identical, no rate
cost, the last way to use more cores. Measured on the coding-order reference
graph (instrumented, `AV2_FP_TRACE`): AVM builds its 7-slot reference list as the
top 7 by temporal distance, so **every coded frame's ref list contains the
immediately preceding coded frame** (32/32 at both 720p and 480p), and 62-66 % of
those are selected by at least one block. Same temporal level is not independent
either: 52 same-level ref edges exist in the list and 8-9 of them are actually
used. The DAG is a chain, not a pyramid:

| cores | bound, ref list as implemented | bound, only refs a block uses (unreachable) |
|---|---|---|
| 2 | **1.00x** | 1.18x (720p) / 1.26x (480p) |
| 4 | **1.00x** | 1.23x / 1.30x |
| 8 | **1.00x** | 1.23x / 1.30x |

33 real frames produce 32 waves, 31 of them width 1; the only width-2 wave is the
keyframe plus its own filtered overlay, which refreshes no slot. The optimistic
column is unreachable by construction: it counts only the references that win a
block, and reading the pixels of a reference is exactly what creates the
dependency. Three further order-dependent edges would each restore the chain:
VBR rate control (`av2_rc_postencode_update` -> next frame's
`av2_rc_pick_q_and_bounds`), MV precision (`high_precision_mv_usage =
LAST_MV_DATA` reads the previous frame's `mv_stats`), and the reference-count
ownership invariant (`FRAME_BUFFERS = 24` is sized for one context). Effort for a
partial prototype was estimated at 3-5 weeks across 6-9 files for a ceiling of
1.23-1.30x on favourable content and 1.00x on the graph the encoder actually has.
Not built. If byte-identity is negotiable, tiles are the strictly better trade
(1.7-2.2x wall for +0.13-0.56 % BD-rate at 720p).

**Search approximation: tried, null result.** With a hard budget of <= 0.1 %
BD-rate the cheapest-risk variant was built and measured: every candidate still
visited, forward transform run, then a quantiser-free pass (no trellis, no
`optimize_b`, transform-domain distortion) - and if that cheap cost already
exceeded the best by 5 %, the exact stage (trellis quantisation, inverse
transform, pixel SSE) was skipped. It gated **70.1 % of candidates** and came in
at BD-rate **-0.099 %** (a tie), but the wall-clock change was **~0 % (median
1.02x, i.e. slightly slower)**. The cheap pass costs almost exactly what skipping
70 % of the exact stages saves: an extra quantisation plus transform-domain
distortion on every candidate. At `--cpu-used=8` most RDOQ/trellis is already off
and much tx-type pruning is already enabled, so the remaining exact per-candidate
work is only ~1-2 % of wall - the other three planned proxies (two-stage tx-type,
EOB rate estimate, subsampled SSE) sit inside that same quantise stage and are
bounded by the same ~1-2 %. Getting past this needs a quantiser-free proxy
accurate enough to rank candidates *before* quantisation. Not committed; the
patch is not in the tree.

The same was then tried where the time actually is - the inter mode search, 75 %
of the main thread on a 32-frame 720p encode (480p QP27/32/37 tables, confirmed
on 720p before any commit). The cheap proxies turned out to be **already there**:
`curvfit` model RD in the DRL pre-screen, `estimate_yrd_for_sb` for masked
compounds, and the shared `prune_motion_mode` pool across the superblock. Gating
on absolute or relative model RD therefore caught under 1 % of candidates. The
only lever with real effect is tightening that existing pool, and it prices
straight into BD-rate:

| candidate pool | motion-mode TX searches | speed | BD-rate 480p | BD-rate 720p |
|---|---|---|---|---|
| 10 of 11 (default) | -0 % | ~0 | -0.009 % | - |
| 4 | -27.6 % | ~1.5 % | +0.087 % | **+0.344 %** |
| 1 (best only) | -52.9 % | 6.1 % (user) | **+1.03 %** | - |

So the frontier on this content is **~6 % speed for ~1 % BD-rate**, and nothing
reaches 2 % speed inside a 0.1 % budget. Approximation is the safer failure mode
(it degrades gracefully rather than excluding a good mode), but AVM has already
spent that margin - which is why what remains exact is small enough that
approximating it cannot pay for itself.

The measurement harness for this is committed and usable for anything similar:
`tools/approx/bench.sh` with `rd` (QP 27/32/37 table), `bd` (BD-rate, log-rate
over the overlapping PSNR range) and `time` (interleaved pairs), PSNR computed
per frame over frames 1..N from the decoded stream. `tools/approx/multiclip.sh`
wraps `rd`/`bd` over several clips and prints **per-QP** rate and PSNR deltas
before the integrated number: a single clip at three QPs is not enough, because
the RD search can re-optimise around a change and cancel its cost - the sign of
the per-QP deltas is the tell. The multi-clip set is three 48-frame 1080p scenes
from `~/work/loral_ohara_training_orig.mp4` (4K source, luma std 49-62), which is
more representative than the smooth space footage used for the early numbers. Two bugs were found and fixed
while wiring it up, both worth remembering: the rate divisor must come from the
**IVF header frame count**, not the number of records - this stream has 32
displayed frames and only 19 records (show-existing frames carry none), so
record-counting inflates every rate by 32/19 = 1.684x - and ffmpeg's `psnr`
filter mispairs frames on these files, so never use it.

**Quality: avm-fast and av2-enc vs SVT-AV1** (32 frames of downscaled 8K space
footage at 480p, mean Y-PSNR over frames 1..31 computed from the decoded stream
for every encoder, BD-rate over the overlap 35.4-43.2 dB):

| comparison | 35.4-43.2 dB | 30.4-43.2 dB (whole SVT range) |
|---|---|---|
| `avm-fast` vs SVT-AV1 preset 8 | **-27.9 %** | **-19.3 %** |
| `av2-enc` vs SVT-AV1 preset 8 | **-27.5 %** | **-17.8 %** |
| `av2-enc` vs `avm-fast` | **+0.5 %** | +5.5 % (unreliable, see below) |

The advantage is rate-dependent, and the two ranges are the same measurement
integrated over different bands: at 40-43 dB AVM needs ~28 % less rate than SVT,
averaged over 30-43 dB ~18 % less, and at ~35 dB SVT matches it. The
`av2-enc` vs `avm-fast` +5.5 % spans 29.6-50.1 dB, where part of each curve is
extrapolated and the branches cross point-to-point (+/-3 %); inside the
well-supported 35-43 dB band it is +0.5 %, which is the number to use.

Speed against `av2-enc` on the same 32-frame 720p clip (default settings):
`av2-enc` 59.4-60.9 s / 518.0 kbps, `avm-fast` 121.2-122.9 s / 350.7 kbps, so
`av2-enc` is ~2x less wall (2.3x less CPU) at 1.48x the bitrate; at matched PSNR
the difference is the +0.5 % above. The gap widens with sequence length (~1.3x on
4 frames, ~2x on 32) because its search reductions target the inter-frame
partition search, which this branch leaves untouched precisely because touching
it changes the bitstream. Both are ~4.6x and 2.3x less CPU than pristine AVM
respectively.

Caveats, because this is the sort of number that gets quoted without them: one
smooth clip, 32 frames, SVT at preset 8 (its fast preset, not its best), AV2 QP
against SVT QP (scales differ by ~10 dB at the same index - hence matched-PSNR,
not matched-QP). Speed is not compared here: SVT runs at ~160-190 fps on this
clip, AVM at ~0.1 fps.

**Build (CPU only, no GPU needed):**

```
cmake -S . -B build-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DAV2_ENABLE_CUDA=0
cmake --build build-cpu -j $(nproc) --target avmenc
```


## Building

### Prerequisites

 1. [CMake](https://cmake.org) version 3.16 or higher.
 2. [Git](https://git-scm.com/).
 3. [Perl](https://www.perl.org/).
 4. For x86 targets, [yasm](https://www.tortall.net/projects/yasm/releases/), which is preferred, or a
    recent version of [nasm](http://www.nasm.us/). If you download yasm with
    the intention to work with Visual Studio, please download win32.exe or
    win64.exe and rename it into yasm.exe. DO NOT download or use vsyasm.exe.
 5. Building the documentation requires
   [doxygen version 1.8.10 or newer](http://doxygen.org).
 6. Building the unit tests requires [Python](https://www.python.org/).

### Get the code

The AVM project source code is stored in the Alliance of Open Media’s Github [repository](https://github.com/AOMediaCodec/avm.git). To get the code,
~~~
    $ git clone https://github.com/AOMediaCodec/avm.git
    # By default, the above command stores the source in the avm directory:
    $ cd avm
~~~

### Basic build

CMake replaces the configure step typical of many projects. Running CMake will
produce configuration and build files for the currently selected CMake
generator. For most systems the default generator is Unix Makefiles. The basic
form of a makefile build is the following:

~~~
    $ cmake path/to/avm
    $ make
~~~

The above will generate a makefile build that produces the AVM library and
applications for the current host system after the make step completes
successfully. The compiler chosen varies by host platform, but a general rule
applies: On systems where cc and c++ are present in $PATH at the time CMake is
run the generated build will use cc and c++ by default.

### Configuration options

The AVM codec library has a great many configuration options. These come in two
varieties:

 1. Build system configuration options. These have the form `ENABLE_FEATURE`.
 2. AVM codec configuration options. These have the form `CONFIG_FEATURE`.

Both types of options are set at the time CMake is run. The following example
enables ccache and disables the AVM encoder:

~~~
    $ cmake path/to/avm -DENABLE_CCACHE=1 -DCONFIG_MULTITHREAD=0
    $ make
~~~

The available configuration options are too numerous to list here. Build system
configuration options can be found at the top of the CMakeLists.txt file found
in the root of the AVM repository, and AVM codec configuration options can
currently be found in the file `cmake/avm_config_defaults.cmake`.

### Dylib builds

A dylib (shared object) build of the AVM codec library can be enabled via the
CMake built in variable `BUILD_SHARED_LIBS`:

~~~
    $ cmake path/to/avm -DBUILD_SHARED_LIBS=1
    $ make
~~~

This is currently only supported on non-Windows targets.

### Debugging

Depending on the generator used there are multiple ways of going about
debugging AVM components. For single configuration generators like the Unix
Makefiles generator, setting `CMAKE_BUILD_TYPE` to Debug is sufficient:

~~~
    $ cmake path/to/avm -DCMAKE_BUILD_TYPE=Debug
~~~

For Xcode, mainly because configuration controls for Xcode builds are buried two
configuration windows deep and must be set for each subproject within the Xcode
IDE individually, `CMAKE_CONFIGURATION_TYPES` should be set to Debug:

~~~
    $ cmake path/to/avm -G Xcode -DCMAKE_CONFIGURATION_TYPES=Debug
~~~

For Visual Studio the in-IDE configuration controls should be used. Simply set
the IDE project configuration to Debug to allow for stepping through the code.

In addition to the above it can sometimes be useful to debug only C and C++
code. To disable all assembly code and intrinsics set `AVM_TARGET_CPU` to
generic at generation time:

~~~
    $ cmake path/to/avm -DAVM_TARGET_CPU=generic
~~~

### Cross compiling

For the purposes of building the AVM codec and applications, relative to the scope of this guide,
all builds for architectures differing from the native host architecture will be considered cross compiles.
The AVM CMake build handles cross compiling via the use of toolchain files included in the AVM repository.
The available toolchain files can be found at cmake folder in the AVM repository.
The following example demonstrates use of the x86-linux.cmake toolchain file on a x86_64 linux host:

~~~
    $ cmake path/to/avm \
      -DCMAKE_TOOLCHAIN_FILE=path/to/avm/cmake/toolchains/x86-linux.cmake
    $ make
~~~

### Sanitizers

Sanitizer integration is built-in to the CMake build system. To enable a
sanitizer, add `-DSANITIZE=<type>` to the CMake command line. For example, to
enable address sanitizer:

~~~
    $ cmake path/to/avm -DSANITIZE=address
    $ make
~~~

Sanitizers available vary by platform, target, and compiler. Consult your
compiler documentation to determine which, if any, are available.

### Microsoft Visual Studio builds

Building the AVM codec library in Microsoft Visual Studio is supported. Visual
Studio 2019 (16.7) or later is required. The following example demonstrates
generating projects and a solution for the Microsoft IDE:

~~~
    # This does not require a bash shell; Command Prompt (cmd.exe) is fine.
    # This assumes the build host is a Windows x64 computer.

    # To build with Visual Studio 2019 for the x64 target:
    $ cmake path/to/avm -G "Visual Studio 16 2019"
    $ cmake --build .

    # To build with Visual Studio 2019 for the 32-bit x86 target:
    $ cmake path/to/avm -G "Visual Studio 16 2019" -A Win32
    $ cmake --build .
~~~

NOTE: The build system targets Windows 7 or later by compiling files with
`-D_WIN32_WINNT=0x0601`.

### Xcode builds

Building the AVM codec library in Xcode is supported. The following example
demonstrates generating an Xcode project:

~~~
    $ cmake path/to/avm -G Xcode
~~~

### Build with VMAF support

After installing
[libvmaf.a](https://github.com/Netflix/vmaf/blob/master/libvmaf/README.md),
you can use it with the encoder:

~~~
    $ cmake path/to/avm -DCONFIG_TUNE_VMAF=1
~~~

Please note that the default VMAF model
will be used unless you set the following flag when running the encoder:

~~~
    # --vmaf-model-path=path/to/model
~~~

## Testing

### Testing basics

There are several methods of testing the AVM codec. All of these methods require
the presence of the AVM source code and a working build of the AVM library and
applications.

#### 1. Unit tests:

The unit tests can be run at build time:

~~~
    # Before running the make command the LIBAVM_TEST_DATA_PATH environment
    # variable should be set to avoid downloading the test files to the
    # cmake build configuration directory.
    $ cmake path/to/avm
    # Note: The AVM CMake build creates many test targets. Running make
    # with multiple jobs will speed up the test run significantly.
    $ make runtests
~~~

#### 2. Example tests:

The example tests require a bash shell and can be run in the following manner:

~~~
    # See the note above about LIBAVM_TEST_DATA_PATH above.
    $ cmake path/to/avm
    $ make
    # It's best to build the testdata target using many make jobs.
    # Running it like this will verify and download (if necessary)
    # one at a time, which takes a while.
    $ make testdata
    $ path/to/avm/test/examples.sh --bin-path examples
~~~

### Downloading the test data

The fastest and easiest way to obtain the test data is to use CMake to generate
a build using the Unix Makefiles generator, and then to build only the testdata
rule:

~~~
    $ cmake path/to/avm -G "Unix Makefiles"
    # 28 is used because there are 28 test files as of this writing.
    $ make -j28 testdata
~~~

The above make command will only download and verify the test data.

### Sharded testing

The AVM codec library unit tests are built upon gtest which supports sharding of test jobs.
Sharded tests can be achieved as follows for example:

~~~
   # Set the environment variable GTEST_TOTAL_SHARDS to control the number of
   # shards.
   $ export GTEST_TOTAL_SHARDS=10
   # (GTEST shard indexing is 0 based).
   $ seq 0 $(( $GTEST_TOTAL_SHARDS - 1 )) \
       | xargs -n 1 -P 0 -I{} env GTEST_SHARD_INDEX={} ./test_libavm
~~~

To create a test shard for each CPU core available on the current system set
`GTEST_TOTAL_SHARDS` to the number of CPU cores on your system minus one.
The maximum number of test targets that can run concurrently is determined by
the number of CPUs on the system where the build is configured as detected by
CMake. A system with 24 cores can run 24 test shards using a value of 24 with
the `-j` parameter. When CMake is unable to detect the number of cores 10 shards
is the default maximum value.

### Common Test Conditions (CTC)

CTC document can be found [here](https://aomedia.org/docs/CWG-G082_AV2_CTC_v9.pdf) and
CTC sequences can be obtained from [here](https://media.xiph.org/video/aomctc/test_set/).

## Coding style

We are using the Google C Coding Style defined by the
[Google C++ Style Guide](https://google.github.io/styleguide/cppguide.html).

The coding style used by this project is enforced with `clang-format` and
`cmake-format`.

- `clang-format` can be installed with your system's package manager, or directly
from [llvm.org](http://llvm.org/releases/download.html). For best results, your
version should match the one used by Github Actions, noted as a comment in
[.clang-format](https://github.com/AOMediaCodec/avm/blob/main/.clang-format).

- `cmake-format` can be obtained by installing
[cmakelang](https://pypi.org/project/cmakelang/). Again, for best results, your
version should match the one used by Github Actions, noted as a comment in
[.cmake-format.py](https://github.com/AOMediaCodec/avm/blob/main/.cmake-format.py)


Before pushing changes for review, format your code using the tools above.

We recommend automating the formatting by adding a
[pre-commit hook](https://git-scm.com/docs/githooks#_pre_commit) at
`.git/hooks/pre-commit`. An example pre-commit hook is provided below:

~~~
#!/bin/bash
# Replace 'VERSION' below to match clang-format version in `.clang-format` file.
CLANG_FORMAT_PATH=/usr/lib/llvm-VERSION/bin
CMAKE_FORMAT_PATH=${HOME}/.local/bin/

echo "Applying clang-format ..."
for file in $(git diff-index --cached --name-only HEAD -- "*.[hc]pp" "*.cc" "*.[ch]") ; do
  ${CLANG_FORMAT_PATH}/clang-format -i --style=file ${file}
  git add ${file}
  echo "Formatted file: $file"
done
echo "Done."

echo "Applying cmake-format ..."
for file in $(git diff-index --cached --name-only HEAD -- '*.cmake' CMakeLists.txt) ; do
  ${CMAKE_FORMAT_PATH}/cmake-format -i ${file}
  git add ${file}
  echo "Formatted file: $file"
done
echo "Done."
~~~

## Submitting patches

We manage the submission of patches using Github's
[pull request](https://docs.github.com/en/pull-requests/collaborating-with-pull-requests/proposing-changes-to-your-work-with-pull-requests/about-pull-requests) process.
This tool implements a workflow on top of the Git version control system to ensure that
all changes get peer reviewed and tested prior to their distribution.
If you are not able to submit an PR, please contact SW coordinators to make sure necessary
contributor agreements are signed for the AOMedia Project.

- Follow the one-time set-up steps as detailed [here](https://github.com/AOMediaCodec/avm/wiki/AVM:-Software-Development-Workflow#1-one-time-setup).
- For pushing your code modifications, follow the steps detailed [here](https://github.com/AOMediaCodec/avm/wiki/AVM:-Software-Development-Workflow#2-develop-a-tool--feature--bugfix-in-your-fork).
- Once the code is pushed into a branch, create a pull request as detailed [here](https://github.com/AOMediaCodec/avm/wiki/AVM:-Software-Development-Workflow#3-create-a-pull-request-pr).
    - The code review, approval and Github Actions will be initiated after the PR is created.
    - Once the PR is approved, the software co-ordinators will merge the PR to the main branch.

Follow the pull request page to check the status of the changes, review comments etc.

## Branches

- `main` branch is the default and stable branch.
- `av2-enc` is an active development branch for encoder optimization work. It
  is generally ahead of main branch containing more recent optimizations but
  maybe less stable.

Changes are brought in from `av2-enc` branch to `main` branch periodicaly after
more thorough testing.

## Support

This library is an open source project supported by its community.
Please email https://aomedia.org/contact/ for help.

## Bug reports

Bug reports can be filed in the Alliance for Open Media
[Github issue tracker](https://github.com/AOMediaCodec/avm/issues).
