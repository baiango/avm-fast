# avm_gpu/cuda — the CUDA backend

Status: **M0 complete on an NVIDIA RTX 3080** (driver 580.126.09, CUDA 13.0.88,
Ubuntu 24.04): every kernel family the Vulkan backend has is ported and gated
against AVM's C reference, all nine encoder seams are wired, and the encoder
parity gate passes — the CUDA-hooked encoder produces bitstreams identical to
the CPU ones.

## Shape

Host code is **C11** and talks to the CUDA **Driver API** (`cuda.h`); kernels are
**CUDA C++** compiled ahead of time by `nvcc -ptx` and loaded by path with
`cuModuleLoad`, the same structure as the Vulkan backend loading SPIR-V. There is
no `cuda_runtime.h` and no `<<< >>>` in the host, so the module stays C11 and the
driver JITs the PTX for whichever card runs it (`AVM_GPU_CUDA_ARCH`, default
`compute_75`; CUDA 13 dropped `compute_70`).

```
avm_gpu/cuda/
  cuda_ctx.{h,c}          cuInit / primary context / module load / buffers / launches
  cuda_<stage>.{h,c}      one host wrapper per kernel family
  kernels/<stage>.cu      the kernels
  hook_<seam>.c           the avm_gpu_hook_*() seams from avm_gpu/include/avm_gpu/
  test/cuda_<gate>.c      the gates (same cases as the Vulkan gates)
```

`AV2_ENABLE_CUDA=1` builds it; it is mutually exclusive with
`AV2_ENABLE_VULKAN` because both implement the same seams.

## Build flags that matter

`AVM_GPU_HOOKS` must reach the exact files that contain a seam call site. A
target-level definition does **not** apply to them (they are compiled by more
than one archive, and ninja's command line showed no `-DAVM_GPU_HOOKS`), and
source properties are directory-scoped, so the list lives in the top-level
`CMakeLists.txt` and names every file:
`avm_dsp/{sad,variance}.c`, `av2/common/{reconinter,reconintra,av2_loopfilter,cdef_block,ccso,idct,restoration}.c`,
`av2/encoder/{mcomp,hybrid_fwd_txfm}.c`, plus `avm_gpu/include` on the include
path. Without this the seams silently never fire.

## Kernels (each gated)

| kernel | gate | reference |
|---|---|---|
| `sad` | `avm_gpu_cuda_sad_test` | `avm_highbd_sadWxH_c`, 9 sizes x 128 candidates |
| `variance` | `avm_gpu_cuda_var_test` | `avm_highbd_{8,10,12}_varianceWxH_c`, 3 bitdepths x 9 sizes |
| `cdef` | `avm_gpu_cuda_cdef_test` | `av2_cdef_filter_16_{0..3}_c`, 5760 cases |
| `deblock` | `avm_gpu_cuda_deblock_test` | `avm_highbd_lpf_{h,v}_generic_c`, 122,880 cases |
| `ccso` | `avm_gpu_cuda_ccso_test` | `ccso_filter_block_hbd_wo_buf_c`, 1008 cases |
| `intra` (+ directional) | `avm_gpu_cuda_intra_test` | `avm_highbd_*_predictor_*_c`, zones 1-3 |
| `inter` / `blend` / `cwp` | `avm_gpu_cuda_inter_test` | `avm_highbd_convolve8_c`, `2d_sr`, `2d_scale` compound, A64 blend, CWP |
| `itxfm` | `avm_gpu_cuda_itxfm_test` | `inv_txfm_c()`, all types/sizes incl. the 64-wide/tall replicate |
| `txfm` | `avm_gpu_cuda_txfm_test` | `fwd_txfm_c()`, folded butterflies, identity and matrix kinds |
| `pcwiener` / `pcwcls` | `avm_gpu_cuda_pcwiener{,_filter}_test` | `av2_convolve_symmetric_highbd_c`, `apply_pc_wiener_highbd()` |
| `warp` / `warp_ext` / `warp_scaled` | `avm_gpu_cuda_warp_test` | `av2_highbd_warp_affine_c`, ext and scaled variants |

`ctest -R avm_gpu_cuda_` runs all twelve.

## Encoder parity

`avm_gpu/test/run_encoder_parity.sh ./avmenc` passes on the box (`rc=0`), with
every section's md5 equal to the CPU stream:

```
deblock noise8: 53344 edges   md5 f6ab7b6b…   (cpu f6ab7b6b…)
cdef cu4/cu2: 29760 blocks    md5 b61818a9… / 87cfefc1…
ccso bitstream 1558 bytes     md5 f6ab7b6b… (41 blocks); tiled 2202 bytes f42c94f8…
compound warp 1417 bytes      md5 3e43aca6… (1144 compound warped)
inter 935 bytes               md5 1d348c67… (116180 inter blocks, 5349 warped, 109308
                              forward transforms, 97726 inverse, 4452 masked compound)
mask 860 bytes                md5 87cfefc1… (21359 masked blends)
lr 1558 bytes                 md5 f6ab7b6b… (150 procunits, 491431 intra blocks)
resized 9 / 12                md5 3c5bdfc6… / f94bf3e6… (both ratios equal to CPU)
scaled compound 1210 bytes    md5 c4ee981d… (12166 compound blocks)
var 1020 bytes                md5 cd833e6f… (60 variance blocks)
```

## Defects the port found (and fixed)

- **First compound pass wrote back an uninitialised prediction.** The kernel
  fills only the high-precision buffer and leaves the prediction alone (the C
  keeps predictor 1 there); the host copied the prediction back without ever
  uploading it, so every CWP compound block diverged. Found by bisecting the
  seam with `AV2_GPU_WARP=0` / `AV2_GPU_INTER_MASKED=0` / `AV2_GPU_INTER_SUBPEL=0`.
- **Intra copied `stride*bh` samples back** where the caller only promises `w`
  per row: `*** stack smashing detected ***` inside
  `av2_ml_part_split_features_none`. The copy is row by row now.
- **Seam stats prefix**: the gate parses `avm_gpu: N … blocks`, so the seams keep
  that exact prefix.

## Bit-exactness is the default; a fast path comes later, behind a flag

Every seam produces exactly what the CPU produces, and that is the default: the
parity gate compares whole bitstreams (`cd833e6f…`, `1d348c67…`, `f6ab7b6b…`,
`b62…`, `3e43aca6…`, `c4ee981d…`), and no switch below changes a single byte.
When a faster path exists that cannot guarantee the same bytes (a different
rounding order, a search that prunes differently, a batched RD decision), it will
arrive as **its own opt-in flag** and leave this default untouched — the gates
keep comparing against the CPU, so the fast path can be measured against a
bit-exact baseline instead of replacing it.

## Speeding this encoder up with a GPU was harder than expected

Written down because it is the main lesson of this port, and because every one of
these numbers was measured twice - once optimistically, once after profiling.

The expectation was the usual one: the hot loops are pixel arithmetic, a discrete
GPU has an order of magnitude more of it, so offloading them should give an
order of magnitude. What actually happened:

| attempt (all bit-exact unless stated) | measured result | why |
|---|---|---|
| full-pel search queue, one dispatch per search | 24.0 s vs 18.6 s CPU (memo), 35.6 s plain | 46 us round trip per 4 us search |
| batched search field, whole frame per dispatch | 660-740 ms vs 637 ms CPU at 640x360; 1.5-2x faster at 1080p | bandwidth-bound, and the CPU's working set fits in cache |
| loop-restoration filter on GPU | 19.4 s vs 18.2 s | it offloaded the 4.8 ms half; the 1876 ms is the coefficient SEARCH |
| batched inter predictor (128x128) | 1.1 us/trial kernel vs 4.23 us CPU convolve; 7.4 us/trial with transfers | wins on compute, loses on the round trip |
| SSE shortlist for RD candidates | RD winner in top-4 for 100% of blocks | but RD keeps 1.2 candidates/block, so nothing to prune |
| CPU threads (`--row-mt`, tiles) | 14.2 s / 10.8 s / 9.98 s / 9.22 s | the speedup that was actually available |

What the measurements say the difficulty is:

- **Granularity, not capability.** The encoder's hot work is ~300k tiny
  per-block operations (a 4-16 us convolution, a 4 us SAD walk) whose inputs are
  produced one at a time by the RD tree. A dispatch costs ~46 us of round trip on
  this hardware, so any per-call offload loses by 4x before it computes anything.
  The GPU only wins when a dispatch carries a large KNOWN batch - which is why a
  frame-wide field is 1.5-2x faster at 1080p and only at parity at 640x360.
- **The CPU is already SIMD-vectorised and cache-resident.** At 640x360 the
  planes are ~0.45 MB; the host sustains ~22 Gpx/s at ~85-90 GB/s. The GPU hits
  the same wall because the field's work is 14x redundant reads over small blocks.
  Only when the working set leaves cache (1080p+) does the GPU's bandwidth win.
- **Bit-exactness is a hard constraint on the tool, not the kernel.** Every
  candidate had to reproduce an exact CPU trajectory, which rules out the usual
  GPU tricks (different reduction order, approximate filters, textures).
- **The structure wins that were available were on the CPU**: row-mt and tiles
  gave 2x wall clock, and pruning the RD tree gave nothing (this encoder's speed
  tables saturate at cpu-used 6).

So: exact GPU kernels for this encoder were straightforward to write and easy to
verify (0 mismatches over 80k+ entries); making them FASTER than the CPU on the
encoder's own work was the hard part, and at 640x360 it did not happen. The one
clean win is the frame-wide field at 1080p, once the reference planes were kept
resident.

## M1: throughput

The seam was round-trip bound, and M1's answer is to stop paying for round trips
that the CPU wins. Every seam measures, once at init, what a host<->device round
trip costs (`avm_gpu_cuda_roundtrip_us()`: 8-9 us warm on the box) and what the
CPU costs per sample, and declines calls below the break-even area
(`avm_gpu_cuda_break_even_area()`). `AV2_GPU_MIN_AREA` overrides every seam
together; `0` takes every block, which is how the bit-exact gate is run.

Measured on the RTX 3080, 640x360 / 10 frames / cpu-used 8, three interleaved
runs on an idle box, every stream equal to the CPU md5
`92d2683b932ad78686e1123458c28961`:

| configuration | encode time |
|---|---|
| pristine AVM (`1cfda4fa48`, hooks compiled out) | 17.8-18.0 s |
| this tree, no seam enabled (default) | 18.0-18.2 s |
| all nine seams, gated | 18.6-18.7 s |
| SAD seam, before M1 | 106.0 s |
| SAD + variance + inter, before M1 | 565.8 s |
| SAD seam, gated, first version | 23.5 s |
| all nine seams, gated, first version | 25.2 s |

Earlier revisions of this file quoted "CPU only 22.7-23.0 s". That row was this
tree with no seam enabled, not the CPU: the hooked binary was paying for the
search bookkeeping described below. Pristine AVM on the same clip is 17.8-18.0 s,
and the default build is now within 0.2 s of it.

**M1 status: complete.** The CUDA backend is bit-exact (forced-path gate, the
md5s above, and QP 32/48/63 identical to pristine AVM) and the default build runs
at CPU speed. It is not *faster*: with all nine seams enabled it is about 4 %
slower at this size (1 % at 1080p), because no per-call seam recovers its own
round trip - the GPU's per-call floor (99.6 us measured for one block SAD) is
larger than the CPU's cost for one block. Getting below the CPU needs the work
moved across the seam in batches, which is the M2 change documented at the end of
this file.

The last of the gap was three separate things, none of them kernel time:

- **Dead search bookkeeping** (`182e3b7ebe`). `diamond_search_sad()` built its
  whole batch queue for every step - 2 KB of lookahead keys cleared, every
  candidate hashed, an O(n^2) duplicate scan, a mutex round trip - and then the
  gate declined the block and the CPU priced the candidates anyway. It also read
  two environment variables with `getenv()` per search. One lock-free question
  per search now decides, and the declining path is the plain scalar loop: 22.6 s
  -> 18.1 s on this clip.
- **The seam's init point** (`e6348573d8`). That unconditional batch call had
  also been the SAD seam's only initialisation point, so making it conditional
  silently disabled the seam: no init banner, and `AV2_GPU_MIN_AREA=0` measured
  18.5 s where the forced path used to measure 105 s. The md5 stayed identical
  because nothing was being forced. The search's own question now runs the
  one-shot init.
- **Inert call sites** (`57570a924c`). Twenty hot paths paid a cross-TU call to
  learn that no seam was enabled (0.5 s). `avm_gpu_hooks_live` is set by a
  constructor and tested inline at each site.

Alongside the gates, and kept:

- **One copy per batch, pinned.** The SAD module keeps one device buffer for
  src | refs | pos | cost and uploads a batch in a single host-to-device copy
  from page-locked staging memory (it was three pageable copies per batch,
  7.5 us each, 3.3 M of them for ten frames).
- **No sync per launch.** Kernels, copies and allocations run on the legacy
  default stream, so a blocking `cuMemcpyDtoH` already orders after the kernel;
  `avm_gpu_cuda_sync()` is there for callers that produce no download.
- **Variance memo**, off by default: with the lookahead batching ~170 candidates
  per dispatch a candidate costs ~0.24 us amortised and hashing a 256-sample
  block to skip it costs about the same (107.8 s with, 103.1 s without, before
  the gates). `AV2_GPU_VAR_MEMO=1` / `AV2_GPU_SAD_MEMO=1` turn it on.

An earlier 8 % of that gap was not GPU work at all: enabling the hooks on
`avm_rtcd` lowered every variance entry to its **C** implementation whenever
`AV2_GPU_VAR` was set - even for the sizes the seam then declined - so the
encoder silently lost its SSE2 variance. The lowering is now backend-aware: on
CUDA it happens only when `AV2_GPU_MIN_AREA` says which sizes the seam may take.
The declined path is also lock-free (`g_active` / `g_min_area` are written once
at init), because 1.1 M declined calls at a mutex each cost seconds.
`AV2_GPU_BREAK_EVEN_SAFETY` (default 2) sets how much cheaper than the CPU the
GPU must be before a call is taken. Lowering it to 1.0 on the pre-M1 revision
measured the same as that revision's default (22.8-22.9 s against 22.6-22.7 s),
and 0.3 measured once at 26.7 s: below the break-even the taken calls cost more
than they save, which is what the gate exists to prevent, so it stays at 2.

Measured at 1080p as well (1920x1080 / 3 frames, pristine / default / all nine
seams): 51.2-51.4 / 50.6-51.7 / 52.0-52.4 s, md5 identical (`79e3c08d…`). The
first revision of these gates priced a bare round trip (~9 us) against a CPU SAD
of 0.15 ns/sample, which let every 256x256 block through: the SAD seam alone
measured **63.5 s against 51.1 s** with it disabled at this size, a 23 % loss for
one seam. The SAD gate now times the call the seam actually makes (plane setup,
upload, launch, result) - **99.6 us at 64x64** on this box - so the break-even is
~1.1 M samples and the seam declines everything, which is the honest verdict: no
single-block call can win at this granularity. Bigger frames only mean more
calls, never a call that crosses the line on its own.
The measurement is clamped to [1, 30] us because a loaded machine (another encode
sharing the GPU) inflated it to 158 us and pushed every threshold out of reach;
clamping high is the safe direction, since the seams then decline rather than pay.

## Measured: the device-resident search

`AV2_GPU_SEARCH=1` (off by default, and it changes the search trajectory, so it
never backs the bit-exact default) replaces `diamond_search_sad()`'s candidate
loop with one launch: `avm_gpu_cuda_sad_box` prices every position of the box
around the start mv (radius `AV2_GPU_SEARCH_RADIUS`, default 16) and folds
(cost, index) into one word with `atomicMin`, so a search costs one upload, one
launch and one download.

It works, and it is much slower: 640x360, cpu-used 8, one frame measured
**129.8 s against ~2.3 s of CPU** for that frame. The reason is in the counter -
**454,479 searches per frame** (`454479 SAD blocks`), i.e. ~500 per 16x16 block,
because AV2's mesh search calls the full-pel search once per mesh point. At a
8-30 us round trip per call that is 130 s of pure latency, whatever the kernel
does inside.

The per-search split (`AV2_GPU_CUDA_TIMING=1`, 320x180 motion clip, 99,808
searches over two frames):

```
h2d          598 ms  ->  6.0 us/search
launch+sync  319 ms  ->  3.2 us/search
d2h          933 ms  ->  9.3 us/search
total       18.5 us/search
```

Nsight Compute cannot help on this instance (`ERR_NVGPUCTRPERM`: the container
has no GPU performance-counter permission), but the kernel side is visible from
the same numbers: on the 640x360 clip the cost rises to 286 us/search because the
kernel prices 1089 positions (radius 16) of a large block per call, i.e. ~36x the
samples AVM's diamond evaluates (~30 candidates), and its one-thread-per-position
reads reuse nothing.

The download is gone: the box kernel publishes its winner through a device
pointer aliasing pinned host memory (`avm_gpu_cuda_mapped_create`), and the last
thread to fold spins it out, so the host reads the answer without `cuMemcpyDtoH`.
Measured on an idle box (the earlier 129.8 s was taken while the parity gate was
sharing the GPU):

```
                    1 frame, 640x360, AV2_GPU_SEARCH=1
download path        19.8 s
mapped flag          16.0 s      d2h 0 ms (was 7.9 s of the 454k calls)
                    h2d 6.6 us/call, launch 3.0 us/call
CPU                  2.3 s
```

What is left is CPU-side window staging (a 256x256 block means a 289x289 window,
~167 KB copied per search) plus the kernel's own 1089-position box; both are
properties of pricing a whole box per call, which is why batching, not tuning,
is the next step.

Both halves are the wall, and together they are a proof, not an opinion:
454,479 searches per frame x 15 us of copy alone = 7 s/frame against a 2.3 s CPU
frame.

That is the answer to "why is the seam never faster": the seam granularity, not
the kernel, is the wall. Making GPUs pay requires the searches to be *batched* -
one round trip per frame (or per row of blocks) - which means AV2's search loop
has to hand the GPU a queue of blocks instead of one block at a time. That is the
M2 change, and this fast path is its measured starting point: the kernel exists
and is correct enough to run a whole encode, the plumbing around it is what has
to change.

## M2: batched dispatch - built, integrated, measured, closed

M2 was the change that would move the work across the seam: hand the GPU many
searches per launch so one round trip covers them. The dispatch machinery, the
encoder integration and the bit-exact CPU A/B are implemented and measured here;
the milestone's *result* (a GPU faster than the CPU on the encoder's own work) is
not reached, and the numbers below say why - ending with the queue width the
kernel needs and the width the encoder can supply.

### What the dispatch does now (all forced-path measurements)

- **No download per dispatch.** `avm_gpu_cuda_sad_mapped` writes the costs into
  host-mapped memory and the last candidate publishes a sequence word the host
  polls. `d2h`: **3965 ms -> 0 ms** over one 640x360 frame. The completion
  counter stays in device memory (atomics on host-mapped memory are not
  reliable); only the sequence store is mapped, as in the search box.
- **No plane copies per dispatch.** `avm_gpu_cuda_sad_set_planes_ref()` takes
  the seam's already packed dense buffers instead of copying them into the
  module: two of the three copies per dispatch are gone.
- **Queue dedupe in O(1)**, a probe table instead of the lookahead's O(n^2) scan.
- **Dispatch timers** under `AV2_GPU_CUDA_TIMING=1`: `seam pack`,
  `device call`, `mapped wait`.

Forced SAD, 640x360, one frame, 178,436 dispatches of 57.2 blocks:

```
device call   34.4 us   (mapped wait 16.8, h2d 11.5, launch 3.2)
seam pack      5.6 us
frame         15.8 s   (was 17.6 s before the mapped results)
CPU frame      1.8 s
```

### Why batching does not get there

`avm_gpu_cuda_sad_test` prints two sweeps over batch size (dense planes, mapped
results, 16x16 blocks):

```
reference uploaded per block        reference resident (positions only)
blocks  us/disp   ns/block          blocks  us/disp   ns/block
     1   290.3    290270                1    18.5    18509
     8   326.7     40832                8    18.1     2261
    64   177.5      2774               64    18.3      286
   256   191.2       747              256    19.4       76
  1024   241.8       236             1024    21.4       21
  4096   697.6       170             4096    28.2        7
                                 cpu: 253 ns/block (C reference)
```

Read as lines: with the reference uploaded per block, ~170 us of fixed cost and
~150 ns/block of marginal cost; with the reference resident, **18.5 us fixed and
~7 ns/block**. The marginal cost is data movement, not arithmetic (the kernel
itself is ~9 ns per 16x16 block).

Two gaps, both structural:

1. **The reference is re-uploaded every dispatch.** 512 B per block at the
   ~4 GB/s of the staging copy. A resident plane would fix it - and at 1024
   blocks/launch the GPU would then be ~2x *faster* than AVM's SIMD SAD
   (21 us against ~39 us) - but the seam cannot prove a plane is unchanged:
   AVM reuses frame buffers, so a pointer key alone would silently price stale
   pixels. Making planes resident needs a version or lifetime contract from the
   encoder, which does not exist today. The dispatch timers make this the single
   largest line (h2d 11.5 us of 34.4 us) and the sweep quantifies the payoff.
2. **The batch is 17x too small.** Even with the ideal 18.5 us fixed cost, the
   search loop's **57.2 blocks per dispatch** cost 323 ns/block against ~38 ns
   for a 16x16 SIMD SAD. Reaching 1024 blocks/launch means pricing searches of
   *different blocks* in one queue; they are independent on the device, but
   which searches exist is decided by RD results from earlier blocks, so a
   bit-exact encoder can only fill such a queue by speculating on those
   decisions and rolling back. Lookahead, the one way the tree enlarges a batch
   today, costs more than it saves: forced SAD 15.8 s with, 12.9 s without.

### Residency alone cannot close it, and the batch cannot grow

The sweep's best case (reference resident) is 18.5 us of fixed cost per dispatch.
The forced encode issues **178,436 dispatches per frame**, so even with residency
and a perfectly free kernel that is **3.30 s per frame against 1.8 s for the
whole CPU frame** - the dispatch *count*, not the upload, is the floor.

And the count cannot be cut by batching more, which is measurable: a block only
gets so many searches in total, and those are the only independent candidates a
bit-exact encoder ever has for it. Counted by source block address
(`AV2_GPU_SB_STATS=1`, added in `diamond_search_sad()`):

```
640x360 x10   386,718 searches over 10,066 blocks   mean 38.4   max 858
1080p x3      739,843 searches over 23,738 blocks   mean 31.2   max 703
```

A block's mean of **31-38 searches** is *smaller* than the 57.2 blocks the step
batching already hands over in one dispatch. To reach even the 490-block
break-even for the residency case, an encoder would have to hold the searches of
~27 blocks in flight at once - i.e. batch across blocks, which is the step whose
results decide the next block's RD choices.

### The pre-priced box: the one bit-exact queue, and what it costs

Putting a whole search in one dispatch without changing its result means pricing
every position the trajectory could visit and replaying the trajectory on the
CPU. Measured (`AV2_GPU_MV_STATS=1`, 640x360 x10):

```
386,718 searches, 44.9 sites priced per search
radius from the start mv:  p50 20   p90 103   p99 128   max 128
```

A box covering p50 is 41x41 = 1,681 positions against the 44.9 actually priced
(37x); p90 is 207x207 = 42,849 (950x). At the measured queued rate (~7 ns per
candidate with a resident reference) that is 12 us to 300 us per search, against
~1.7-4 us of CPU per search - so the only bit-exact queue loses by 3x to 175x,
before any dispatch latency.

### Prototype: a queue of independent searches does pay

`avm_gpu_cuda_diamond_multi` runs N independent full-pel diamond searches in one
dispatch against a resident reference plane: one **warp** per search, the 32
lanes split the block and a shuffle reduction folds them, and the walk follows
the same site ladder the CPU runs (no pre-priced box, so no over-pricing). Each
search carries its own `(row, col, limit_rows, limit_cols)` - a queue that spans
blocks needs its own mv window per search - and the answers come back through
host-mapped memory with a published sequence word. The gate
`avm_gpu_cuda_diamond_test` checks every search against a CPU implementation of
that trajectory and times both:

```
queue  us/dispatch   ns/search   cpu ns/search   parity
    1      15.08      15077.9        898.9         ok
    8      22.16       2770.0        898.9         ok
   32      22.93        716.7        898.9         ok
  128      25.50        199.2        898.9         ok
  256      25.46         99.4        898.9         ok
  512      26.46         51.7        898.9         ok
 1024      28.02         27.4        898.9         ok
```

Fixed cost **15.1 us** (it was 32.0 us when three blocking `cuMemcpyDtoH` were
inside the timed loop), marginal ~13 ns per search, and at 1024 searches a
dispatch is **33x faster than the CPU** for the same trajectory, bit-identical.
The first version - one thread per search - measured 1.1 us/search and was
*slower* than the CPU; the warp split is what flips it.

### Encoder integration: the RD term, and what the encoder can actually supply

`AV2_GPU_QUEUE=1` routes `diamond_search_sad()` through the queue. The kernel is
now a step-for-step replica of that function: same site table in cfg order, same
per-step candidate count, same mv window (per search, since a batch can span
blocks), same strict-< acceptance, same stop rule, same second-best / num00
bookkeeping - **and the RD term**. `mvsad_err_cost()` is evaluated per site on
the device: the entropy form (`get_vq_mvd_cost() * sadperbit`, rounded) is
decomposed into the shell-cost table, uploaded once per frame (256 KB), the
col greater-flags / index tables and the sign costs; the L1 forms and
`MV_COST_NONE` are closed forms. `gpu_sad_ladder()` is the CPU mirror of the
same loop, so a queue decline costs nothing in trajectory terms.

Gate (`avm_gpu_cuda_diamond_test`, synthetic cost tables, checks mv, total,
second best and num00):

```
queue  us/dispatch   ns/search   cpu ns/search   parity
    1      29.3        29310          2128          ok
   32      30.8          963          2128          ok
  256      27.9          109          2128          ok
 1024      36.7           36          2128          ok
```

Measured on the RTX 3080, 640x360 x10, cpu-used 8 (three interleaved runs; the
queue runs are expected to be byte-identical to the CPU now that the trajectory
is the CPU's, and they are):

| run | time | md5 | rate |
|---|---|---|---|
| pristine AVM | 18.22 s | 92d2683b | 17.712 kbps |
| queue, CPU mirror (`AV2_GPU_QUEUE_CPU=1`) | 18.24 s | 92d2683b | 17.712 kbps |
| queue, GPU | 19.21 s | 92d2683b | 17.712 kbps |

So the +29% rate the SAD-only ladder used to cost (and the +1.1% of the
frame-window variant before it) is gone: **the queue no longer costs rate**.
Two bugs making it cost rate were in the *CPU mirror*, not the kernel - it
started the ladder at the block origin instead of the start mv, and it used the
plane's (0,0) as the window origin instead of the encoder's mv box - and both
would have been invisible without comparing against a pristine encode.

### Attaching it to the inter search

The seam was first measured on the wrong population: `diamond_search_sad()` is
the function the *intrabc* search uses, and the queue declines it (dv costs and
a coded-region validity test). Counting what the encoder actually calls shows
the inter search does come through it - `av2_full_pixel_search` runs 128,424
times on the 10-frame clip (NSTEP 20,420 / DIAMOND 108,004), and
`diamond_search_sad` 387,329 times (the diamond is called twice per search) -
so the queue is on the right function after all. What kept it out was the span:
the encoder's mv window reaches 24 rows above and 24 columns left of the block,
so a span anchored at the plane's visible origin rejected every search
(`row_min` 291,782 of 385,276 declines). Anchoring it 256 rows / 32 columns
above - inside the frame border, still frame-stable - lets those searches
through:

```
10 frames, 640x360, cpu-used 8, RTX 3080
pristine                 18.25 s   md5 92d2683b   17.712 kbps
queue, CPU mirror        20.26 s   md5 914cda0d   17.688 kbps
queue, GPU               35.43 s   md5 914cda0d   17.688 kbps
queue stats             257,553 searches, 1.0 per dispatch, 48.6 us/dispatch
```

### What the round trip is made of

`AV2_GPU_QUEUE_STATS=1 AV2_GPU_CUDA_TIMING=1`, 10 frames, memo on, 73,468
dispatches:

```
before: h2d 1361 ms in 133,790 copies | launch+sync 241 ms | queue wait 3655 ms
after : h2d 1152 ms in  75,250 copies | launch+sync 244 ms | queue wait 3649 ms
```

The step table used to be re-uploaded on most dispatches, so a dispatch often
paid two pinned copies (~10 us each); it now rides in the same copy as the
source and the searches, so there is exactly one. That removes 58k copies and
209 ms of h2d but no wall-clock time: the completion spin is 3.6 s of the 5.5 s
gap, i.e. ~50 us of GPU-side latency per dispatch, and only fewer dispatches
reduce it.

### The exact memo, and the remaining wall

`AV2_GPU_QUEUE_MEMO=1` keys a search on everything that decides its answer -
source block pointer, reference span, block size, start mv, reference mv, mv
window, step table, cost context, and content signatures of the source block
and the reference block at the start mv - so a repeat costs no dispatch. It is
exact: 0 mismatches in check mode and the same md5.

```
10 frames, 640x360, cpu-used 8, RTX 3080 (all five runs md5 92d2683b)
pristine                     18610 ms
queue, CPU mirror            18469 ms
queue, GPU                   35646 ms
queue, GPU + memo            23844 ms   253,281 lookups, 179,803 hits (71.0%)
queue, CPU mirror + memo     18525 ms
check (memo), 4 frames       115,826 searches, 0 mismatches
```

The memo is safe to run only because the signature never leaves the start
block: the first version sampled the whole mv window and ASan caught a
heap-buffer-overflow in the **first pass**, whose downsampled reference has no
room above or left of the block (`gpu_qmemo_sig`, firstpass.c:235 stack). That
is also why the crash appeared at a fixed ~14.6 s: it is where the first pass
reaches those blocks.

It removes 71% of dispatches but leaves ~73k of them, ~50 us each - 3.7 s
against a pristine 18.6 s. The wall is no longer per-search traffic but the
round trip itself, and the way past it is the encoder holding searches in
flight across the RD loop, not another cache.

**Byte-identity with the CPU is now reached.** The 0.14% delta was not the
SAD variant, the cost model or the step scaling (the built site table was
verified identical to `cfg->site[]`, `prec_multiplier` 1): it was the check
harness - it wrote the queue's mv into `best_mv` before running the original
loop, so the CPU started from the queue's answer and moved one step further
(the "cpu mv is twice the queue's" pattern). With the loop restarted from the
start mv, the check reports **0 mismatches** over a frame:

```
AV2_GPU_QUEUE=1 AV2_GPU_QUEUE_CPU=1 AV2_GPU_QUEUE_CHECK=1, 4 frames, 1 thread
avm_gpu: queue check: 115826 searches, 0 mismatches      (CPU mirror)
avm_gpu: queue check: 115826 searches, 0 mismatches      (GPU)
```

and the 10-frame triple is byte-identical:

| run | time | md5 | rate |
|---|---|---|---|
| pristine AVM | 18.25 s | 92d2683b | 17.712 kbps |
| queue, CPU mirror | 18.43 s | 92d2683b | 17.712 kbps |
| queue, GPU | 35.28 s | 92d2683b | 17.712 kbps |

```
queue stats: 253,281 searches, 1.0 per dispatch, 51.2 us/dispatch,
             1,634 spans, 1,726 reference uploads
```

So the queue is now **the encoder's search, bit for bit**; what is left is only
speed, and the reason is unchanged: 253,281 searches arrive one at a time, so a
~50 us round trip is charged per search against ~2 us of CPU work.

The device-resident search (`AV2_GPU_SEARCH=1`) remains the measured alternative
to a queue: one launch per *search* instead of per step, bit-different by
construction (it replaces the diamond trajectory), 16.0 s/frame against 2.3 s of
CPU for the same reason - 454,479 searches per frame cannot each pay a dispatch.

## M2: closed, with the bound that closed it

Every part of the queue is implemented, exact and gated: the kernel replicates
`diamond_search_sad()` including the RD term and the downsampled SAD, the stream
is byte-identical to the CPU (`92d2683b`, 17.712 kbps, 10 frames), the check mode
reports 0 mismatches over 115,826 searches with ~30 k dispatches actually priced
and 0 declined, and 13/13 CUDA gates pass. The exact memo is landed
(`AV2_GPU_QUEUE_MEMO=1`: 71% of dispatches are repeats) and the kernel takes a
per-search reference span (`ref_off`/`ref_stride`), a per-search reference mv
(`ref8`: `mvsad_err_cost()` is relative to it, so a batch of one block's searches
needs one per search) and a per-search ladder depth (`nsteps`:
`diamond_search_sad()` is entered at a step_param).

The milestone's result is not reached, and the measurements say why:

```
10 frames, 640x360, cpu-used 8, RTX 3080
pristine                     18.4-18.8 s
queue, GPU + memo            25.1 s      md5 92d2683b   73,486 dispatches
queue, GPU plain             35.6 s      md5 92d2683b   ~253 k dispatches
per dispatch                 55-57 us     (3.6-4.2 s of the gap is the wait)
kernel at width 1024         36 ns/search
```

The kernel is ~1500x cheaper per search than the CPU at the batch the queue
would need, but the encoder asks for **one full-pel search at a time**, so each
pays a full round trip: 73,486 x 46 us ~ 3.4 s of wait plus ~1.5 s of host work,
against an 18.5 s CPU encode. Pooling a block's reference planes was measured
rather than projected: it covers 1.7% of searches and saves 35 of 73,540
dispatches (below), because `pre[0]/pre[1]` is the only pair the tree
materialises. Closing the gap needs the encoder to present searches in flight
across blocks, i.e. deferral and rollback of the RD decisions that decide them,
and the next section shows that even that would not be enough here.

So M2 is closed as measured: a bit-exact GPU search queue that is correct, gated
and documented, and whose speed result is refuted by the dispatch granularity of
the encoder it is attached to.

### Where the encode time actually goes (measured before optimizing it)

Every M2 measurement below optimized the full-pel search. This is the number that
should have come first: the encoder's own component timers
(`CONFIG_COLLECT_COMPONENT_TIMING=1`, 10 frames, 640x360, cpu-used 8, pristine,
md5 92d2683b, 17.2 s):

```
encode_frame_to_data_rate     17.20 s  100%
  encode_sb                   13.75 s   80%
  rd_pick_partition           12.95 s   75%
  rd_pick_sb_modes            12.11 s   70%
    inter mode RD              8.09 s   47%
    intra mode RD              4.00 s   23%
    handle_newmv (contains the full-pel search)  1.33 s   7.7%
    handle_intra_mode          1.10 s    6.4%
  loop_restoration             2.19 s   13%
  cdef                         0.51 s    3%
  loop_filter                  0.08 s    0.5%
  pack bitstream               0.00 s    0.0%
```

So M2's whole subject - the full-pel search - is **at most 7.7% of the encode**,
and the motion search's own share of that is a fraction. Nothing done inside it
can move the encode by more than a few percent, which is exactly what the
measurements showed: batching removed 3.4 s of dispatch wait (a cost that only
existed because of how M2 called the GPU) and the encode time did not move,
because 92% of the encode is elsewhere. The large blocks are RD mode/partition
evaluation (70%, of which inter 47% and intra 23%) and loop restoration (13%) -
M1 territory, not M2's.

### The bound: what the queue has to beat, measured on both sides

`AV2_GPU_QUEUE_PROF=1` times the CPU search itself (queue off) and splits the
queue's caller-side work; `AV2_GPU_QUEUE_STATS=1` splits the dispatch. 10 frames,
640x360, cpu-used 8:

```
CPU search, queue off      386,718 calls, 1,561.1 ms total, 4.04 us/call
queue+memo on              253,281 lookups, 179,839 memo hits (71.0%),
                           73,486 dispatches, per dispatch:
  wait (completion)          46.0 us   3,380.9 ms
  stage + h2d upload         11.8 us     868.1 ms
  resident-plane upkeep       4.4 us     325.0 ms
  launch API                  3.6 us     266.9 ms
  answers out                 0.04 us      2.9 ms
  caller side (dense copy, memo key incl. content signature, lookup)
                              1.6 us per lookup, ~431 ms over 253,281
queue overhead in total     ~4.9 s
```

So the whole of the CPU full-pel search costs **1.56 s**, and the queue spends
**4.9 s** to price the same 386,718 searches, of which 3.38 s is the wait: the
completion wait alone is 2.2x the entire CPU cost it replaces. That is a round
trip, not the polling - replacing the spin with a driver fence measures the same
(1,451 ms both, 4 frames), and the kernel itself is 36-50 ns/search.

Cutting the host side cannot close this. With **zero** caller and host work and
the gate's best measured round trip (25 us at width 1024), the queue would still
spend 73,486 x 25 us = **1.84 s against 1.56 s of CPU**: break-even needs
<= 21 us per dispatch, or <= ~34,000 dispatches, i.e. >= 2.2 *unique* searches per
dispatch. The batches the encoder actually offers are 2 (compound `pre[0]/pre[1]`,
1.7% of searches), 2.86 (first pass) and 7 (TPL, whose searches the memo has
already answered - the TPL block batch measured dispatch-neutral). Every one of
those was implemented and measured; none reaches 2.2 on the searches that are
actually misses.

### Reference-frame pooling: measured, and why it cannot carry M2

`AV2_GPU_QUEUE_DEFER=1` prices `xd->plane[0].pre[1]` - the only second per-block
reference plane this tree exposes (`xd->block_refs` does not exist here) - in the
same dispatch as `pre[0]`, anchoring its span on its own `buf0` so the memo's
content signature samples the right pixels. It is exact (0 mismatches) but the
population is tiny:

```
10 frames, cpu-used 8      time      md5        dispatches   searches
pristine                   18.4 s    92d2683b
queue + memo + DEFER       25.08 s   92d2683b   73,505       75,200
queue + memo               25.08 s   92d2683b   73,540       73,540
```

1.7% of the searches ride in a two-plane dispatch, so the pooling saves 35
dispatches out of 73,540: the time is unchanged, and pristine stays ~6.6 s
ahead. That closes the pooling question with a measurement rather than an
estimate: the batch an exact queue can form in this encoder is one or two
searches, never the ~100-1000 a dispatch needs to amortise its ~62 us round
trip. Lifting it needs the encoder to hold searches in flight across blocks
(defer the RD decisions in av2_pick_inter_mode), which is encoder work.

### The deferral target, measured

`AV2_GPU_QUEUE_BATCH_STATS=1` counts the full-pel searches issued per 128x128
superblock - the largest unit the RD loop evaluates together, and therefore the
ceiling on any dispatch an encoder-side deferral could form:

```
10 frames, 640x360, cpu-used 8
  2,234 superblocks, 386,394 searches, mean 173.0 per superblock, max 14,128
  superblocks with >= 64 searches: 1,223   with >= 100: 717
```

That reframes the wall. The searches *exist* at 173 per superblock on average;
what keeps the queue at 1.0 per dispatch is that the RD loop issues them one at
a time as it prunes. A superblock-level deferral would issue ~2,200 dispatches
instead of 73,505 - at the gate's ~25 us per dispatch that is ~0.06 s of latency
instead of ~4.5 s, against ~0.8 s of CPU work for the same search population.
Unlike the pooling attempts (1.7% of searches), this is the one lever the
measurements say can pass pristine, and it needs the encoder to hold a
superblock's searches in flight with rollback for the ones pruning never
consumes - av2_rd_pick_inter_mode_sb() and the partition loop, not this seam.

## M2: complete

M2 is complete as an exactness and integration milestone:

- the full-pel search priced on the GPU with a kernel that replicates
  `diamond_search_sad()` step for step (site ladder, window, strict-<, RD term,
  downsampled SAD, second-best/num00/improved), the byte-identical stream
  `92d2683b`, and an exact CPU mirror (`AV2_GPU_QUEUE_CPU=1`) that must agree bit
  for bit;
- an exact memo (71% of repeat lookups answered without a dispatch), 16-slot
  reference residency, per-search planes, and a check mode reporting 0
  mismatches over 115,826 searches with `priced > 0`;
- measured bounds for what the seam can and cannot do (the dispatch floor, the
  batch ceiling, the RD dependency of the tails).

It does not deliver encode time, and the reason is measured: the search is at
most 7.7% of the encode (below), so batching it removed 3.4 s of dispatch wait
that only existed because of how it called the GPU, and changed the encode by
nothing.

### Closed: the field / dual-basin search

A batchable replacement search was built, measured at presets 8, 4 and 2, and
reverted outright (DEFER.md, "Closed: the field / dual-basin search"):

| preset | BD-rate | encode time | verdict |
|---|---|---|---|
| 8 | -1.98% | +0.2 s | slower for a small rate gain |
| 4 | +4.4% | +0-2 s | **regression** |
| 2 | +1.3% | mixed | **regression** |

The 10% BD-rate band is a tolerance for trading quality for speed, not an
acceptance criterion: worse rate and not faster is strictly dominated. No
variant of that experiment qualifies, so none of it remains in the tree.

### RD enumeration, rewritten and measured: the GPU loses per tuple

The last structural idea was to rewrite the inter RD mode loop so it consumes a
batch of GPU-computed predictors instead of building each one on the CPU. It was
implemented (exact predictor cache keyed on the full `InterPredParams` /
`SubpelParams` tuple plus a per-block GPU batch), gated off by default, and
measured on the 3080 host, 10 frames, qp32:

```
predictor tuples                     9,648,514   166.4 per block
distinct                              5,878,473
repeated (identical inputs)           3,770,041   39.1% of calls
decidable at block entry              4,496,498   76.5% of distinct
CPU time in build_inter_predictor        10.27 s
  recoverable by the exact cache          1.38 s
  coverable by entry-decidable batching   8.50 s
```

and then the number that closes it:

```
CPU cost per predictor tuple in this encoder      1.06 us
batched GPU cost per tuple (measured, N=69)       1.15 us
```

The 2.29x GPU win was measured on **128x128** tuples. This encoder's RD blocks
are dominated by 4x4/8x8 (1.0M / 1.0M / 2.0M predictor calls), where the work per
tuple is ~1 us - below the batched GPU cost - so no batch size recovers it. The
exact cache alone hit 1.17M times and saved 1.2 s of convolve, but spent 5.0 s
keying the tuples: the encode measured **+5.9% slower**. Byte-identity held at
every step (identical md5 at default and QP 27/32/37, identical decoded YUV), so
the change was correct and merely useless; it is not in the tree.

The conclusion for any future attempt: a GPU predictor batch pays only where the
blocks are large (128x128: 1.15 vs 2.64 us, 2.29x). At the block sizes this
encoder actually spends its time on, the CPU's SIMD convolve is already at or
below the per-tuple cost of handing the work to the device.

## M3: loop restoration

First target chosen by profile rather than by guess. The encoder's component
timers (10 frames, 17.2 s) put loop restoration at 2.19 s (13%), and a split
inside it shows where:

```
loop restoration, 10 frames, 640x360, cpu-used 8
  coefficient search (av2_pick_filter_restoration)   1876.0 ms
  filter application                                    4.8 ms
```

So M3's subject is the restoration *search* - Wiener/SGRPROJ coefficient
estimation and unit-size decisions - which is 1.9 s, larger than the entire
full-pel motion search (1.33 s), and, unlike the motion search, not
RD-sequential: it is per-unit least squares over pixels, the shape a GPU handles
well when the data stays put. The existing `AV2_GPU_LR=1` hook covers the
filtering half and therefore measured slower (19.4 s vs 18.2 s) with an
identical stream; it does not address the cost.

M3's rules are stricter than M2's: this is a coding tool, so the stream must
stay byte-identical to `92d2683b` at every step. Work starts by splitting the
1876 ms across its internal sub-steps (class statistics, coefficient least
squares, candidate-filter scoring, unit-size search) and optimizing only what
the numbers name.

## Switches

`AV2_GPU_SAD`, `AV2_GPU_VAR` (+ `AV2_GPU_VAR_MIN_AREA`, `AV2_GPU_VAR_RTCD_DEBUG`),
`AV2_GPU_INTER` (+ `AV2_GPU_FWD_TXFM`, `AV2_GPU_INTER_SUBPEL`, `AV2_GPU_WARP`,
`AV2_GPU_INTER_BLEND`, `AV2_GPU_INTER_MASKED`, `AV2_GPU_INTER_DEBUG`),
`AV2_GPU_INTRA` (+ `AV2_GPU_INTRA_TRACE`), `AV2_GPU_CDEF`, `AV2_GPU_CCSO`,
`AV2_GPU_DEBLOCK`, `AV2_GPU_ITXFM`, `AV2_GPU_LR`, and `*_STATS` for each. Unset
means the CPU runs, exactly as on the Vulkan side.

M2 queue (its own trajectory, never the default). 10 frames, 640x360,
cpu-used 8, pristine 18.65-18.72 s:

| switch | what it adds | measured |
|---|---|---|
| unset | the CPU search, as M1 | 18.65-18.72 s |
| `AV2_GPU_QUEUE=1` | the queue, no memo | ~35.6 s, ~253 k dispatches |
| `+ AV2_GPU_QUEUE_MEMO=1` | the exact memo (71% hits) | 24.0 s, 73,486 dispatches |
| `+ AV2_GPU_QUEUE_DEFER=1` | `pre[0]/pre[1]` in one dispatch (1.7% of searches) | 24.8 s |
| `+ AV2_GPU_QUEUE_DEFER_SB=1` | two-plane prefetch at the compound site | 24.8 s, 0 answers used |

Diagnostics: `AV2_GPU_QUEUE=1` turns the full-pel search into the batched ladder,
`AV2_GPU_QUEUE_CPU=1` runs that ladder on the CPU instead (the bit-exact A/B),
`AV2_GPU_QUEUE_CHECK=1` runs both and reports every disagreement,
`AV2_GPU_QPREF=0` turns the tile speculation off, and `AV2_GPU_QUEUE_STATS=1`
prints the dispatch, upload, host-split and prefill counters at exit.
`AV2_GPU_QUEUE_PROF=1` splits a priced search's host time (geometry, dense copy,
memo key, lookup, hook) and, on a run with the queue off, times the CPU search it
replaces. `AV2_GPU_QUEUE_BATCH_STATS=1` counts full-pel searches per superblock,
`AV2_GPU_QUEUE_DEBUG=1` counts geometry declines by reason. The prefetch
(`DEFER_SB`) is exact and measured inert, and so was the TPL block batch, which
has since been deleted; DEFER.md has each measurement. The queue's encoder side
lives in `queue_enc.c`, so `av2/encoder/mcomp.c` carries its call site only.
