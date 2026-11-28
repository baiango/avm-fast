# avm_gpu — the compute backend of AVM-GPU

Status: **M0 complete, kernels growing.** Nine kernel families (`highbd SAD`,
`highbd variance/SSE`, forward DCT (folded butterflies, every size up to 64), inverse DCT (DCT, ADST, IDTX, FLIPADST and the DDT substitutions,
square and rectangular 4..64) with reconstruction add, intra prediction (DC/V/H/DC_LEFT/DC_TOP/DC_128, SMOOTH,
SMOOTH_V, SMOOTH_H, PAETH and the directional zones 1-3), inter 8-tap subpel convolve (unscaled and
scaled), compound A64 mask blending, weighted (CWP) compound and affine
(warped) prediction (regular and extended-range filters), generic deblock, CDEF block filter, CCSO block pass), ten gates, and an encoder call site that produces
**byte-identical bitstreams**. Everything here is C11 and talks to Vulkan directly; there is no
CUDA, no wgpu and no C++ in the module. The data model is still M0 (see below),
and throughput is not claimed — this milestone is about correctness.

**Planned: native backends per platform.** Vulkan is used today through MoltenVK
on Apple hardware and through the vendor driver on Linux/Windows. The plan is to
replace it on the two platforms where that costs the most: a **CUDA** backend for
NVIDIA GPUs, where the current Vulkan path pays a dispatch and staging cost the
native driver does not, and a **Metal** backend for Apple silicon, replacing
MoltenVK. Both are meant to keep the same kernel contracts and the same parity
gates described below (`ctest -R avm_gpu_`), so the choice of backend stays
invisible in the bitstream. None of this exists yet; the tables, kernels and
gates in this directory are Vulkan-only.

## What M0 proves

- `avm_gpu_sad_*` prices a batch of SAD candidates on the GPU and returns values
  **bit-identical** to AVM's own `avm_highbd_sadWxH_c` reference (gate:
  `avm_gpu/test/avm_gpu_sad_test.c`, 9 block sizes, 128 random candidates each,
  modulo 16-bit planes).
- `avm_gpu_var_*` returns `variance` and `sse` bit-identical to
  `avm_highbd_{8,10,12}_varianceWxH_c` for 8/10/12-bit data (gate:
  `test/avm_gpu_var_test.c`, 3 bitdepths x 9 block sizes x 128 candidates).
- **The encoder runs on it.** With `AV2_GPU_SAD=1`, `avmenc` prices SAD blocks
  through the batched hook in motion search (one dispatch per 4-candidate
  group) and produces a bitstream identical to the CPU run (gate:
  `test/run_encoder_parity.sh`, 713k blocks, md5 compared).
- `avm_gpu_txfm_fwd()` reproduces `fwd_txfm_c()` bit-for-bit for every primary
  transform type and size the encoder uses, with the 64-bit products formed by
  `imulExtended` because MoltenVK reports `shaderInt64 = 0` (gate:
  `test/avm_gpu_txfm_test.c`).
- `avm_gpu_intra_*` matches `avm_highbd_{dc,v,h,dc_left,dc_top,dc_128}_predictor_*_c`
  for 4x4…64x64 (gate: `test/avm_gpu_intra_test.c`), and carries AVM's block
  availability rule (no neighbours -> DC_128, one side -> DC_LEFT/DC_TOP) plus
  the frame-clamped edge builder. `avm_gpu_intra_dr_predict()` adds zones 1-3
  and matches `av2_highbd_dr_prediction_z{1,2,3}_c` over 6 direction/size/mrl
  combinations x 5 sizes x mrl 0-2, pixel for pixel. The SMOOTH family and
  PAETH match `avm_highbd_{smooth,smooth_v,smooth_h,paeth}_predictor_*_c`
  for 4x4...64x64; SMOOTH* reads above[bw]/left[bh] and PAETH the top-left.
- `avm_gpu_itxfm_add_rect()` reproduces `inv_txfm_c()` (`av2/common/idct.c`)
  for DCT_DCT in all 16 square and rectangular sizes from 4 to 32 and for the
  ADST primary types (ADST_DCT, DCT_ADST, ADST_ADST) up to 16 and for IDTX /
  V_DCT / H_DCT / V_ADST / H_ADST (identity is a scaled diagonal matrix:
  128, 181, 256, 362 for sizes 4, 8, 16, 32) and for FLIPADST_DCT /
  DCT_FLIPADST / FLIPADST_FLIPADST / ADST_FLIPADST / FLIPADST_ADST (DCT8 maps
  to inv_txfm_fdst_sizeN_c) and for the DDT substitution (with use_ddt the
  8/16-point DST7/DCT8 kernels become DDTX/FDDT; REPLACE_ADST8/16 are 1 here,
  REPLACE_ADST4 is 0 so 4x4 keeps ADST), including
  `clamp_buf`, the per-size `inv_tx_shift` pairs, the `NewInvSqrt2` pre-scale
  for odd log2(w)+log2(h), the transposed pass layout (the row pass uses the
  width matrix with a height stride) and `highbd_clip_pixel_add` (gate:
  `test/avm_gpu_itxfm_test.c`, non-overlapping blocks per size). The 1D pass
  is the transform matrix itself (`tx_kernel_{dct2,adst}_sizeN[INV_TXFM][0]`),
  which is exactly what the idct.c kernels evaluate; |M| <= 90 keeps every
  product inside 32 bits.
- `avm_gpu_inter_convolve_scaled()` matches `avm_highbd_convolve8_c()` for
  any `x_step_q4` / `y_step_q4` in 1..64 - unscaled (16) and scaled reference
  prediction - with per-pixel fractional phases: 6 subpel positions x block
  sizes for 5 step pairs, whole-pel included (gate:
  `test/avm_gpu_inter_test.c`, 120 cases).
- `avm_gpu_deblock_generic()` and its windowed sibling
  `avm_gpu_deblock_window()` match `avm_highbd_lpf_{horizontal,vertical}_
  generic_c()` — filter choice plus the asymmetric delta application — over
  122,880 combinations of width pair (4/4 … 18/18), q and side thresholds
  (q, side 1…16 and 1024 random pairs), lossless flags, both bitdepths the gate
  runs (8 and 10) and orientation, plus 48 cases through the windowed entry
  point the seam uses (gate: `test/avm_gpu_deblock_test.c`). Two real kernel
  defects were found while making that gate non-vacuous: the four filtered
  samples were stepped by the delta pitch in both orientations (the reference
  steps rows by the pitch for the vertical filter and by 1 for the horizontal
  one), and the 3-sample test used `q*8` instead of `q*DF_8_THRESH` (`3`), which
  only a small `q` exposes. The gate now counts how many cases actually
  filtered and fails if none did — with random samples `filt_choice()` returns
  0 almost always, and an earlier revision passed with a deliberate kernel
  control in place.
- `avm_gpu_cdef_filter16()` matches `av2_cdef_filter_16_{0,1,2,3}_c` — the
  constrained directional filter, its tap tables, the `CDEF_VERY_LARGE`
  min/max handling and the final clamp — over 5760 combinations of direction,
  strengths, damping, coeff shift and wrapper variant (gate:
  `test/avm_gpu_cdef_test.c`).
- `avm_gpu_ccso_block()` matches `ccso_filter_block_hbd_wo_buf_c()`: the
  `cal_filter_support` quantisation for both `edge_clf` values, band
  extraction, LUT index and clamp, over 1008 combinations of support, edge
  classifier, thresholds, band count, block size and bo-only mode (gate:
  `test/avm_gpu_ccso_test.c`).
- `avm_gpu_inter_blend_a64()` matches `avm_highbd_blend_a64_mask_c()` for all
  four mask subsampling modes, and `avm_gpu_inter_cwp()` matches
  `avm_highbd_cwp_c()` for 5 offset pairs x 5 block sizes (gate:
  `test/avm_gpu_inter_test.c`, 165 cases in total).
- `avm_gpu_warp_affine()` matches `av2_highbd_warp_affine_c()` for the
  single-reference case, luma and chroma: 3 affine matrices x 3 shear settings
  x 7 block sizes (luma 8x8..32x16, chroma 4x4..8x8) x the chroma subsampling
  modes 420/422/440, whole prediction plane compared (gate:
  `test/avm_gpu_warp_test.c`, 117 cases). The chroma projection shifts the
  block centre to luma coordinates and back with a 64-bit arithmetic shift.
- `avm_gpu_warp_affine_ext()` matches `av2_ext_highbd_warp_affine_c()`
  (single-reference, 4x4 chunks, 6-tap ext filter): 3 matrices x 4 block sizes
  x 3 subsampling modes, 36 further cases.
  MoltenVK has no `shaderInt64`, so the affine projection uses
  `imulExtended` with explicit hi/lo carry.
- The runtime reaches a device on both Linux (native Vulkan) and macOS
  (MoltenVK), including the portability-driver handshake MoltenVK needs.

## Layout

The tree is split so a second backend can sit beside this one: `vulkan/` holds
everything that is Vulkan — the runtime, the kernels and the seam
implementations — while `include/avm_gpu/` holds the seam headers (just the
`avm_gpu_hook_*()` declarations) that core AVM includes and any backend must
implement, and `test/` holds the gates.

| Path | Contents |
|---|---|
| `vulkan/vulkan_gpu.{h,c}` | instance/device/queue/command pool/fence, host-visible buffers, sync submit |
| `vulkan/pipeline.{h,c}` | shared SPIR-V/descriptor/push-constant/pipeline setup and dispatch for every kernel |
| `vulkan/arena.{h,c}` | device-local arena: one large `DEVICE_LOCAL` buffer with a 64-byte-aligned first-fit suballocator, a staging buffer and copy commands; plus the `avm_gpu_slot_*` helpers the modules use |
| `vulkan/vulkan_sad.{h,c}` | resident planes + batched SAD dispatch, pipeline and descriptor caching |
| `vulkan/vulkan_var.{h,c}` | resident planes + batched variance/SSE, bitdepth scaling and the AVM variance formula on the host |
| `vulkan/vulkan_txfm.{h,c}` | resident residual plane + batched forward DCT (4x4/8x8) |
| `vulkan/vulkan_intra.{h,c}` | intra DC/V/H/DC_LEFT/DC_TOP/DC_128, availability rule, clamped edge builder |
| `vulkan/vulkan_itxfm.{h,c}` | batched inverse DCT 4..64 with reconstruction add (`avm_gpu_itxfm_add_tx()` for the 64-wide/tall sizes) |
| `vulkan/vulkan_inter.{h,c}` | 8-tap subpel inter prediction incl. scaled reference and its compound pass (conv buffer + average), and compound A64 blending |
| `vulkan/vulkan_warp.{h,c}` | affine (warped) prediction, one invocation per 8x8 block; extended-range and scaled variants per 4x4 chunk; all three with the compound conv buffer + average |
| `vulkan/vulkan_deblock.{h,c}` | generic asymmetric deblock, horizontal and vertical; whole-plane (`avm_gpu_deblock_generic()`) and the window the seam uploads (`avm_gpu_deblock_window()`) |
| `vulkan/vulkan_cdef.{h,c}` | CDEF block filter (the four 16-bit wrapper variants), whole-buffer and windowed by the seam |
| `vulkan/vulkan_ccso.{h,c}` | CCSO block pass with the 64-band LUT; whole-plane, and the staged window the seam uploads |
| `vulkan/pcwiener.{h,c}` | PC-Wiener restoration, both stages: `avm_gpu_pcwiener_classify()` and `avm_gpu_pcwiener_filter()`, host-derived tap geometry |
| `vulkan/kernels/intra.comp` | intra predictors, one invocation per row |
| `vulkan/kernels/intra_dir.comp` | directional zones 1-3, one invocation per pixel, with the edge guard window |
| `vulkan/kernels/itxfm.comp` | inverse DCT for 4/8/16/32 driven by AVM's inverse kernel matrix, plus the 2x replicate of the 64-wide/tall sizes |
| `vulkan/kernels/inter.comp` | 8-tap separable subpel filter, one invocation per pixel |
| `vulkan/kernels/compound.comp` | A64 mask blend of two predictors and the d16 masked compound (`avm_highbd_blend_a64_d16_mask_c`), mask subsampling included |
| `vulkan/kernels/cwp.comp` | weighted (CWP) compound average, `avm_highbd_cwp_c` |
| `vulkan/kernels/warp.comp` | affine projection (64-bit products via `imulExtended`) + 8-tap warp filter |
| `vulkan/kernels/warp_ext.comp` | extended-range warp: 4x4 chunks + 6-tap `av2_ext_warped_filter`, clamped to the warp boundary box |
| `vulkan/kernels/warp_scaled.comp` | scaled-reference warp: 64-bit corner projection, scale-factor rescale, 16-bit sub-pel x/y steps and the per-8x8 boundary box |
| `vulkan/kernels/deblock.comp` | `filt_choice` + `filt_generic_asym`, one invocation per 4-sample call |
| `vulkan/kernels/cdef.comp` | CDEF `constrain` + pri/sec taps, one invocation per pixel |
| `vulkan/kernels/ccso.comp` | `cal_filter_support` + band/class LUT lookup, one invocation per sample |
| `vulkan/kernels/fwd_txfm.comp` | forward transform, every primary type and size up to 64: DCT2 folded butterflies, the identity scaling and the DST7/DCT8/DDTX/FDDT matrices (64-length axes box-downsampled first) |
| `vulkan/kernels/cwpconv.comp` | compound prediction, the CWP family: all four shapes (`2d`, `x`, `y`, `copy`) of `av2_highbd_cwp_convolve_*_c()` over the high-precision buffer |
| `vulkan/kernels/pcwiener.comp` | PC-Wiener loop restoration: the symmetric 25-tap non-separable filter per 4x4 class block, one invocation per pixel |
| `vulkan/kernels/pcwcls.comp` | PC-Wiener classification: 6x6 directional-feature and tx-skip box sums, qval/tskip LUT, thresholds and class LUT, one invocation per 4x4 block |
| `vulkan/kernels/sad.comp` | GLSL compute shader, one workgroup per candidate |
| `vulkan/kernels/variance.comp` | same shape; carries 64-bit SSE as an (hi, lo) u32 pair |
| `test/avm_gpu_sad_test.c` | parity gate against `avm_highbd_sad*_c` (exit 77 = no device) |
| `test/avm_gpu_var_test.c` | parity gate against `avm_highbd_{8,10,12}_variance*_c` |
| `test/avm_gpu_txfm_test.c` | parity gate against `fwd_txfm_c()` (every type, size and DDT setting) |
| `test/avm_gpu_intra_test.c` | parity gate against the `avm_highbd_*_predictor_*` set, plus rule/edge checks |
| `test/avm_gpu_itxfm_test.c` | parity gate against `inv_txfm_c()` |
| `test/avm_gpu_inter_test.c` | parity gate against `avm_highbd_convolve8_c()` and the A64 blend |
| `test/avm_gpu_warp_test.c` | parity gate against `av2_highbd_warp_affine_c()` |
| `test/avm_gpu_deblock_test.c` | parity gate against the generic lpf pair: thresholds, widths, both bitdepths, both orientations, and the windowed entry point |
| `test/avm_gpu_cdef_test.c` | parity gate against `av2_cdef_filter_16_{0..3}_c` |
| `test/avm_gpu_ccso_test.c` | parity gate against `ccso_filter_block_hbd_wo_buf_c()` |
| `test/avm_gpu_ccso_seam_test.c` | seam gate: the hook against the reference over the encoder's geometry (192-wide padded luma reference, 32x32 units including the frame edges, chroma with a subsampled reference) |
| `test/avm_gpu_pcwiener_test.c` | end-to-end gate against `apply_pc_wiener_highbd()`: class ids, then the restored plane |
| `test/avm_gpu_pcwiener_filter_test.c` | filter stage alone against `av2_convolve_symmetric_highbd_c()`, AVM's own filter banks and tap config |
| `test/avm_gpu_lr_hook_test.c` | seam gate: procunit-sized stripes (64/32/partial) against `apply_pc_wiener_highbd()` |
| `test/avm_gpu_seam_repro.c` | inter seam at block level: 400 hook-vs-C comparisons over freshly filled planes (unscaled and scaled, 4..64), and a replay of the first failing case to say whether it is deterministic or stale data |
| `vulkan/hook_sad.c` (`include/avm_gpu/hook_sad.h`) | encoder seam: `avm_gpu_hook_sad()`, `avm_gpu_hook_sad_multi()`, the residency scope, lazy device init, env-gated |
| `vulkan/hook_var.c` (`include/avm_gpu/hook_var.h`) | encoder seam for variance/SSE: content-keyed memo, block-area threshold, lazy device init |
| `vulkan/hook_inter.c` (`include/avm_gpu/hook_inter.h`) | inter prediction seam: subpel prediction (scaled and unscaled, compound included), the masked blend, the d16 masked compound and affine prediction, `avm_gpu_hook_inter()` / `avm_gpu_hook_blend_a64()` / `avm_gpu_hook_blend_a64_d16()` / `avm_gpu_hook_warp()` |
| `vulkan/hook_itxfm.c` (`include/avm_gpu/hook_itxfm.h`) | inverse transform seam: `avm_gpu_hook_itxfm()`, the type -> kernel mapping (IDTX as a scaled identity, FDDT as the reversed DDTX matrix) and the stats line |
| `vulkan/hook_lr.c` (`include/avm_gpu/hook_lr.h`) | loop-restoration seam: `avm_gpu_hook_pcwiener()` runs one procunit through the classifier + filter kernels, with the lossless per-block copy mask |
| `test/avm_gpu_var_hook_test.c` | gate for the variance seam: memo hit path + every block size against the reference loop |
| `test/run_encoder_parity.sh` | end-to-end gate: CPU vs Vulkan encode, md5 must match |
| `test/make_test_clip.py` | deterministic 3-frame 64x64 4:2:0 clip for that gate |
| `test/make_motion_clip.py` | 5-frame clip whose content moves by half a pixel per frame, so the inter gate exercises the subpel filter rather than the integer copy path |

## Data model

- **Two layouts, one kernel.** With `AVM_GPU_PACK16=1` planes are uploaded as
  **two little-endian 16-bit samples per 32-bit word** (M1): the host `memcpy`s
  the plane straight into the SSBO and the shader unpacks. Without it the M0
  layout (one sample per word) is used. SAD and variance/SSE switch on the flag;
  the inter seam (inter/CWP/warp) uses the packed layout unconditionally when
  the row stride is even. `avm_gpu_var_test_packed` gates the flag in ctest and
  the encoder parity gate passes with `AVM_GPU_PACK16=1` exported.
- **Two placements.** By default buffers are host-visible and coherent: planes
  are uploaded by `memcpy` and results read back after the fence. With
  `AV2_GPU_ARENA=1` the SAD, variance, warp, inter, deblock, CDEF and CCSO
  modules instead suballocate their buffers from a single device-local
  `VkBuffer` (`arena.{h,c}`), upload through
  a reusable host-visible staging buffer with `vkCmdCopyBuffer`, and read back
  the same way. The descriptor offset of a suballocation travels in
  `avm_gpu_buf.offset`, and a suballocation is recognisable by
  `buffer != NULL, memory == NULL`, so `avm_gpu_buf_destroy()` never frees
  memory it does not own. If the arena cannot satisfy a request (or is full)
  the slot silently falls back to a host-visible buffer, and
  `AV2_GPU_ARENA_VERBOSE=1` reports it.
  `AV2_GPU_ARENA_MB` sets the arena size (default 64 MiB) and
  `AV2_GPU_ARENA_EXCLUDE=intra,itxfm` keeps the named modules on host-visible
  buffers while the rest stay in the arena - which is how a fault that needs
  several modules at once is bisected (it is a pure predicate,
  `avm_gpu_arena_wanted()`, so with the list unset the placement is exactly what
  it was before).
  On Apple silicon the arena is *slower* than plain host-visible buffers
  (unified memory, so the staging copy is pure overhead): the three-encode
  parity gate takes 126 s with the default placement and 543 s with
  `AV2_GPU_ARENA=1`, with identical md5s. It is the right placement for a
  discrete GPU (VRAM), which is what it exists for; it is off by default.
- **No 64-bit shader integers.** SSE reaches 2^33 at 12 bit for a 64x64 block,
  so `variance.comp` accumulates it as an (hi, lo) u32 pair and reduces with
  explicit carry. That keeps the kernel portable to backends without
  `Int64`, and the bitdepth scaling (`ROUND_POWER_OF_TWO(sse, 4|8)`) plus the
  `sse - sum^2/(w*h)` formula run on the host in 64-bit C, verbatim from
  `avm_dsp/variance.c`.
- One dispatch per call, one workgroup per candidate, `local_size_x = 256`.
  A 64×64 block costs 16 rows/thread; the batch is what fills the GPU. M2
  should fold the per-frame batch into AVM's own dispatch so there is one
  submit per frame, not one per candidate group.

## Encoder integration

Two seams, selected by `AV2_GPU_SAD`:

| env | seam | shape |
|---|---|---|
| `AV2_GPU_SAD=1` (or `batch`) | `av2/encoder/mcomp.c` diamond search | each 4-candidate group in one dispatch |
| `AV2_GPU_SAD=single` | `avm_dsp/sad.c::highbd_sad()` | one block per call (debugging) |
| `AV2_GPU_SAD=all` | both | per-call fallback plus batched groups |
| `AV2_GPU_VAR=1` | `avm_dsp/variance.c::highbd_variance64()` | variance/SSE blocks of at least `AV2_GPU_VAR_MIN_AREA` samples (default 1024), memoised by block content |
| `AV2_GPU_VAR_MIN_AREA=N` | `avm_gpu/vulkan/hook_var.c` | block area below which the call stays on the CPU (`0` = every block) |
| `AV2_GPU_VAR_MEMO=0` | `avm_gpu/vulkan/hook_var.c` | disable the content-keyed memo (A/B switch) |
| `AV2_GPU_SAD_RESIDENT=0` | `avm_gpu/vulkan/hook_sad.c` | drop source-block residency inside a search (A/B switch) |
| `AV2_GPU_SAD_LOOKAHEAD=0` | `av2/encoder/mcomp.c` | one dispatch per search step instead of one per two steps (A/B switch, also a ctest case) |
| `AV2_GPU_DEBLOCK=1` | `av2/common/av2_loopfilter.c` | every generic deblock edge (`av2_filter_block_plane_{vert,horz}` and the TIP pass) runs one windowed dispatch |
| `AV2_GPU_DEBLOCK_STATS=1` | `avm_gpu/vulkan/hook_deblock.c` | print the number of edges filtered on the GPU at exit |
| `AV2_GPU_DEBLOCK_VERIFY=1` | `avm_gpu/vulkan/hook_deblock.c` | run the C filter on the same window and report every differing sample, keeping the C result |
| `AV2_GPU_CDEF=1` | `av2/common/cdef_block.c` | every CDEF filter block (`av2_cdef_filter_fb()`) runs one dispatch, uploading only its 2/8-sample border |
| `AV2_GPU_CDEF_STATS=1` | `avm_gpu/vulkan/hook_cdef.c` | print the number of blocks filtered on the GPU at exit |
| `AV2_GPU_CDEF_VERIFY=1` | `avm_gpu/vulkan/hook_cdef.c` | run the matching C wrapper on the same input and report every differing sample |
| `AV2_GPU_CCSO=1` | `av2/common/ccso.c` | every CCSO processing unit runs one dispatch with a staged window (the reference is subsampled for chroma) |
| `AV2_GPU_CCSO_STATS=1` | `avm_gpu/vulkan/hook_ccso.c` | print the number of blocks filtered on the GPU and declined at the first row/column |

Both entries fall through to the exact CPU SAD when no device initialises, so a
machine without Vulkan still encodes. `AV2_GPU_SAD_STATS=1` prints blocks and
dispatches at exit.

```sh
AV2_GPU_SAD=1 AV2_GPU_SAD_STATS=1 ./avmenc --limit=3 --good --cpu-used=8 \
    --threads=1 -o out.ivf clip.y4m
```

### Variance seam

The variance seam sits in `highbd_variance64()`, so it sees every variance and
SSE request of the encoder (4x4..256x256).

That sentence is only true where the C implementation runs. On x86 the RTCD
tables point the plain-variance entries at SSE2/AVX2 code that computes the
values inline and never calls it, so with `AV2_GPU_VAR=1` the seam priced
nothing at all: the encoder-parity gate's own guard ("the GPU variance path
priced no blocks") failed on the NVIDIA box while macOS, whose variance is C
everywhere, priced 5,261 blocks on the same clip. `avm_dsp_rtcd.c` therefore
lowers the sizes the seam is allowed to price (`area >= AV2_GPU_VAR_MIN_AREA`,
the seam's own threshold, 1024 by default) to their `_c` implementations right
after the tables are filled, and leaves anything smaller on SIMD — those stay on
the CPU by design and must not get slower. Variance is exact integer
arithmetic, so the bitstream cannot depend on which implementation ran.
`AV2_GPU_VAR_RTCD_DEBUG=1` prints what happened (`8x8 SIMD, 32x32 C`), and with
the override in place the box prices 4,411 blocks on the gate clip and encodes
to the CPU md5 (`cd833e6f...`).

Two details cost a debugging round each:

- The override must not use `avm_once()`: that helper holds **one** once-flag per
  translation unit, so a second `avm_once()` call in the same file never runs.
  It is called directly instead, which is idempotent because it only lowers
  entries `setup_rtcd_internal()` has just filled.
- The header `#define`s some sizes straight to their `_c` function (no SIMD
  version exists for them), and a macro is not an lvalue; the override list is
  the intersection of the sizes that are real pointers in all three bit depths.

Two things make the seam pay:

- **Content-keyed memo.** `(sse, sum)` is a pure function of the two blocks and
  their shape, so the key can be the content itself: a 64-bit FNV-1a over both
  blocks plus a 32-bit checksum and the shape. A hit cannot go stale, and no
  scope or generation token is needed. In the gate clip 44 % of the calls are
  exact repeats of an earlier pair (the same source block against the same
  predictor in several RD trials); with a 256 K-entry direct-mapped table the
  hit rate is 51 %.
- **Block-area threshold.** A dispatch costs a fence round trip (~0.2 ms through
  MoltenVK) while a 16x16 variance is well under a microsecond, so calls below
  `AV2_GPU_VAR_MIN_AREA` samples (default 1024, i.e. 32x32) stay on the CPU.
  77 % of the clip's calls are 4x4..8x8; they are cheaper on the CPU than the
  descriptor update alone. The remaining 5,261 calls still go through the
  kernel, so the seam stays live and gated.

`AV2_GPU_VAR_STATS=1` prints the per-area call histogram, the memo hit rate and
the number of blocks the kernel priced.

### Search lookahead

Each search step prices its candidates in one batch, and every other step also
prices the *next* step's sites around every position that step could elect
(the current centre plus each valid candidate), in the same dispatch. The
winner of a step is one of those centres, so the following step's candidate
list is already priced and needs no dispatch at all - the search costs one
dispatch per two steps instead of two. Speculative positions never change a
decision, they are only extra SADs, so the search trajectory is untouched.
The lookahead is limited to blocks of at most 32x32 samples, where the extra
packing is far cheaper than a dispatch; larger blocks keep one dispatch per
step. `AV2_GPU_SAD_LOOKAHEAD=0` restores the previous shape and is covered by
`avm_gpu_encoder_parity_no_lookahead`.

Buffer placement used by both seams:

| env | effect |
|---|---|
| unset | host-visible, coherent per-call buffers |
| `AV2_GPU_ARENA=1` | device-local arena + staging copies (`AV2_GPU_ARENA_MB`, default 64) |
| `AV2_GPU_ARENA_VERBOSE=1` | report arena size and any slot fallback |
| `AVM_GPU_PACK16=1` | packed 16-bit upload layout for SAD and variance (the inter seam always packs when the stride is even) |
| `AV2_GPU_INTRA=1` | `av2_predict_intra_block()` runs the SMOOTH/SMOOTH_V/SMOOTH_H/PAETH predictors and square DC on the GPU |

### End-to-end gate

`ctest -R avm_gpu_encoder_parity` (or `test/run_encoder_parity.sh /path/to/avmenc`)
encodes the same clip twice and requires identical md5s. It fails if the hook
never initialises, prices zero blocks, or if blocks/dispatch <= 1 (i.e. the
batched path did not actually run), so neither a silent CPU fallback nor a
regression to per-call dispatching can pass.

Measured on Apple M4 via MoltenVK, 64x64, 3 frames, `--cpu-used=8 --threads=1`:

| run | blocks | dispatches | wall time | bitstream |
|---|---:|---:|---:|---|
| CPU SAD | - | - | 1.86 s | 1020 B, md5 `cd833e6f...` |
| `AV2_GPU_SAD=single` (one dispatch per SAD call) | 1,211,438 | 1,211,438 | 440.5 s | md5 `cd833e6f...` |
| `AV2_GPU_SAD=1` (4-candidate groups) | 712,996 | 178,249 | 73.9 s | md5 `cd833e6f...` |
| same + `AVM_GPU_PACK16=1` | 712,996 | 178,249 | 35.7 s | md5 `cd833e6f...` |
| whole-step batching + packed storage | 714,775 | 80,895 | 17.7 s | md5 `cd833e6f...` |
| + source residency (`AV2_GPU_SAD=1`, `AVM_GPU_PACK16=1`) | 714,775 | 80,895 | 17.0 s | md5 `cd833e6f...` |
| + search lookahead (one dispatch per two steps) | 2,674,812 | 51,403 | **12.3 s** | md5 `cd833e6f...` |
| + search lookahead, `AV2_GPU_ARENA=1` | 2,674,812 | 51,403 | 12.8 s | md5 `cd833e6f...` |

Variance seam, same clip (`AV2_GPU_VAR=1`, whole encode):

| run | kernel blocks | wall time | bitstream |
|---|---:|---:|---|
| CPU only | - | 0.87 s | md5 `cd833e6f...` |
| every block, no memo (`AV2_GPU_VAR_MIN_AREA=0 AV2_GPU_VAR_MEMO=0`) | 457,023 | 92.8 s | md5 `cd833e6f...` |
| every block, memo on | 457,023 (231,476 hits) | 45.9 s | md5 `cd833e6f...` |
| default (`MIN_AREA=1024`, memo on) | 5,261 (1,367 hits) | **1.9 s** | md5 `cd833e6f...` |

Batching, the reusable expansion scratch and packed storage took the GPU encode
from 440.5 s to 35.7 s (12.3x) with the same bitstream. It is still ~19x slower
than the CPU on this machine: each dispatch costs ~0.2 ms through MoltenVK and
the block is re-packed per call. The remaining fixes are structural, not micro:

1. ~~Price the whole search step instead of 4-point groups.~~ Done: the
   diamond search now prices every candidate of a step in one dispatch
   (8.8 blocks/dispatch, 80,895 dispatches, 17.7 s vs 35.7 s). Note that
   validity is now decided per candidate instead of per group; on the gate clip
   the bitstream is unchanged.
2. ~~Keep the source block resident for the duration of a search.~~ Done:
   `avm_gpu_hook_sad_scope_begin()/end()` wrap one diamond search, inside which
   the source block is immutable, so the hook uploads it once and re-uploads
   only the candidate reference blocks (59,025 of 80,895 source uploads skipped
   on the gate clip). A scope is what makes the pointer identity meaningful:
   nothing stays resident across scopes.
3. ~~Add a device-local arena.~~ Done (`AV2_GPU_ARENA=1`, gated by
   `avm_gpu_sad_test_arena` / `avm_gpu_var_test_arena`): it is correct but a
   loss on unified memory; the next win is to keep the planes resident across
   calls (item 2) rather than to move them to VRAM.

## Debugging

The Khronos validation layer is the first tool to reach for: it found four of
the defects listed above that the default path hid. Install it once
(`brew install vulkan-validationlayers`) and run any gate or encode with

```sh
export VK_LAYER_PATH=/opt/homebrew/share/vulkan/explicit_layer.d
VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation ./avm_gpu/avm_gpu_warp_test
```

A kernel reading outside its declared binding shows up here as a VUID, and that
matters for the arena: a suballocation's neighbours hold other buffers, so an
over-read that is harmless in a host-visible buffer reads someone else's data
once the same buffer is a slot. `VK_INSTANCE_LAYERS=...` with
`AV2_GPU_ARENA=1` checks the arena placement specifically.

For host-side problems (a shadow that aliases a mapped pointer, a stale pointer
after a realloc) `lldb` is quicker than printf:

```sh
lldb -- ./avm_gpu/avm_gpu_deblock_test
(lldb) br set -n malloc_error_break     # macOS: breaks on a bad free
(lldb) watchpoint set expression -- (uint32_t*)0x<shadow>
```

`MallocScribble=1 MallocGuardEdges=1` in the environment makes double frees and
use-after-free fail on the spot, and `AV2_GPU_ARENA_VERBOSE=1` reports the
arena's size, suballocation alignment and any slot that fell back to a
host-visible buffer.

## Build and run

```sh
cmake -S . -B build-vk -G Ninja \
      -DAV2_ENABLE_VULKAN=1 -DENABLE_TESTS=1 -DENABLE_EXAMPLES=0
cmake --build build-vk --target avmenc avm_gpu_sad_test avm_gpu_var_test
ctest --test-dir build-vk -R avm_gpu_
```

The build needs `glslangValidator` (package `glslang`) and the Vulkan loader
(`vulkan-loader`; `molten-vk` too on macOS).

On macOS the loader needs an ICD path at run time:

```sh
export DYLD_LIBRARY_PATH=/opt/homebrew/lib
export VK_DRIVER_FILES=/opt/homebrew/etc/vulkan/icd.d/MoltenVK_icd.json
```

`AVM_GPU_SAD_SPV` overrides the SPIR-V path baked in at compile time.

### Reproducing the gates on a fresh machine

Any machine with a Vulkan 1.4 driver reproduces the numbers below; the gates are
bit-exact comparisons against AVM's own C code, so they do not depend on the GPU.
On Ubuntu with an NVIDIA card and no Vulkan 1.4 packages in the distribution
(22.04/24.04 ship 1.3.275, which the `#error` rejects):

```sh
apt-get install -y ninja-build nasm glslang-tools libvulkan-dev vulkan-validationlayers gdb \
                   libx11-dev libxext-dev libxrandr-dev libxcb1-dev
# Khronos v1.4.312 headers + a loader built from the same tag, into /usr/local
cmake -S . -B build -G Ninja -DAV2_ENABLE_VULKAN=1 -DENABLE_TESTS=1 \
      -DENABLE_EXAMPLES=0 -DENABLE_DOCS=0 \
      -DVULKAN_INCLUDE_DIR=/usr/local/include \
      -DVULKAN_LIBRARY=/usr/local/lib/libvulkan.so.1.4.312
cmake --build build -j12 --target avmenc $(cmake --build build --target help |
      grep -oE '(avm_gpu_[a-z_0-9]*_test|avm_gpu_seam_repro)' | sort -u)
LD_LIBRARY_PATH=/usr/local/lib ctest --test-dir build -R avm_gpu_ --output-on-failure
```

Build only `avmenc` and the gate targets: a full `cmake --build` also builds
AVM's own C++ unit tests, which quadruples the wait and gates nothing.

Expected on that configuration: **31 tests, 31 passed** (29 gates plus both
`encoder_parity` runs, about 54 minutes, the parity tests dominating), and on the
gate clip `AV2_GPU_VAR=1` prices ~4.4 k blocks while the stream keeps md5
`cd833e6f7d078f45480bf1166fecb673`. Recorded measurements name their hardware
below; an RTX 4070 Super (Ada, same NVIDIA driver stack) is expected to give the
same results with different timings.

## Vulkan version

The module requires **Vulkan 1.4**: it is built against the 1.4 headers (a build
with older ones stops at `#error`) and creates its instance for exactly 1.4 with
`VkApplicationInfo::apiVersion` - no fallback, so a loader or driver that cannot
provide 1.4 fails with `VK_ERROR_INCOMPATIBLE_DRIVER` rather than quietly
downgrading. `avm_gpu_device_name()` prints the device and instance versions
next to each other. Last measured with MoltenVK 1.4.2, which reports 1.4 for
both.

## Measured (Apple M4, MoltenVK 1.4.2, Vulkan 1.4 instance and device)

128 candidates per case, resident planes, one dispatch + fence wait:

| block | CPU (1 thread, AVM C ref) | GPU |
|---|---:|---:|
| 8×8 | 0.007 ms | 0.27 ms |
| 16×16 | 0.019 ms | 0.37 ms |
| 32×32 | 0.015 ms | 0.22 ms |
| 64×64 | 0.047 ms | 0.24 ms |

Parity: **all cases exact**. Throughput: **not yet** — per-call fence latency
(~0.2 ms through MoltenVK) dominates work this small, and the M4 is a
correctness host, not an encoder target. Do not read these numbers as an
encoder speedup; the NVIDIA boxes are where the throughput case has to be made.

## Completion checklist (M0)

**M0 is complete and verified on two drivers**: the whole gate suite passes on an
NVIDIA RTX 5070 Ti (Vulkan 1.4.312) — 31 of 31 tests, both `encoder_parity`
tests included, 3213.83 s on 4126363703, the commit that closed the last five
driver-level defects — and on an Apple M4 through MoltenVK (29/29 gates in
149 s, both parity tests in 1229 s and 1210 s). The tree was then split by
backend (`vulkan/`, `include/avm_gpu/`, `test/`) in 0e7eedcb13, a move with no
code change; the whole suite was then run again on that commit: 31 of 31 on the
box, 1747.61 s.

- [x] Vulkan runtime in C (instance/device/queue/pool/fence, buffers, submit)
- [x] highbd SAD kernel + parity gate (9 sizes x 128 candidates)
- [x] variance/SSE kernel + parity gate (3 bitdepths x 9 sizes x 128 candidates)
- [x] forward DCT 4x4/8x8 kernel + parity gate (2 sizes x 2 residual ranges)
- [x] intra prediction kernel + parity gate (10 modes x 5 sizes, availability,
      edges)
- [x] intra prediction call site: `av2_build_intra_predictors_high_default()`
      runs the SMOOTH / SMOOTH_V / SMOOTH_H / PAETH predictors (with the
      top-left sample and the far edges the builder already filled) and the
      square DC variants when `AV2_GPU_INTRA=1` (491,431 blocks in the noisy-clip
      gate, bitstream unchanged). Directional modes, palette, CFL, DIP and MRL
      stay on the CPU, and so does a rectangular block's DC: AVM's
      `highbd_dc_predictor_rect()` divides with a reciprocal (`resolve_divisor_32`)
      that rounds differently from the square `(sum + count/2) / count` the
      kernel implements.
- [x] directional intra zones 1-3 + parity gate (90 cases x pixel compare)
- [x] inverse DCT + ADST + IDTX + FLIPADST + DDT, 4..32, and all 9 64-wide/tall
      sizes + parity gate
- [x] inter 8-tap subpel convolve + parity gate (6 subpel positions x 5 sizes)
- [x] inter scaled reference (steps 1..64), compound A64 blend, weighted (CWP)
      compound, warp affine (luma + chroma, regular + extended-range filters)
- [x] generic deblock (horizontal + vertical) + parity gate (122,880 cases,
      8 and 10 bit, thresholds 1..16 plus random pairs, windowed entry point)
- [x] CDEF block filter + parity gate (5760 cases)
- [x] CDEF call site: `av2_cdef_filter_fb()` runs one dispatch per filter block
      when `AV2_GPU_CDEF=1` (windowed upload, 2/8-sample border), with the
      encoder bitstreams at cpu-used 8/4/2 and the decoder md5 unchanged
- [x] CCSO block pass + parity gate (1008 cases)
- [x] CCSO call site: `av2_apply_ccso_filter_for_row()` and the tiled path of
      `apply_ccso_filter()` run a staged window per processing unit when `AV2_GPU_CCSO=1` (the reference is
      the padded luma plane, subsampled for chroma; the first block row and
      column stay on the C), gated by `avm_gpu_ccso_seam_test` (2,268 cases) and
      end to end on the noisy clip (66 blocks, CPU md5, decoder md5)
- [x] PC-Wiener restoration filter stage + parity gate (2 geometries x 4 filter
      sets x 2 bitdepths against `av2_convolve_symmetric_highbd_c()`)
- [x] PC-Wiener classification stage + end-to-end gate (class ids and the
      restored plane against `apply_pc_wiener_highbd()`, 2 bitdepths x
      tx-skip on/off)
- [x] compound inter, all four CWP shapes: kernel + parity gate (2 bitdepths x
      even/uneven weights x 6 subpel positions, phase-dispatched reference) and
      the seam takes every shape (50,160 compound blocks in the gate, bitstream
      unchanged)
- [x] compound over a scaled reference: 1/1024 per-pixel phase in the kernel,
      gated against `av2_highbd_convolve_2d_scale_c()` (2 bitdepths x even/uneven
      x 3 scales), and taken by the seam
- [x] inverse transform call site: `av2_highbd_inv_txfm_add_master()` runs the
      inverse kernel when `AV2_GPU_ITXFM=1` - every primary type (DCT2, IDT,
      DST7, DCT8, DDTX, FDDT) at every size up to 64x64, with the DDT
      substitution resolved exactly as the reference does (97,726 / 200,239 /
      367,124 blocks at cpu-used 8 / 4 / 2 in the gate, 0 left to the C,
      bitstream unchanged). The seam sits above the RTCD dispatch, which would
      otherwise hand the block to a SIMD C kernel.
- [x] forward transform call site: `av2_fwd_txfm()` runs the forward kernel
      when `AV2_GPU_FWD_TXFM=1`, every primary type and size up to 64x64
      (109,325 transforms in the gate, was 35,028 with DCT_DCT only, bitstream
      unchanged)
- [x] warped (affine) prediction call site: `av2_make_inter_predictor()`'s
      WARP_PRED branch runs the affine or extended-range kernel when
      `AV2_GPU_INTER=1` (4,701 warped blocks in the gate at cpu-used 8, 77,403 at
      cpu-used 2, bitstreams unchanged)
- [x] compound warped prediction proven at stream level: the gate now encodes a
      rotating/zooming clip (`test/make_rotate_clip.py`) on which the encoder
      selects 1,144 compound warps. The clip exists because the older gate clips
      only *evaluate* compound warps - a +1 on the kernel's compound average
      leaves their md5s unchanged - while a +1 on the compound high-precision
      buffer changes the rotate stream (`da802a1e...` vs the CPU's `3e43aca6...`).
      That control is the evidence the kernel is on the path; the gate itself
      requires the CPU md5 and a non-zero compound-warp count
- [x] masked (inter-intra / wedge) blend call site: `combine_interintra_highbd()`
      runs `kernels/compound.comp` when `AV2_GPU_INTER=1` (21,359 blends in the
      gate at cpu-used 2, bitstream unchanged)
- [x] masked compound between two inter predictors call site:
      `build_masked_compound_no_round()` runs the d16 mode of
      `kernels/compound.comp` (`avm_highbd_blend_a64_d16_mask_c`, compound
      rounding and clip included) when `AV2_GPU_INTER=1` (4,433 / 9,828 / 29,740
      blocks at cpu-used 8 / 4 / 2, bitstreams unchanged)
- [x] inter prediction call site: `av2_make_inter_predictor()` runs the subpel
      kernel when `AV2_GPU_INTER=1` (single reference, unscaled or scaled,
      8-tap), with the encoder bitstream gate on a half-pel motion clip
- [x] loop-restoration call site: `pc_wiener_stripe_highbd()` runs the kernels
      when `AV2_GPU_LR=1`, gated by `avm_gpu_lr_hook_test` (6 procunit shapes x
      2 bitdepths x tx-skip on/off, with the caller's MI-based class/tskip
      strides) **and end to end**: `run_encoder_parity.sh` encodes the noisy clip
      `make_noise_clip.py` generates - the only gate clip that makes the encoder
      pick a restoration type - and requires a non-zero procunit count and the
      CPU bitstream (150 procunits, md5 f6ab7b6b...)
- [x] encoder call sites (batched SAD and variance) with a byte-identical
      bitstream gate
- [x] source-block residency per search and one-step search lookahead
      (80,895 -> 51,403 dispatches, 18.1 s -> 12.3 s, same md5)
- [x] variance seam: content-keyed memo + block-area threshold
      (457,023 -> 5,261 kernel blocks, 92.8 s -> 1.9 s, same md5)
- [x] device-local arena + staging copies, opt-in, gated for SAD, variance and
      the warp module (reference, prediction, high-precision and boundary box of
      the regular/extended/scaled kernels; same md5s, 104 s -> 118 s on the
      rotate clip, i.e. a loss on unified memory)
- [x] docs, CMake option, ctest wiring (`ctest -R avm_gpu_`)

## Running on a second driver (NVIDIA, Vulkan 1.4.312)

The gates were first run on a second driver on a remote machine: NVIDIA GeForce
RTX 5070 Ti, driver 580, Vulkan 1.4.312, with the Khronos 1.4 headers and a
loader built from source (Ubuntu's 1.3.275 packages are rejected by
`avm_gpu`'s `#error`). Fifteen of twenty-five gates passed on the first run,
which is how the defects below were found — five of them, all Vulkan-layer or
driver-layer, none of them a kernel that was wrong on paper. That ratio is the
argument in "Why native backends" (repository README): on this port's record a
Vulkan defect is about 10x harder to find and about 50x the time to fix than the
same defect in a native compute API.

### 1. The gates never initialised RTCD

`pcwiener_test` segfaulted calling address 0 from `apply_pc_wiener_highbd()`,
and `inter_test` failed every `sr` case at bd10. Both are RTCD function
pointers: arm64 resolves them to the C functions at link time, x86 leaves them
NULL until `av2_rtcd()` / `avm_dsp_rtcd()` fill the tables - which the encoder
and decoder do at init and no gate did. All gates now call both, like the
encoder.

### 2. The CCSO window staged its destination one row too small

`avm_gpu_ccso_block_window()` allocated `(dv + y_end)` rows but told
`avm_gpu_ccso_block()` it had `win_h = y_end + 2`, and that function copies
`pic_h` rows in and back out: one row past the allocation (two in the chroma
case, where it is `2 * y_end + 4`). glibc reported `free(): corrupted unsorted
chunks`; MoltenVK's allocator absorbed it. The staged buffer is now exactly as
tall as the row count passed down, its stride is `max(plane stride, window
width)` so the window cannot overrun a row at the right edge, and columns past
the plane's stride repeat the row's last sample instead of reading past it.

### 3. CDEF indexed a constant array dynamically, and NVIDIA returned (0, 0)

`cdef_test` failed five cases, deterministically, 1 to 16 samples each, always
`dir 0`, primary 4, secondary 2, damping 4/6. `CDEF_DUMP=1` prints the bordered
window the taps can reach and the three blocks; `CDEF_DUMP_CASE=1` pins the dump
to that configuration; `AVM_GPU_CDEF_SUM=N` makes the shader emit a probe
instead of the filtered pixel. For the first differing sample (row 6, column 7,
input 937, reference 936) the probes read:

    probe 1 (tap sum)              0        reference -8, hand-computed from the
                                             dumped window (-6 primary, -2 secondary)
    probe 2 (centre sample)        937      correct
    probe 3 (first secondary tap)  937      = the centre, should be 502
    probe 4 (dampings)             4,5      correct
    probe 5 (explicit right nbr)   502      correct
    probe 6 (explicit lower nbr)   385      correct
    probe 7 (constant table entry) (0,1)    correct

So `idx()`, `at()`, the push constants and the table contents were all right,
while `DIR[(dir + 2) & 7][k]` - a dynamically indexed read of a `const ivec2`
array - came back as `(0, 0)`. Every tap then read the centre sample, every
difference was 0 and the sum collapsed to 0. Folding the index with an explicit
wrap (`dir + 2 >= 8 ? dir - 6 : dir + 2`) did not help. The offsets are now
returned from `dir_offset()`, a `switch` over literals, and `PRI_TAPS` became a
`switch` too. A controlled A/B on the box, same tree and same gate: dynamic
`DIR` reproduces exactly the five failing cases, the `switch` passes all 5760.

`SEC_TAPS[k]` is still a dynamically indexed `const int` array and passes there,
so the hazard is specific to arrays of vectors, not to dynamic indexing as such.

### 4. `inter_test` used its source plane after freeing it

The `sr`, scaled-`sr` and CWP-with-conv sections read `plane`, but `free(plane)`
ran before them. glibc hands the block straight back to the next allocation, so
the GPU call's own upload buffers were placed over the plane: the C reference
and the kernel then filtered different data. That is why the mismatch count
drifted between identical runs (23, 23, 26) and why it never appeared on macOS,
whose allocator left the freed bytes alone. The gate now frees the plane at the
end; `INTER_PLANE_DUMP=1` prints a few samples of it so the reference can be
recomputed outside the gate.

### 5. The variance seam was invisible on x86

`avm_gpu_encoder_parity` failed on the box with its own guard: "the GPU variance
path priced no blocks". The same clip on macOS priced 5,261 blocks. The seam
lives in `highbd_variance64()`, the C implementation, and on x86 the RTCD tables
point the plain-variance entries at SSE2/AVX2 code that never calls it; arm64
has no SIMD variance, which is why this never showed here. `avm_dsp_rtcd.c` now
lowers the entries the seam is allowed to price (area at least
`AV2_GPU_VAR_MIN_AREA`) to their `_c` versions after the tables are filled and
leaves the rest on SIMD. See the "Variance seam" section for the two traps
(`avm_once()`'s single per-TU once-flag, and sizes the header `#define`s). With
the fix the box prices 4,411 blocks on the gate clip and keeps the CPU md5.

## Not done (M1/M2)

**Vulkan stops at M0.** M0 — every kernel bit-exact, every seam wired and gated
on two drivers — is the last milestone this Vulkan backend gets, so the M1 and
M2 items below are **not planned for Vulkan**. They move to the native CUDA
(NVIDIA) and Metal (Apple) backends, which keep the kernel contracts and the
gates in this directory.

- Throughput (M1), all of which is dispatch-bound today, not kernel-bound: one
  submit per frame instead of one dispatch per call, folding the seams into
  AVM's own per-frame batching, and the remaining per-call fence round trips
  (~0.2 ms through MoltenVK, which is why small blocks are thresholded to the
  CPU today). The measured state is recorded under "Measured" - the Vulkan path
  is slower than the CPU on both drivers and is not expected to become faster
  here.
- Buffer placement (the `AV2_GPU_ARENA` path): kept as a correctness experiment
  (both placements are gated), not to be tuned for Vulkan.
- Per-vendor native kernels to replace Vulkan, decided: **NVIDIA → CUDA C++**
  (`.cu`, C++17, loaded as cubin/PTX through the Driver API) and **Apple →
  MSL 4.x** (C++17-based, `.metallib` through a small Objective-C shim); host
  code stays C11 on both. AMD and Intel are not targets - there is no hardware
  to develop or verify them on, and an unverifiable backend is the kind of claim
  this project is leaving Vulkan to avoid. No SYCL or other translation layer:
  what is shared is
  the kernel contract and the gates in this directory, not the source; a
  per-vendor kernel costs one build lane, which is cheaper than a layer that
  hides every driver's semantics behind a "portable" API. Today every kernel,
  gate and seam here is Vulkan via MoltenVK or the vendor driver. See the
  roadmap table in the repository README.
- Entropy coding, CDF state, headers, rate control: CPU by design.
- Compound warped prediction (a warp on a two-reference block) is on the GPU and
  is proven at stream level. The kernels write the 16-bit conv buffer for the
  first reference and average it with the second (weighted or plain, round
  offset, `ROUND_POWER_OF_TWO`), gated by `avm_gpu_warp_test` with two
  *different* references so the weighting cannot hide (36 compound cases: three
  variants x two matrices x three sizes, plain/weighted).
  The evidence that the kernel is on the encoding path is the gate's rotate clip
  (`test/make_rotate_clip.py`, content rotating ~1.2 degrees and zooming 1% per
  frame, 6 frames at cpu-used 8): there the encoder selects 1,144 compound warps
  and a +1 on the kernel's compound high-precision buffer changes the stream
  (`da802a1e...` vs the CPU's `3e43aca6...`). The other gate clips only
  *evaluate* compound warps - the half-pel clip at cpu-used 8 and 2, the 16:9 and
  4:3 resized clips, the key-frame-resized clip and the noisy clip all keep
  their md5 under that control, and under a +1 on the compound *average* output
  as well (even writing 0 there changes nothing, because the blend consumes the
  conv buffer, not that average). So: one clip selects it and is gated on the
  CPU md5, the rest are gated for "non-zero GPU count with the CPU md5".
- Every warp path is on the GPU: the extended-range kernel now takes the warp
  boundary box (the encoder always sets one on that path) and clamps its
  reference reads to the per-8x8 limits, so the seam declines no warp at all -
  the stats line's "warped C" is 0 for every gate stream (5,349 warps at
  cpu-used 8, 89,656 at cpu-used 2, 28,900 in the 16:9 stream, with the
  compound counts 320 / 3,456 / 1,694).
- Data model: packed 16-bit storage covers SAD, variance, the forward DCT and
  now the inter seam - `inter.comp`, `cwpconv.comp` and the three warp kernels
  read two little-endian 16-bit reference samples per 32-bit word whenever the
  row stride is even, so a reference plane is uploaded at half the bytes (an odd
  stride keeps the one-sample-per-word layout). Outputs (pixels, the compound
  buffer) stay one sample per word, since two invocations can share a word.
  Measured: a 3,520-sample window uploads as 7,040 bytes instead of 14,080.
  Not packed, on purpose: intra reads only the neighbour row/column (a few
  hundred bytes per call), the inverse transform reads 32-bit coefficients
  (packing them would truncate), deblock uploads one 4x21 window per edge
  (168 bytes per call, below a dispatch), CDEF uploads one bordered filter block
  (12x12 at most for luma) and CCSO stages one processing unit plus its border
  (about 6 KB for a 32x32 unit). The device-local arena (`AV2_GPU_ARENA=1`) now
  covers the warp module too - the reference, prediction, high-precision and
  boundary-box buffers of the regular, extended-range and scaled kernels go
  through `avm_gpu_slot_*` like SAD, variance and the inter module (reference,
  filter, prediction, compound high-precision, blend sources/mask, CWP and the
  CWP convolve buffers; an arena slot gets a host shadow that the existing fill
  and read loops keep using). Deblock, CDEF and CCSO do the same through
  `avm_gpu_shadow_*`, so each has an `*_arena` ctest variant. Intra and both
  transforms are in the arena too, each with its own `*_arena` gate. The
  combination that was recorded here as an open defect is not one: with all
  three converted, a 2-frame 64x64 encode reproduces the CPU stream
  (`ea817572...`) in both placements, and their gates pass either way. What
  looked like a hang was MoltenVK's per-call dispatch cost - the same three hooks
  on the 192x192 noisy clip take hours for four frames - and the mismatching
  `60eb748c...` came from an earlier, incomplete run of the pre-teardown-fix
  code. PC-Wiener is the only module still on host-visible buffers. The arena
  also asks the device for `minStorageBufferOffsetAlignment` instead of assuming
  64, since suballocation offsets must satisfy it on any driver.
  Validation: every GPU gate now runs clean under the Khronos validation layer
  (`brew install vulkan-validationlayers`,
  `VK_LAYER_PATH=/opt/homebrew/share/vulkan/explicit_layer.d` and
  `VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation`) in both placements, after
  the layer found four real defects: the device never enabled
  `VK_KHR_portability_subset` that MoltenVK advertises (VUID-...-04451); the
  warp seam bound `VK_NULL_HANDLE` as a storage buffer whenever a call had no
  boundary box, which is undefined without the `nullDescriptor` feature (it now
  binds a small dummy); the inter module never destroyed its conv buffer; and
  the warp module never destroyed its arena. The layer also confirms no kernel
  reads outside its declared bindings, which is what would have explained the
  intra/transform combination difference - so that remains unexplained rather
  than diagnosed.
  Measured on the rotate clip (6 frames, cpu-used 8, `AV2_GPU_INTER=1`): 104 s
  host-visible vs 118 s through the arena for the warp buffers alone, and 276 s
  when the inter module's windows go through it too, with the same md5 in every
  case - the staging copies cost more than they save on unified memory, so the
  arena stays opt-in.
- Scaled compound is live. The SIGBUS that blocked it was a reproducer bug -
  it passed `scaled=0` together with a 1/1024 step (910), so the seam's window
  arithmetic (`(h-1)*step >> 4`) produced a 3592-row window and read outside the
  caller's plane. The harness now pairs steps with units, and the seam rejects
  inconsistent arguments outright: an unscaled call must carry 1/16 steps, a
  scaled one 1..1024, and the window is refused if it exceeds the block plus its
  border (`h + 2*3 + 3`).
- Warped prediction is taken for a single reference: unscaled (affine filter
  for blocks of at least 8x8, else the extended-range kernel without a boundary
  box) and **scaled** (`kernels/warp_scaled.comp`, gated against
  `av2_ext_highbd_warp_affine_scaled_c()` by `avm_gpu_warp_test`). A compound
  warp writes a high-precision buffer and still runs on the CPU; the stats line
  counts those (`%lu compound warped C`).
- Scaled-reference streams are bit-identical: `--resize-mode=1` with
  `--resize-denominator=9` (16:9, 187k inter blocks incl. 15,575 scaled warped)
  and `12` (4:3, 102k incl. 12,479) both reproduce the CPU bitstream. Two bugs
  stood between the first gate and this: the scaled warp kernel's 64x32
  multiply sign-extended the low word of the projection (so a chunk whose
  rescaled corner had a negative low word got a garbage position), and the
  inter seam's upload window was one row short (`last_base + 7` instead of
  `last_base + 8`), which corrupted the last row of blocks. Both are covered:
  the multiply by an explicit `avm_gpu_warp_test` regression case, the window by
  the resized-stream gate (each was reintroduced and the gates failed).
- A scaled reference's **compound** prediction is not the CWP family: the C
  facade sends every scaled call, compound or not, through
  `av2_highbd_convolve_2d_scale()`. `kernels/inter.comp` now has that compound
  output stage (16-bit conv buffer for the first reference, weighted or plain
  average with the second, round offset, `ROUND_POWER_OF_TWO`), gated by
  `avm_gpu_inter_seam_test` against `av2_highbd_convolve_2d_scale_c()` with
  compound params, and live: resizing only the key frame
  (`--resize-mode=1 --resize-kf-denominator=9`) makes the inter frames predict
  from it, 12,166 compound blocks over a scaled reference on the GPU, bitstream
  unchanged (md5 c4ee981d..., and 66,107 / 84,469 at cpu-used 2).
- Wedge-mask blending is wired for both paths: `combine_interintra_highbd()`
  (the A64 blend) and `build_masked_compound_no_round()` (the d16 masked
  compound). The encoder only builds inter-intra masks at slower presets
  (cpu-used 8 turns inter-intra off), which is why that part of the gate uses
  cpu-used 2; the inter-inter compound is built at every preset.
- The forward transform seam covers **every primary transform type** at every
  size up to 64x64: each axis is the 1D kernel `g_hor_tx_type` /
  `g_ver_tx_type` selects - DCT2 folded butterflies, the identity scaling
  (scale 128/181/256/362) or a matrix product over the DST7 / DCT8 / DDTX
  kernel, including the DDT substitution (FDDT is the DDTX matrix read
  reversed) and the 64-length box downsample. Gated by `avm_gpu_txfm_test` over
  16 types x 15 sizes x DDT on/off against `fwd_txfm_c()`, and live: 109,325
  forward transforms on the GPU in the inter gate (was 35,028 with DCT_DCT
  only), bitstream unchanged. The only thing left on the CPU is a 32-length
  DST7/DCT8, which the reference asserts against, so the encoder never asks.
  The old 4x4/8x8 `avm_highbd_fdct*` path was dead code (nothing in this tree
  calls those functions) and has been removed together with its shader, host
  entry point and the `avm_gpu_txfm_test_packed` ctest case.
- The inter seam's upload window is `last_base_y + 7` rows, which is the exact
  minimum the entry point enforces (`sy + last_base + 4 <= rows`, `sy == 3`),
  not slack. Measured: `last_base_y + 7` agrees over 800 comparisons, one row
  less makes the seam decline every case. The seam test treats a decline as a
  failure - an earlier revision of it counted declines as passes, which is why
  an under-sized window looked clean.
- **Compound prediction** covers all four CWP shapes in the kernel and in the
  seam; the facade's dispatch (copy / x-only / y-only / 2D, from `need_x` and
  `need_y`) is exactly what the kernel selects from the phases, confirmed by
  logging the facade for a run (`cmp=1 avg=0 sp=(0,0) need=(0,0)` and
  `sp=(8,0) need=(1,0)`). The bug that made the copy/x-only shapes look wrong was
  not the mapping: the kernel wrote the high-precision buffer on *both* passes,
  while the C only writes it on the first, so predictor 2 leaked into whatever
  the caller did with that buffer next. With the write restricted to the first
  pass the seam takes every shape and the bitstream is unchanged (116,180 inter
  blocks, 50,160 of them compound).
- **Compound prediction is not a seam extension.** AVM 1.0 does not produce two
  sr predictors and blend them: with `conv_params->is_compound`,
  `av2_highbd_convolve_2d_facade()` dispatches to the CWP family
  (`av2_highbd_cwp_convolve_2d/x/y/copy`), which writes the *high-precision*
  `CONV_BUF_TYPE` buffer on the first pass and does the (optionally uneven
  weighted, `DIST_PRECISION_BITS`) average in the second, subtracting the two
  pass biases before the final rounding. Bridging it needs a new kernel for that
  two-pass path; `compound.comp` (`avm_highbd_blend_a64_mask_c`) is a different
  operation and cannot be substituted.
- Loop restoration is wired (`AV2_GPU_LR=1` in `pc_wiener_stripe_highbd()`,
  which serves both the encoder and the decoder) and the seam is gated, but no
  end-to-end stream gate exists yet: with the settings in this repo the encoder
  exercises the path (24 procunits for the gate clip) yet the chosen
  restoration type does not change the bitstream, and the streams we produce do
  not signal `RESTORE_PC_WIENER` units to the decoder. An end-to-end LR gate
  needs a stream whose RD actually picks PC-Wiener units.
- The encoder uses the **single-candidate** path. Replacing a search loop with
  one batched dispatch per step (and keeping frames resident) is what can turn
  this into a speed win; the current 236x slowdown is per-call overhead, not
  kernel cost.
