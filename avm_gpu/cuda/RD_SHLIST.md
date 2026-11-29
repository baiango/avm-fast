# RD shortlist on predictor SSE

Measurement-only study: if a block's inter candidates are ranked by the SSE of
the predictor they build (distortion only) instead of by full RD cost, how often
does the full-RD winner land in the top K? The encoder makes no decisions from
this; `AV2_RD_SHLIST=1` is off by default.

## What is recorded

`av2/encoder/rd_shlist.c` hooks `evaluate_inter_predictor()`, i.e. one record is
one fully costed candidate (mode, reference(s), full MV(s), `pb_mv_precision`,
interpolation filter, motion mode, compound type, skip/refinemv/BAWP/CWP/AMVD
flags), not an outer `handle_inter_mode()` call. At the point the candidate's
`tmp_rd` is known, the predictor is rebuilt through
`av2_enc_build_inter_predictor()` into a scratch buffer (the same function path
the encoder used), and per-plane SSE is measured against `x->plane[p].src`.
`MB_MODE_INFO` and the destination buffer are restored afterwards.

The dump is text (`AV2_RD_SHLIST_FILE`, default `rd_shlist.txt`); the standalone
replay/analysis tool is `tools/rd_shlist.py`.

```sh
AV2_RD_SHLIST=1 AV2_RD_SHLIST_FILE=rd_shlist.txt \
  ./build-cuda/avmenc --limit=10 --good --cpu-used=8 -o /tmp/out.ivf /tmp/hd.y4m
python3 tools/rd_shlist.py rd_shlist.txt
```

Caps default to 400 recorded 128x128 blocks and 2000 recorded 64x64 blocks
(`AV2_RD_SHLIST_MAX_128`, `AV2_RD_SHLIST_MAX_64`). The clip is 640x360, 10
frames, so the 128 cap is not reached (282 invocations).

## Sample

1732 recorded block invocations, 2087 full-RD inter candidates. 502 blocks have
at least two candidates and are used for containment.

```
trials per block:  0:722  1:508  2:274  3:79  4:72  5:29  6:12  7:18
                   8:11   9:4    10:1   11:1   18:1
mean 1.20, max 18
```

The final block mode is inter in 497/502 blocks (99.0%); its mode and references
match the main-loop inter winner in 470/502 (93.6%). The rest are changed by
later winner/tx refinement. A block with `n <= K` is contained by construction,
so the non-trivial tables below use only blocks with `n > K`.

## Distortion only (SSE = Y+U+V)

Containment, all blocks with at least two candidates:

| group | N | K=1 | K=2 | K=4 | K=8 | K=16 |
|---|---:|---:|---:|---:|---:|---:|
| all | 502 | 73.5% | 92.6% | 100.0% | 100.0% | 100.0% |
| 128x128 | 178 | 84.3% | 97.8% | 100.0% | 100.0% | 100.0% |
| 128x128/single | 87 | 82.8% | 95.4% | 100.0% | 100.0% | 100.0% |
| 128x128/compound | 91 | 85.7% | 100.0% | 100.0% | 100.0% | 100.0% |
| 64x64 | 324 | 67.6% | 89.8% | 100.0% | 100.0% | 100.0% |
| 64x64/single | 167 | 58.1% | 81.4% | 100.0% | 100.0% | 100.0% |
| 64x64/compound | 157 | 77.7% | 98.7% | 100.0% | 100.0% | 100.0% |

Non-trivial blocks (`n > K`), containment and shortlist RD loss. "loss %" is
`sum(min RD in top-K - RD winner) / sum(RD winner)`; ">1%" counts blocks whose
loss is more than 1% of that block's winner RD.

| group | K | N | contain | sum loss rd | loss % | >1% blocks |
|---|---:|---:|---:|---:|---:|---:|
| all | 1 | 502 | 73.5% | 164,393,585,562 | 1.84% | 117/502 |
| all | 2 | 228 | 83.8% | 50,115,529,331 | 1.01% | 32/228 |
| all | 4 | 77 | 100.0% | 0 | 0.00% | 0/77 |
| all | 8 | 7 | 100.0% | 0 | 0.00% | 0/7 |
| 128x128 | 1 | 178 | 84.3% | 34,500,974,114 | 0.58% | 22/178 |
| 128x128 | 2 | 99 | 96.0% | 4,899,685,583 | 0.14% | 3/99 |
| 128x128 | 4 | 45 | 100.0% | 0 | 0.00% | 0/45 |
| 64x64 | 1 | 324 | 67.6% | 129,892,611,448 | 4.45% | 95/324 |
| 64x64 | 2 | 129 | 74.4% | 45,215,843,748 | 3.42% | 29/129 |
| 64x64 | 4 | 32 | 100.0% | 0 | 0.00% | 0/32 |
| 64x64/single | 1 | 167 | 58.1% | 107,593,258,089 | 6.43% | 61/167 |
| 64x64/single | 2 | 91 | 65.9% | 40,718,927,943 | 4.34% | 27/91 |
| 64x64/single | 4 | 18 | 100.0% | 0 | 0.00% | 0/18 |
| 128x128/compound | 1 | 91 | 85.7% | 8,547,921,987 | 0.30% | 9/91 |
| 128x128/compound | 2 | 31 | 100.0% | 0 | 0.00% | 0/31 |

Rate delta of the K=1 SSE choice (sum of trial rates; `rate` is bits << 9):
all +384,105, 128x128 +66,836, 128x128/single +67,832, 128x128/compound -996,
64x64 +317,269, 64x64/single +248,499, 64x64/compound +68,770.

The result is consistent with the narrower 400-block 64x64 cap: 283 blocks,
K=1 76.3%, K=2 94.7%/90.1% non-trivial, K=4 100% with zero loss.

## Distortion only vs distortion + bits

"MV/ref proxy" is the cheap GPU-friendly score
`rdmult * proxy_bits + 128 * SSE8`, where `proxy_bits` counts mode, reference
indices, MV magnitudes, precision, compound type and the flag bits.
"Actual rate" replaces `proxy_bits` with the trial's recorded
`rd_stats.rate` (an oracle, not GPU-computable without residual coding).

Non-trivial containment and loss, all blocks:

| ranking | K | N | contain | sum loss rd | loss % | >1% blocks |
|---|---:|---:|---:|---:|---:|---:|
| SSE | 1 | 502 | 73.5% | 164,393,585,562 | 1.84% | 117/502 |
| SSE | 2 | 228 | 83.8% | 50,115,529,331 | 1.01% | 32/228 |
| SSE | 4 | 77 | 100.0% | 0 | 0.00% | 0/77 |
| MV/ref proxy | 1 | 502 | 22.7% | 1,081,415,231,905 | 12.12% | 369/502 |
| MV/ref proxy | 2 | 228 | 51.8% | 378,438,837,376 | 7.66% | 97/228 |
| MV/ref proxy | 4 | 77 | 66.2% | 145,753,263,427 | 7.43% | 24/77 |
| actual rate | 1 | 502 | 75.7% | 214,948,064,143 | 2.41% | 107/502 |
| actual rate | 2 | 228 | 90.8% | 19,564,651,173 | 0.40% | 13/228 |
| actual rate | 4 | 77 | 97.4% | 2,034,265,546 | 0.10% | 2/77 |

The cheap MV/ref proxy is not usable: at K=4 it misses 26/77 non-trivial blocks
and loses 7.4% of RD (12.5% on 128x128). The actual-rate oracle improves K=2 but
is still not better than distortion-only at K=4. Predictor SSE does not see
residual/coefficient rate; adding only motion bits mostly adds noise.

## Verification (box: `ssh -p 35235 root@70.30.86.247`, `~/avm-m2`, `build-cuda`)

- switch off, 10 frames: encode md5 `92d2683b`
- `AV2_RD_SHLIST=1`, 10 frames: encode md5 `92d2683b` (dump 1732 blocks /
  2087 trials)
- `ctest --test-dir build-cuda -R avm_gpu_cuda_`: 13/13 passed

## Conclusion

A distortion-only shortlist is viable, and it needs K=4 to be lossless on this
sample: the RD winner was in the SSE top-4 in every one of the 77 blocks that
actually had more than four candidates, at zero measured RD loss. K=2 is the
smallest K that keeps the aggregate RD-loss proxy around 1% (0.14% at 128x128,
3.4% at 64x64, 4.3% for 64x64 single) while pruning about 28% of full-RD
candidate evaluations; K=1 saves about half but costs 1.84% of RD overall, 6.4%
on 64x64 single, and is over 1% in 23% of blocks, so it is only viable if the
budget is applied to the aggregate BD-rate rather than per block. In practice
cpu-used 8 already evaluates only 1.2 candidates per recorded block (502 of
1732 blocks have two or more),
so K=4 is safe but rarely prunes; K=2 is the useful point on the risk/saving
curve. Do not rank by distortion plus a cheap MV/ref bit estimate.
