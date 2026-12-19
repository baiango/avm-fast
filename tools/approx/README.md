# Approximate RD-cost search: measurement harness

Scripts used to gate every approximation on BD-rate and speed, so that a change
is only kept when it costs at most 0.1 % BD-rate.

## Harness

`tools/approx/bench.sh` (bash) plus `tools/approx/bdrate.py` and
`tools/approx/ypsnr.py`.

```
# RD table: encodes at QP 27/32/37, decodes, measures mean Y-PSNR over
# frames 1..31 against the source.
OUT=/tmp/ap bash tools/approx/bench.sh rd \
    build-ap/avmenc build-ap/avmdec /tmp/sp480_32.y4m cand "27 32 37" \
    -- --good --cpu-used=8

# BD-rate of a candidate table against the reference table, in %.
bash tools/approx/bench.sh bd /tmp/ap/base.txt /tmp/ap/cand.txt

# Interleaved timing (alternating order, wall/user/cores per pair).
bash tools/approx/bench.sh time ./build-ap/avmenc /tmp/ap/base_enc \
    /tmp/sp480_32.y4m 3 32 -- --good --cpu-used=8
```

Notes:

* The PSNR is computed per frame with `ypsnr.py` (luma only, mean over frames
  1..N). Do **not** use ffmpeg's `psnr` filter on these files: the encoder's
  first output frame does not line up with source frame 0 and ffmpeg mispairs
  the frames.
* Rate is read from the IVF frame records, so it does not depend on the encoder
  summary format. The number of displayed frames comes from the IVF header
  (offset 24), not from the record count: the encoder writes one record per
  coded frame, and a stream with show_existing/hidden frames can have fewer
  records than displayed frames (e.g. 19 records for 32 frames here). Dividing
  the payload by the record count inflates the rate by 32/19.
* `bdrate.py` interpolates log10(rate) against PSNR over the PSNR range covered
  by both curves. With 3 QPs it uses piecewise-linear interpolation (the
  classic Bjontegaard cubic needs at least 4 points, and the curves are close to
  straight over 2-3 dB). Positive = the candidate needs more rate.
* The reference encoder is built from a pristine worktree of HEAD
  (`git worktree add /tmp/avm-head HEAD`, `cmake -B build-apbase ...`) so the
  uncommitted env-gated instrumentation in the main tree never enters the
  baseline.

## Thread-invariance canary

`tools/canary.sh` runs a small encode at `-t 1` and `-t 8` and requires the
streams to be byte-identical (and the encodes not to crash). It is part of the
gate for every change:

```
tools/canary.sh --enc build/avmenc          # quick, ~1-2 s
tools/canary.sh --deep --enc build/avmenc   # loral 720p QP190 32 frames
```

Every item runs the quick canary. Threading/LFMT workstreams and the batch
integration gate also run the deep canary; a thread-dependent stream or encode
crash fails the gate. When `/tmp/avm-encode-slot.sh` exists the script routes
its encodes through that semaphore.

Add `--ignore-thread-diff` when cross-thread bit-exactness is outside the
gate policy: every thread count is still encoded and any crash or failed
encode still fails (exit 2), while differing streams across thread counts are
reported as a warning and accepted (exit 0).

## Reference reproduction (default behaviour)

`AV2_APPROX=0` (the default) must reproduce HEAD byte for byte:

```
build-ap/avmenc --good --cpu-used=8 -t 1 --tile-columns=0 --row-mt=0 \
    -o /tmp/x.ivf /tmp/sp480_32.y4m
md5 /tmp/x.ivf   # d997b948a7eb289afbb7c7ae7d16f341
```

The `-t 1 --tile-columns=0 --row-mt=0` matters since the encoder now defaults to
multi-threaded tiling (see the main README's *Defaults*): without them the
bitstream legitimately differs, so the reference hashes only reproduce on the
serial, single-tile configuration.

`--good --cpu-used=8` is the profile the numbers below use; it is the setting
that produces the reference streams quoted in the README (`d997b948...`,
`a727ae57...`), and the RD tables use `--end-usage=q --qp={27,32,37}` on top of
it.

## Adversarial / synthetic clips

`~/work/avm-testclips/` holds probes generated to see whether synthetic content
makes small tool changes show larger rate differences. Measured sensitivity at
QP 210 (default vs re-enabling CWP+BAWP+OPFL-refine+refineMV+tx-type-set):

| clip | rate | default vs restored tools | note |
|---|---|---|---|
| `adv_crop.y4m` | 197 kbps | +1.12 % (+0.09 dB) | 1:1 crop of 4K detail; closest to real texture |
| `adv_grain2.y4m` | 54 kbps | +1.11 % (+0.01 dB) | strong temporal grain |
| `adv_screen.y4m` | 18 kbps | +0.33 % (+1.11 dB) | scrolling hard-edged bars; big quality gap, tiny rate |
| `adv_mandel.y4m` | 1146 kbps | +0.26 % (+0.14 dB) | fractal zoom |
| `adv_check2.y4m` | 20 kbps | TCQ-off +6.38 % | only real canary found, but at 20 kbps |

Conclusion: the tool defaults cost ~1 % on everything, so synthetic clips do not
expose a hidden regression; content that is trivially predictable (checker,
screen, 18-20 kbps) exaggerates relative deltas without being representative,
and incompressible content (uniform noise, 10 Mbps at 12.8 dB) makes tools
irrelevant. Use `adv_crop` as an extra gate clip for texture, and do not expect
synthetic content to replace the real corpus.

## Operating point: 30 dB, and what it changes

Every gate in this repo used QP 190/210/230, which on 720p real content is
**35-41 dB** - well above a delivery point. Calibration on `p720_*` and the
probes (all-intra, `--limit=8`):

| clip | QP | PSNR |
|---|---|---|
| p720 photo/video | 190 | 38-41 dB |
| p720 photo/video | 235 | ~31 dB |
| `tex_p320` (tiled texture) | 235 | 30.9 dB |
| `tex_p320` | 250 | 29.3 dB |

Use **QP 235/245/255** to bracket 30 dB on 720p, and report PSNR in every table
so the band is visible rather than assumed. Tool values shrink sharply at 30 dB:
intraBC is worth **+3.9 %** rate on `tex_p320` at 30.9 dB (46.7 -> 48.5 kbps with
`--enable-intrabc=0`), against 49 % at 33.7 dB; the CWP/BAWP/OPFL/refineMV
defaults cost ~1 % at 30 dB on real content.

`tex_p320.y4m` is therefore the canary for the intraBC path (DV validity, IBC
range/search): a change that breaks it shows ~4 % there and ~0 % on smooth
content. Its value is specifically the *extended* search range - local-only
loses the full 3.8 %.
