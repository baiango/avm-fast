#!/bin/bash
# Multi-clip BD-rate gate.
#
# A single clip, three QPs and a linear BD-rate were not enough: two runs of
# the same change disagreed (+0.84 % vs +0.13 %) because the curves crossed and
# the overlap differed, and one smooth clip lets the RD search cancel a tool's
# cost by re-optimising partitions. This runs the same comparison over several
# clips and prints per-QP deltas, so a sign flip (compensation) is visible
# instead of being averaged into one number.
#
#   CLIPS="/tmp/lh1080_a.y4m /tmp/lh1080_b.y4m /tmp/lh1080_c.y4m" \
#   QPS="32 37 42" \
#   BASE="--good --cpu-used=8 -t 1 --tile-columns=0 --row-mt=0" \
#   CAND="--good --cpu-used=8" \
#   bash tools/approx/multiclip.sh build-cpu/avmenc build-cpu/avmdec
#
# BASE and CAND are split on whitespace (bash, not zsh), so keep them simple.
# Positive rate deltas mean the candidate needs more bits; negative PSNR means
# it is worse.
set -u

HERE=$(cd "$(dirname "$0")" && pwd)
BENCH=$HERE/bench.sh
ENC=${1:?usage: multiclip.sh <enc> <dec>}
DEC=${2:?usage: multiclip.sh <enc> <dec>}
# Different binaries are allowed; both default to the same encoder, which only
# makes sense when BASE and CAND differ by flags.
BASE_ENC=${BASE_ENC:-$ENC}
CAND_ENC=${CAND_ENC:-$ENC}
CLIPS=${CLIPS:?set CLIPS to a list of y4m files}
QPS=${QPS:-"32 37 42"}
BASE=${BASE:?set BASE to the reference encoder args}
CAND=${CAND:?set CAND to the candidate encoder args}
OUT=${OUT:-/tmp/multiclip}
mkdir -p "$OUT"

printf "%-26s %3s %12s %9s %9s\n" clip qp "cand kbps" "rate %" "psnr dB"
for clip in $CLIPS; do
  name=$(basename "$clip" .y4m)
  dir=$OUT/$name
  mkdir -p "$dir"
  OUT=$dir bash "$BENCH" rd "$BASE_ENC" "$DEC" "$clip" base "$QPS" -- $BASE >/dev/null || exit 1
  OUT=$dir bash "$BENCH" rd "$CAND_ENC" "$DEC" "$clip" cand "$QPS" -- $CAND >/dev/null || exit 1
  python3 - "$dir/base.txt" "$dir/cand.txt" "$name" <<'PY'
import sys
def load(p):
    rows = {}
    for line in open(p):
        qp, kb, ps = line.split()
        rows[int(qp)] = (float(kb), float(ps))
    return rows
base, cand, name = load(sys.argv[1]), load(sys.argv[2]), sys.argv[3]
for qp in sorted(base):
    if qp not in cand:
        continue
    b, c = base[qp], cand[qp]
    dkb = 100.0 * (c[0] - b[0]) / b[0] if b[0] else 0.0
    dps = c[1] - b[1]
    print(f"{name:26s} {qp:3d} {c[0]:12.2f} {dkb:+9.2f} {dps:+9.3f}")
PY
  printf "%-26s %3s %s\n" "$name" "" \
    "$(bash "$BENCH" bd "$dir/base.txt" "$dir/cand.txt" 2>&1 | tail -1 | tee "$dir/bd.txt")"
done

python3 - "$OUT" "$CLIPS" <<'PY'
import os, re, statistics, sys
out, clips = sys.argv[1], sys.argv[2].split()
bds = []
for clip in clips:
    name = os.path.basename(clip)[:-4] if clip.endswith('.y4m') else os.path.basename(clip)
    path = os.path.join(out, name, 'bd.txt')
    if not os.path.exists(path):
        continue
    m = re.search(r'([+-]?\d+\.\d+)\s*%', open(path).read())
    if m:
        bds.append((name, float(m.group(1))))
if not bds:
    sys.exit(0)
vals = [v for _, v in bds]
print(f"\nBD-rate per clip: " + ", ".join(f"{n} {v:+.3f}%" for n, v in bds))
print(f"median {statistics.median(vals):+.3f}%   worst {max(vals):+.3f}%   "
      f"clips with a sign flip: {sum(1 for v in vals if v < 0)}/{len(vals)}")
PY
