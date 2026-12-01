#!/bin/bash
# Approximate-cost RD search harness.
#
# Encodes a clip at several QPs with a given encoder binary, decodes with
# avmdec, measures mean Y-PSNR over frames 1..N (the encoder's first output
# frame does not correspond to the source frame 0 - never pair them by index
# with ffmpeg's psnr filter, it mispairs on these files), and prints one line
# per QP plus a BD-rate against a reference table.
#
#   bench.sh rd       <enc> <dec> <clip> <tag> [qps] [-- extra encoder args]
#   bench.sh time     <encA> <encB> <clip> <pairs> [qp] [-- extra encoder args]
#   bench.sh bd <base.txt> <cand.txt>
#
# rd writes <outdir>/<tag>_<qp>.{txt,ivf,y4m} and <outdir>/<tag>.txt, where
# <outdir> is $OUT (default /tmp/approx_bench).
#
# Example:
#   OUT=/tmp/ap bench.sh rd build-ap/avmenc build-ap/avmdec \
#       /tmp/sp480_32.y4m cand "27 32 37"
#   bench.sh bd /tmp/ap/base.txt /tmp/ap/cand.txt
set -u

HERE=$(cd "$(dirname "$0")" && pwd)
PSNR=${PSNR:-$HERE/ypsnr.py}
OUT=${OUT:-/tmp/approx_bench}
mkdir -p "$OUT"

# rate (kbps) from the ivf file: 32-byte header, 12-byte frame records.  The
# record count is *not* the frame count: the encoder emits one record per coded
# frame, while show_existing/hidden frames are carried in the bitstream without
# their own record, so the header's frame count (offset 24) is the number of
# displayed frames the rate has to be divided by.
rate_kbps() {
  python3 - "$1" "$2" <<'PY'
import os, sys
path, fps = sys.argv[1], float(sys.argv[2])
size = os.path.getsize(path)
with open(path, 'rb') as f:
    header = f.read(32)
    frames = int.from_bytes(header[24:28], 'little')
off, records = 32, 0
with open(path, 'rb') as f:
    while True:
        f.seek(off)
        h = f.read(12)
        if len(h) < 12:
            break
        n = int.from_bytes(h[0:4], 'little')
        if n == 0:
            break
        off += 12 + n
        records += 1
if frames == 0:
    frames = records
bits = (size - 32 - 12 * records) * 8
print('%.3f' % (bits * fps / frames / 1000.0))
PY
}

clip_fps() {
  LC_ALL=C head -c 200 "$1" | LC_ALL=C tr -d '\000-\011\013-\037\177-\377' \
    | head -1 | tr ' ' '\n' \
    | sed -n 's/^F\([0-9]*\):\([0-9]*\).*/\1 \2/p' \
    | awk '{printf "%.6f", $1/$2}'
}

case "${1:-}" in
rd)
  shift
  enc=$1; dec=$2; clip=$3; tag=$4; shift 4
  qps="27 32 37"
  if [ $# -gt 0 ] && [ "${1}" != "--" ]; then qps=$1; shift; fi
  if [ "${1:-}" = "--" ]; then shift; fi
  fps=$(clip_fps "$clip")
  table=$OUT/$tag.txt
  : > "$table"
  for qp in $qps; do
    ivf=$OUT/${tag}_${qp}.ivf
    y4m=$OUT/${tag}_${qp}.y4m
    log=$OUT/${tag}_${qp}.log
    "$enc" --end-usage=q --qp=$qp "$@" -o "$ivf" "$clip" > "$log" 2>&1
    if [ ! -s "$ivf" ]; then echo "encode failed qp=$qp, see $log"; exit 1; fi
    "$dec" -o "$y4m" "$ivf" > /dev/null 2>&1
    psnr=$(python3 "$PSNR" "$y4m" "$clip" | awk '{for (i = 1; i < NF; i++) if ($i == "mean_skip0") print $(i + 1)}')
    kbps=$(rate_kbps "$ivf" "$fps")
    printf '%s\t%s\t%s\n' "$qp" "$kbps" "$psnr" >> "$table"
  done
  awk -v tag="$tag" '{printf "%-10s qp=%-3s %10.3f kbps  %8.3f dB\n", tag, $1, $2, $3}' "$table"
  ;;

time)
  # Interleaved pairs; A first on even pairs, B first on odd ones. Reports
  # wall (real), user, and cores (user/real) for each side.
  shift
  a=$1; b=$2; clip=$3; N=$4; shift 4
  qp=32
  if [ $# -gt 0 ] && [ "${1}" != "--" ]; then qp=$1; shift; fi
  if [ "${1:-}" = "--" ]; then shift; fi
  tf=$OUT/timing_$(basename "$a")_vs_$(basename "$b").txt
  : > "$tf"
  for i in $(seq 1 "$N"); do
    if [ $((i % 2)) -eq 0 ]; then order="a b"; else order="b a"; fi
    for who in $order; do
      if [ "$who" = a ]; then bin=$a; else bin=$b; fi
      t=$("$SHELL" -c "/usr/bin/time -p '$bin' --end-usage=q --qp=$qp $* -o $OUT/t_$who.ivf '$clip' >/dev/null" 2>&1)
      echo "$i $who $(echo "$t" | awk '/^real/{r=$2} /^user/{u=$2} /^sys/{s=$2} END{print r, u, s}')" >> "$tf"
    done
  done
  python3 - "$tf" "$a" "$b" <<'PY'
import statistics, sys
tf, na, nb = sys.argv[1], sys.argv[2], sys.argv[3]
rows = [l.split() for l in open(tf)]
d = {}
for i, w, r, u, s in rows:
    d.setdefault(w, []).append((float(i), float(r), float(u), float(s)))
for w in ('a', 'b'):
    name = na if w == 'a' else nb
    r = [x[1] for x in d[w]]; u = [x[2] for x in d[w]]
    print('%-24s wall med %.2f min %.2f  user med %.2f min %.2f  cores %.2f' % (
        name.split('/')[-1], statistics.median(r), min(r),
        statistics.median(u), min(u), statistics.median(u) / statistics.median(r)))
ra = {x[0]: x for x in d['a']}; rb = {x[0]: x for x in d['b']}
print('per pair (wall, user) speedup a/b:')
rw, uw = [], []
for i in sorted(ra):
    w = rb[i][1] / ra[i][1]
    u = rb[i][2] / ra[i][2]
    rw.append(w); uw.append(u)
    print('  pair %s: wall %.3fx (%.1f%%)  user %.3fx (%.1f%%)' % (
        i, w, (w - 1) * 100, u, (u - 1) * 100))
print('median wall %.2fx, median user %.2fx' % (statistics.median(rw), statistics.median(uw)))
PY
  ;;

bd)
  python3 "$HERE/bdrate.py" "$2" "$3"
  ;;

*)
  sed -n '2,20p' "$0"
  exit 1
  ;;
esac
