#!/bin/bash
# Thread-invariance canary: encode one small clip with 1 worker and with 8,
# then compare the bitstreams byte-for-byte. Fast enough to run before every
# push; it catches the class of bug where an "exact" encoder change is only
# exact for particular thread counts (row-MT schedule, per-worker context,
# early-exit bounds keyed on best_rd, ...), and any encode crash.
#
#   tools/canary.sh              quick check, ~1-2 s
#   tools/canary.sh --deep       loral 720p/32f/QP190, ~80 s; the clip that
#                                exposed both the intraBC 4.7 dB regression and
#                                the MLP HOG stack overflow
#   tools/canary.sh --enc PATH   use a different encoder binary
#   tools/canary.sh --ignore-thread-diff
#                                still run every thread count and fail on
#                                encode crashes, but accept differing streams
#                                across thread counts (exit 0 with a warning)
#
# When /tmp/avm-encode-slot.sh exists, encodes are routed through it (the
# shared encode-slot semaphore); set CANARY_SLOT=0 to disable.
#
# Exit status: 0 identical (or differing when --ignore-thread-diff),
# 1 streams differ, 2 setup/encode failure.
#
# Note: this checks bit-exactness across thread counts, not rate or quality.
# The full gate (tools/approx/multiclip.sh) stays a batch-milestone check.
set -u

ROOT=$(cd "$(dirname "$0")/.." && pwd)
ENC=${ENC:-$ROOT/build-cpu/avmenc}
DEEP=0
IGNORE_THREAD_DIFF=0
CLIP=${CLIP:-}
LIMIT=${LIMIT:-}
QP=${QP:-}
THREADS=${THREADS:-"1 8"}

usage() {
  awk 'NR > 1 && /^set -u/ { exit } NR > 1 { print }' "$0"
  exit 2
}

while [ $# -gt 0 ]; do
  case "$1" in
    --deep) DEEP=1; shift ;;
    --enc) ENC=$2; shift 2 ;;
    --clip) CLIP=$2; shift 2 ;;
    --limit) LIMIT=$2; shift 2 ;;
    --qp) QP=$2; shift 2 ;;
    --ignore-thread-diff|--allow-thread-diff) IGNORE_THREAD_DIFF=1; shift ;;
    -h|--help) usage ;;
    *) echo "unknown argument: $1" >&2; usage ;;
  esac
done

[ -x "$ENC" ] || { echo "encoder not found: $ENC" >&2; exit 2; }

ENC_CMD=("$ENC")
if [ "${CANARY_SLOT:-1}" = 1 ] && [ -f /tmp/avm-encode-slot.sh ]; then
  ENC_CMD=(bash /tmp/avm-encode-slot.sh "$ENC")
fi

find_clip() {
  for c in "$@"; do
    [ -f "$c" ] && { echo "$c"; return 0; }
  done
  return 1
}

if [ -n "$CLIP" ]; then
  [ -f "$CLIP" ] || { echo "clip not found: $CLIP" >&2; exit 2; }
else
  if [ "$DEEP" = 1 ]; then
    LIMIT=${LIMIT:-32}
    QP=${QP:-190}
    CLIP=$(find_clip \
      "$HOME/work/av2enc/testdata/loral_1440x720_60f.y4m" \
      "$ROOT/test/loral_1440x720_60f.y4m") || true
    [ -z "$CLIP" ] && echo "warning: loral clip not found; --deep will not reproduce the known regressions" >&2
  else
    LIMIT=${LIMIT:-4}
    QP=${QP:-235}
    CLIP=$(find_clip \
      "$HOME/work/av2enc/testdata/nasa_480x240_30fps_60f.y4m" \
      "$HOME/work/av2enc/testdata/nasa_1440x720_60f.y4m" \
      "$ROOT/test/nasa_480x240_30fps_60f.y4m") || true
  fi
fi

TMP=$(mktemp -d "${TMPDIR:-/tmp}/avm-canary.XXXXXX") || exit 2
trap 'rm -rf "$TMP"' EXIT

if [ -z "$CLIP" ]; then
  # No test clip available: synthesize a deterministic one (no dependencies).
  W=480; H=240
  [ "$DEEP" = 1 ] && { W=640; H=360; }
  CLIP=$TMP/synth.y4m
  python3 - "$CLIP" "$W" "$H" "$LIMIT" <<'PY' || exit 2
import sys
path, w, h, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
fs = w * h * 3 // 2
y = bytearray(w * h)
uv = bytearray(w * h // 2)
with open(path, 'wb') as f:
    f.write(b'YUV4MPEG2 W%d H%d F30:1 Ip C420jpeg\n' % (w, h))
    for t in range(n):
        for r in range(h):
            base = (r * 255) // max(h - 1, 1)
            row = r * w
            for c in range(w):
                y[row + c] = (base + c * 3 + t * 7 + ((r ^ c) & 7)) & 255
        uv[:] = bytes(((i * 13 + t * 5) & 255) for i in range(len(uv)))
        f.write(b'FRAME\n'); f.write(y); f.write(uv)
PY
fi

echo "canary: $(basename "$CLIP") limit=$LIMIT qp=$QP threads='$THREADS'"
echo "encoder: $ENC"

fail=0
first=""
for t in $THREADS; do
  out=$TMP/t$t.ivf
  t0=$(date +%s)
  "${ENC_CMD[@]}" --good --cpu-used=8 --limit="$LIMIT" --end-usage=q --qp="$QP" \
         -t "$t" -o "$out" "$CLIP" >"$TMP/t$t.log" 2>&1
  rc=$?
  t1=$(date +%s)
  if [ $rc -ne 0 ] || [ ! -s "$out" ]; then
    echo "FAIL: -t $t encode failed (rc=$rc)" >&2
    tail -5 "$TMP/t$t.log" >&2
    exit 2
  fi
  sum=$(md5 -q "$out" 2>/dev/null || md5sum "$out" | cut -d' ' -f1)
  size=$(wc -c <"$out" | tr -d ' ')
  echo "  -t $t: $((t1 - t0)) s, $size bytes, $sum"
  if [ -z "$first" ]; then
    first=$sum
  elif [ "$sum" != "$first" ]; then
    fail=1
  fi
done

if [ "$fail" -ne 0 ] && [ "$IGNORE_THREAD_DIFF" = 1 ]; then
  echo "WARN: bitstream depends on thread count (ignored by --ignore-thread-diff)"
  echo "PASS: all thread counts encoded without failure"
  exit 0
fi
if [ "$fail" -ne 0 ]; then
  echo "FAIL: bitstream depends on thread count"
  echo "      (bisect with: git bisect start <bad> <good>; this script as the run predicate)"
  exit 1
fi

echo "PASS: identical across threads '$THREADS'"
exit 0
