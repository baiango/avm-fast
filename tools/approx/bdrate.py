#!/usr/bin/env python3
"""BD-rate between two RD curves.

Input: two files, each "psnr_kbps<TAB>rate_kbps<TAB>psnr_db" per line (QP label
first). Usage:

  bdrate.py base.txt cand.txt

Rate is interpolated in log10(rate) as a function of PSNR over the PSNR range
covered by *both* curves. The default integrator is piecewise linear between the
measured points, which is the well-defined choice for 3-point curves (the
classic Bjøntegaard cubic needs at least 4 points). With 4 or more points
--cubic uses the standard cubic-polyline-and-integrate method.

Positive result = candidate needs more rate for the same PSNR.
"""
import sys

import numpy as np


def load(path):
    pts = []
    for line in open(path):
        line = line.split('#')[0].strip()
        if not line:
            continue
        f = line.replace(',', ' ').split()
        pts.append((float(f[2]), float(f[1])))  # (psnr, kbps)
    return sorted(pts)


def interp_linear(pts, grid):
    p = np.array([x[0] for x in pts])
    r = np.log10(np.array([x[1] for x in pts]))
    return np.interp(grid, p, r)


def cubic_curve(pts, grid):
    # Least-squares cubic through the measured points, integrated over the
    # overlap. Close to the classic Bjontegaard piecewise-cubic for the
    # well-spaced curves measured here.
    p = np.array([x[0] for x in pts])
    r = np.log10(np.array([x[1] for x in pts]))
    deg = min(3, len(p) - 1)
    coef = np.polyfit(p, r, deg)
    return np.polyval(coef, grid)


def bdrate(base, cand, method='linear'):
    lo = max(base[0][0], cand[0][0])
    hi = min(base[-1][0], cand[-1][0])
    if hi <= lo:
        return None, lo, hi
    grid = np.linspace(lo, hi, 401)
    fn = cubic_curve if method == 'cubic' else interp_linear
    d = fn(cand, grid) - fn(base, grid)
    # average of the difference == difference of integrals over the range
    return (10 ** (np.trapezoid(d, grid) / (hi - lo)) - 1.0) * 100, lo, hi


if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    method = 'cubic' if '--cubic' in sys.argv else 'linear'
    base, cand = load(args[0]), load(args[1])
    if len(base) >= 4 and len(cand) >= 4:
        method_used = 'cubic'
    else:
        method_used = method if method == 'linear' else 'linear'
    bd, lo, hi = bdrate(base, cand, method_used)
    if bd is None:
        print(f'BD-rate: no overlapping PSNR range ({lo:.2f}-{hi:.2f} dB)')
        sys.exit(2)
    print(f'BD-rate: {bd:+.3f} %  (overlap {lo:.2f}-{hi:.2f} dB, {method_used})')
