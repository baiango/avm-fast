#!/usr/bin/env python3
# Copyright (c) 2026, Alliance for Open Media. All rights reserved.
#
# Replay the AV2_RD_SHLIST dump into the containment / RD-loss table.
#
# Usage:
#   tools/rd_shlist.py rd_shlist.txt [--markdown]
#
# The encoder records, per 128x128 / 64x64 inter-mode search, every accepted
# inter trial with its final RD rate/distortion/cost, its predictor inputs and
# the SSE of the predictor it built (through av2_enc_build_inter_predictor()).
# This tool replays the ranking decisions only; it does not need the source.

import sys
from collections import defaultdict

BSIZE = {12: "64x64", 15: "128x128"}
K_LIST = (1, 2, 4, 8, 16)

# score modes: (key, label)
SCORES = (
    ("sse", "dist-only (SSE)"),
    ("proxy", "SSE + mv/ref bit proxy"),
    ("true_rate", "SSE + actual trial rate"),
)


def parse(path):
    blocks = {}
    trials = defaultdict(list)
    with open(path, "r") as f:
        for line in f:
            p = line.split()
            if not p:
                continue
            tag = p[0]
            if tag == "B":
                b = {
                    "seq": int(p[1]),
                    "frame": int(p[2]),
                    "bsize": int(p[3]),
                    "mi_row": int(p[4]),
                    "mi_col": int(p[5]),
                    "rdmult": int(p[6]),
                    "bd": int(p[7]),
                }
                b["trials"] = []
                b["winner"] = -1
                b["final"] = None
                blocks[b["seq"]] = b
            elif tag == "T":
                v = [int(x) for x in p[1:]]
                if len(v) != 29:
                    raise ValueError("bad T record: %r" % line)
                t = {
                    "seq": v[0],
                    "idx": v[1],
                    "mode": v[2],
                    "ref0": v[3],
                    "ref1": v[4],
                    "mv0r": v[5],
                    "mv0c": v[6],
                    "mv1r": v[7],
                    "mv1c": v[8],
                    "prec": v[9],
                    "maxprec": v[10],
                    "interp": v[11],
                    "motion": v[12],
                    "comp_group": v[13],
                    "comp_type": v[14],
                    "is_comp": v[15],
                    "skip": v[16],
                    "refinemv": v[17],
                    "bawp0": v[18],
                    "bawp1": v[19],
                    "cwp": v[20],
                    "amvd": v[21],
                    "rate": v[22],
                    "dist": v[23],
                    "rdcost": v[24],
                    "sse_y": v[25],
                    "sse_u": v[26],
                    "sse_v": v[27],
                    "proxy_bits": v[28],
                }
                t["sse"] = t["sse_y"] + t["sse_u"] + t["sse_v"]
                trials[t["seq"]].append(t)
            elif tag == "E":
                v = [int(x) for x in p[1:]]
                if len(v) != 14:
                    raise ValueError("bad E record: %r" % line)
                seq = v[0]
                if seq not in blocks:
                    continue
                blocks[seq]["ntrials"] = v[1]
                blocks[seq]["winner"] = v[2]
                blocks[seq]["final"] = {
                    "rate": v[3],
                    "dist": v[4],
                    "rdcost": v[5],
                    "mode": v[6],
                    "ref0": v[7],
                    "ref1": v[8],
                    "mv0r": v[9],
                    "mv0c": v[10],
                    "mv1r": v[11],
                    "mv1c": v[12],
                    "prec": v[13],
                }
    for seq, b in blocks.items():
        b["trials"] = trials.get(seq, [])
    return blocks


def score(t, kind, rdmult):
    bd = t.get("_bd", 8)
    sse8 = t["sse"] if bd <= 8 else (t["sse"] >> (2 * (bd - 8)))
    if kind == "sse":
        return sse8
    if kind == "proxy":
        return rdmult * t["proxy_bits"] + 128 * sse8
    # rd_stats.rate is bits << 9; RDCOST(r,d) = r*rdmult/512 + 128*d8.
    return (rdmult * t["rate"]) // 512 + 128 * sse8


def ranked(trials, kind, rdmult, bd):
    for t in trials:
        t["_bd"] = bd
    order = sorted(trials, key=lambda t: (score(t, kind, rdmult), t["rdcost"]))
    return order


def analyse(blocks, kind):
    rows = []
    for b in blocks.values():
        ts = b["trials"]
        if not ts or b["final"] is None or len(ts) < 2:
            continue
        for t in ts:
            t["_bd"] = b["bd"]
        win_idx = b["winner"]
        win = next((t for t in ts if t["idx"] == win_idx), None)
        if win is None:
            win = min(ts, key=lambda t: t["rdcost"])
        order = ranked(ts, kind, b["rdmult"], b["bd"])
        # Dense rank: ties on score share the best rank.
        win_score = score(win, kind, b["rdmult"])
        rank = 1 + sum(
            1 for t in ts if (t is not win and score(t, kind, b["rdmult"]) < win_score)
        )
        rec = {
            "bsize": b["bsize"],
            "class": "compound" if win["is_comp"] else "single",
            "n": len(ts),
            "rank": rank,
            "win_rd": win["rdcost"],
            "win_rate": win["rate"],
            # MB_MODE_COUNT == 30; modes 0..12 are intra, 13..29 inter.
            "final_is_inter": 13 <= b["final"]["mode"] < 30,
            "win_is_final": (
                b["final"]["mode"] == win["mode"]
                and b["final"]["ref0"] == win["ref0"]
                and b["final"]["ref1"] == win["ref1"]
            ),
        }
        for K in K_LIST:
            short = order[:K]
            best = min(short, key=lambda t: t["rdcost"])
            rec["loss_rd_%d" % K] = best["rdcost"] - win["rdcost"]
            rec["loss_rate_%d" % K] = best["rate"] - win["rate"]
            rec["miss_%d" % K] = rank > K
        rows.append(rec)
    return rows


def report(blocks):
    if not blocks:
        print("no blocks")
        return
    groups = [("all", lambda r: True)]
    for bs in (15, 12):
        groups.append((BSIZE[bs], lambda r, bs=bs: r["bsize"] == bs))
        for cls in ("single", "compound"):
            groups.append(
                (
                    "%s/%s" % (BSIZE[bs], cls),
                    lambda r, bs=bs, cls=cls: r["bsize"] == bs and r["class"] == cls,
                )
            )

    for kind, label in SCORES:
        rows = analyse(blocks, kind)
        if not rows:
            continue
        print("\n== %s ==" % label)
        print("-- containment, all blocks with >=2 inter trials")
        print(
            "%-16s %5s %7s %7s %7s %7s %7s"
            % ("group", "N", "K=1", "K=2", "K=4", "K=8", "K=16")
        )
        for name, pred in groups:
            g = [r for r in rows if pred(r)]
            if not g:
                continue
            cont = [sum(1 for r in g if not r["miss_%d" % K]) / len(g) for K in K_LIST]
            print(
                "%-16s %5d %6.1f%% %6.1f%% %6.1f%% %6.1f%% %6.1f%%"
                % (name, len(g), 100 * cont[0], 100 * cont[1], 100 * cont[2],
                   100 * cont[3], 100 * cont[4])
            )

        # A block with <=K trials is contained by construction, so the
        # meaningful containment is over blocks that actually have to drop
        # candidates.  This table also reports the shortlist's RD loss:
        # min RD among the K SSE-best minus the RD winner (zero if contained).
        print("-- non-trivial blocks (n > K): containment and shortlist RD loss")
        print(
            "%-16s %2s %5s %7s %12s %9s %12s %8s"
            % ("group", "K", "N_k", "cont", "sumloss rd", "loss %", ">1% blk",
               "miss")
        )
        for name, pred in groups:
            g = [r for r in rows if pred(r)]
            if not g:
                continue
            for K in K_LIST:
                gk = [r for r in g if r["n"] > K]
                if not gk:
                    continue
                cont = sum(1 for r in gk if not r["miss_%d" % K])
                loss = sum(r["loss_rd_%d" % K] for r in gk)
                win_rd = sum(r["win_rd"] for r in gk)
                n_big = sum(
                    1 for r in gk if r["loss_rd_%d" % K] * 100 > r["win_rd"]
                )
                misses = sum(1 for r in gk if r["miss_%d" % K])
                print(
                    "%-16s %2d %5d %6.1f%% %12d %8.2f%% %7s %8d"
                    % (name, K, len(gk), 100.0 * cont / len(gk), loss,
                       100.0 * loss / win_rd if win_rd else 0.0,
                       "%d/%d" % (n_big, len(gk)), misses)
                )
        if kind == "sse":
            print("-- loss of the K=1 SSE choice (all blocks)")
            print(
                "%-16s %5s %12s %10s %12s %12s"
                % ("group", "N", "sumloss rd", "loss %", ">1% blk", "sumloss rate")
            )
            for name, pred in groups:
                g = [r for r in rows if pred(r)]
                if not g:
                    continue
                loss = sum(r["loss_rd_1"] for r in g)
                win_rd = sum(r["win_rd"] for r in g)
                lr = sum(r["loss_rate_1"] for r in g)
                n_big = sum(1 for r in g if r["loss_rd_1"] * 100 > r["win_rd"])
                print(
                    "%-16s %5d %12d %9.2f%% %9s %12d"
                    % (name, len(g), loss, 100.0 * loss / win_rd if win_rd else 0.0,
                       "%d/%d" % (n_big, len(g)), lr)
                )

    counts = defaultdict(int)
    for b in blocks.values():
        counts[len(b["trials"])] += 1
    total = sum(counts.values())
    trials = sum(k * v for k, v in counts.items())
    print(
        "\ntrial count per recorded block (all sizes): total blocks=%d, trials=%d, "
        "mean=%.2f, max=%d"
        % (total, trials, trials / total if total else 0.0, max(counts) if counts else 0)
    )
    print(
        "distribution: "
        + " ".join("%d:%d" % (k, counts[k]) for k in sorted(counts))
    )

    # Sanity: how often the main-loop inter winner is also the final block mode.
    rows = analyse(blocks, "sse")
    n = len(rows)
    n_inter = sum(1 for r in rows if r["final_is_inter"])
    n_match = sum(1 for r in rows if r["win_is_final"])
    print(
        "\nblocks with >=2 inter trials: %d; final block mode inter: %d (%.1f%%); "
        "final block mode same mode/refs as inter winner: %d (%.1f%%)"
        % (
            n,
            n_inter,
            100.0 * n_inter / n if n else 0.0,
            n_match,
            100.0 * n_match / n if n else 0.0,
        )
    )
    sizes = defaultdict(int)
    for r in rows:
        sizes[BSIZE[r["bsize"]]] += 1
    print("by size: " + ", ".join("%s=%d" % (k, v) for k, v in sorted(sizes.items())))


def main():
    if len(sys.argv) < 2:
        sys.exit("usage: %s rd_shlist.txt [--markdown]" % sys.argv[0])
    blocks = parse(sys.argv[1])
    report(blocks)


if __name__ == "__main__":
    main()
