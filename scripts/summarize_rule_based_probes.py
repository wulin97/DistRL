#!/usr/bin/env python3
"""按 docs/PROBE_RULE_BASED_2026-11-13.md 中事先写定的判据汇总规则化探针。"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

DIR = Path("outputs/fixed_data_probe/rule_based/ablation")
M = ("cat_huber", "cat_brier", "mean_ce")
A, S, T = ("adam", 3e-4, "all"), ("sgd", 0.03, "all"), ("adam", 3e-4, "trunk")


def val(d, cond, m, u, mask, key):
    x = [row[mask][key] for r in d["runs"] if (r["optimizer"], r["lr"], r["subset"]) == cond and r["method"] == m
         for row in r["rows"] if row["update"] == u and row[mask][key] is not None]
    return float(np.mean(x)) if x else float("nan")


def main():
    tally = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    lines = []
    for f in sorted(DIR.glob("*.json")):
        d = json.loads(f.read_text())
        task = d["env"].replace("dm_control/", "").replace("-v0", "")
        name = f"{task} s{d['seed']} {d['initial_method']}-init {d['old_step']//1000}k->{d['new_step']//1000}k"
        q0 = val(d, A, "mean_ce", 0, "all", "q_mae")
        informative = any(val(d, c, m, 400, "all", "q_mae") <= .5 * q0 for c in (A, S) for m in M)
        sq = {m: val(d, S, m, 400, "all", "q_mae") for m in M}
        aq = {m: val(d, A, m, 100, "all", "q_mae") for m in M}
        gap_all = val(d, A, "mean_ce", 100, "all", "overlap") - val(d, A, "cat_brier", 100, "all", "overlap")
        gap_tr = val(d, T, "mean_ce", 100, "all", "overlap") - val(d, T, "cat_brier", 100, "all", "overlap")
        nconf = d["valid_mask_sizes"]["conflict"]
        lines.append(f"{name:48s} q0={q0:6.3f} {'INFO' if informative else 'uninf'} | SGD Q400 H/B/C "
                     + "/".join(f"{sq[m]:.2f}" for m in M) + " | Adam Q100 H/B/C " + "/".join(f"{aq[m]:.2f}" for m in M)
                     + f" | gap all {gap_all:+.2f} trunk {gap_tr:+.2f} | conflict n={nconf}")
        if not informative:
            tally[task]["uninformative"][0] += 1
            continue
        tally[task]["informative"][0] += 1
        t = tally[task]
        t["(i) SGD: CE lowest Q"][1] += 1
        t["(i) SGD: CE lowest Q"][0] += sq["mean_ce"] < min(sq["cat_huber"], sq["cat_brier"])
        if nconf >= 20:
            t["(i') SGD conflict: CE < Cat-Huber"][1] += 1
            t["(i') SGD conflict: CE < Cat-Huber"][0] += (val(d, S, "mean_ce", 400, "conflict", "q_mae")
                                                          < val(d, S, "cat_huber", 400, "conflict", "q_mae"))
        if gap_all >= .1:
            t["(ii) trunk keeps CE-Brier gap (given gap)"][1] += 1
            t["(ii) trunk keeps CE-Brier gap (given gap)"][0] += gap_tr >= .1
        t["Adam gap CE-Brier >= 0.1 exists"][1] += 1
        t["Adam gap CE-Brier >= 0.1 exists"][0] += gap_all >= .1
        t["masking: Adam Q100 Cat-Huber <= CE"][1] += 1
        t["masking: Adam Q100 Cat-Huber <= CE"][0] += aq["cat_huber"] <= aq["mean_ce"]
    print("\n".join(lines))
    print()
    keys = ["(i) SGD: CE lowest Q", "(i') SGD conflict: CE < Cat-Huber", "(ii) trunk keeps CE-Brier gap (given gap)",
            "Adam gap CE-Brier >= 0.1 exists", "masking: Adam Q100 Cat-Huber <= CE"]
    total = defaultdict(lambda: [0, 0])
    for task, t in tally.items():
        print(f"== {task}: informative {t['informative'][0]}, uninformative {t['uninformative'][0]}")
        for k in keys:
            if t[k][1]:
                print(f"   {k:45s} {t[k][0]}/{t[k][1]}")
                total[k][0] += t[k][0]; total[k][1] += t[k][1]
    print("== ALL")
    for k in keys:
        print(f"   {k:45s} {total[k][0]}/{total[k][1]}")


if __name__ == "__main__":
    main()
