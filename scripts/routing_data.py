"""第 5.2 节的数据：三个任务上拆分 critic 的逐 seed AUC；运行本文件写出 tables/split_contrasts.tex（附录 A）。"""
import csv, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/online_tests"))
from analyze_online_tests import boot_diff  # noqa: E402

NEW = json.loads((ROOT / "outputs/trunk_split_tasks/results/curves.json").read_text())
OLD = json.loads((ROOT / "outputs/online_tests/results/curves.json").read_text())


def _runs(d, stage, variant, key):
    return {r["job"]["seed"]: r[key] for r in d.values() if r["job"]["stage"] == stage and r["job"]["variant"] == variant}


def _csv(path, method, key):
    return {int(r["seed"]): float(r[key]) for r in csv.DictReader(open(ROOT / path)) if r["method"] == method and int(r["seed"]) < 5}


def split_auc():
    """{任务: {critic: [五个 seed 的 AUC]}}；Shared-CE 的内部名为 split_brier_head_ce_trunk。"""
    sh, ou = "split_brier_head_ce_trunk", "split_ce_head_brier_trunk"
    e1, gp, k = "outputs/factorial_e1_brier/takeoff_runs.csv", "outputs/gradient_paths/takeoff_runs.csv", "auc_50k_500k"
    out = {"Humanoid-Walk": {"both": _csv(gp, "mean_ce", k), "shared": _runs(OLD, "appg-g1b-split", sh, k),
                             "output": _runs(OLD, "appg-g1b-split", ou, k), "brier": _csv(e1, "cat_brier", k),
                             "huber": _csv(gp, "p2_split", k)}}
    for name, stage, rep in (("Humanoid-Run", "appg-g1b-split-humanoid-run", "rep_dmc5"), ("H1-Slide", "appg-g1b-split-h1-slide", "rep_h15")):
        f = f"outputs/cross_task_replication/{rep}/runs.csv"
        out[name] = {"both": _csv(f, "mean_ce", "auc"), "shared": _runs(NEW, stage, sh, "auc_100k_500k"),
                     "output": _runs(NEW, stage, ou, "auc_100k_500k"), "brier": _csv(f, "cat_brier", "auc")}
    out = {t: {m: [v[s] for s in sorted(v)] for m, v in d.items()} for t, d in out.items()}
    assert all(len(v) == 5 for d in out.values() for v in d.values())
    return out


if __name__ == "__main__":
    D = split_auc()
    cols = (("shared", "brier"), ("output", "brier"), ("shared", "both"), ("output", "both"), ("shared", "output"))
    L = [r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule",
         r" & \multicolumn{1}{c}{Shared-CE} & \multicolumn{1}{c}{Output-CE} & \multicolumn{1}{c}{Shared-CE} & \multicolumn{1}{c}{Output-CE} & \multicolumn{1}{c}{Shared-CE} \\",
         r"Task & \multicolumn{1}{c}{$-$ Both-Brier} & \multicolumn{1}{c}{$-$ Both-Brier} & \multicolumn{1}{c}{$-$ Both-CE} & \multicolumn{1}{c}{$-$ Both-CE} & \multicolumn{1}{c}{$-$ Output-CE} \\", r"\midrule"]
    for t, d in D.items():
        c = [t]
        for a, b in cols:
            e, ci = boot_diff(d[a], d[b]); core = f"{e:+.0f}"
            c.append(r"$%s$\,{\scriptsize$[%+.0f,%+.0f]$}" % (r"\mathbf{%s}" % core if ci[0] > 0 or ci[1] < 0 else core, *ci))
        L.append(" & ".join(c) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (ROOT / "paper/tables").mkdir(parents=True, exist_ok=True)
    (ROOT / "paper/tables/split_contrasts.tex").write_text("\n".join(L) + "\n"); print("\n".join(L))
