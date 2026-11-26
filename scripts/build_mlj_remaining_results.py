#!/usr/bin/env python3
"""只读已有训练结果，重建 MLJ 稿件的 H1 长程对照和 E3 表格。"""
from __future__ import annotations

import argparse
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path

from tensorboard.backend.event_processing.event_file_loader import RawEventFileLoader
from tensorboard.compat.proto.event_pb2 import Event
from tensorboard.util.tensor_util import make_ndarray

from replication_reuse import MATCHED_TRAINING


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "aaa_latex/mlj_latex"
FINAL = 2_000_001
GRID = tuple(range(100_000, 2_000_001, 100_000)) + (FINAL,)
METHODS = ("mse", "huber", "mean_ce", "c51")
NAMES = {"mse": "MSE", "huber": "Huber", "mean_ce": "MeanCE", "c51": "C51", "cat_huber": "Cat-Huber"}
TASKS = {
    "dm_control/humanoid-walk-v0": "Humanoid-Walk",
    "dm_control/humanoid-run-v0": "Humanoid-Run",
    "dm_control/dog-run-v0": "Dog-Run",
    "h1hand-run-v0": "H1-Run",
    "h1hand-slide-v0": "H1-Slide",
}
BASE_STAGES = {
    "dm_control/dog-run-v0": "confirmatory-core3",
    "dm_control/humanoid-walk-v0": "confirmatory-dmc3",
    "dm_control/humanoid-run-v0": "confirmatory-dmc3",
    "h1hand-run-v0": "confirmatory-h1-3",
    "h1hand-slide-v0": "confirmatory-h1-3",
}
E3_STAGE = "factorial-e3-policy-noise-02"
H1_STAGE = "factorial-e1-h1-cat-huber-2m"
# 这些差异只影响记录，或是当前变体完全不使用的扩展配置。
IGNORED_CONFIG_KEYS = {
    "experiment_stage", "track", "wandb_project_name", "wandb_entity", "output_dir",
    "save_physics_state", "auxiliary_loss_weight", "hl_gauss_sigma_bins",
}


def relative(path: Path) -> str:
    return str(path.relative_to(ROOT))


def curve_from_events(run: Path) -> dict[int, float]:
    """先筛二进制记录中的标签，避免逐条解析数百万无关日志。"""
    paths = sorted(run.glob("events.out.tfevents.*"))
    if len(paths) != 1:
        raise ValueError(f"Expected exactly one event file: {run}")
    curve = {}
    for record in RawEventFileLoader(str(paths[0])).Load():
        if b"eval/mean_return" not in record:
            continue
        event = Event.FromString(record)
        for value in event.summary.value:
            if value.tag == "eval/mean_return":
                number = float(make_ndarray(value.tensor)) if value.HasField("tensor") else float(value.simple_value)
                if event.step in curve:
                    raise ValueError(f"Duplicate evaluation step {event.step}: {run}")
                curve[event.step] = number
    return curve


def normalized_auc(curve: dict[int, float]) -> float:
    return sum((curve[a] + curve[b]) * (b - a) / 2 for a, b in zip(GRID[:-1], GRID[1:])) / (FINAL - GRID[0])


def select(stage: str, env: str, method: str, seed: int, noise: float) -> dict:
    pattern = f"{stage}__{env.replace('/', '_')}__{method}__seed{seed}__*/config.json"
    configs = sorted((ROOT / "outputs/runs").glob(pattern))
    complete, incomplete = [], []
    for path in configs:
        checkpoint = ROOT / "outputs/checkpoints" / path.parent.name / f"step_{FINAL:09d}.pt"
        (complete if checkpoint.is_file() else incomplete).append(path)
    if len(complete) > 1:
        raise ValueError(f"More than one completed run: {pattern}")
    result = {"env_id": env, "method": method, "seed": seed, "stage": stage,
              "policy_noise": noise, "complete": bool(complete),
              "excluded_incomplete_run_dirs": [relative(p.parent) for p in incomplete]}
    if not complete:
        for path in incomplete:
            cp = sorted((ROOT / "outputs/checkpoints" / path.parent.name).glob("step_*.pt"))
            result["latest_saved_checkpoint"] = relative(cp[-1]) if cp else None
        return result
    path = complete[0]
    config = json.loads(path.read_text())
    expected = {**MATCHED_TRAINING, "env_id": env, "critic_variant": method, "seed": seed,
                "policy_noise": noise, "total_timesteps": FINAL, "eval_frequency": 100_000,
                "save_frequency": 500_000, "save_model": True}
    mismatches = {k: [config.get(k), v] for k, v in expected.items() if config.get(k) != v}
    if mismatches:
        raise ValueError(f"Mismatched configuration {path}: {mismatches}")
    curve = curve_from_events(path.parent)
    missing = set(GRID) - set(curve)
    if missing:
        raise ValueError(f"Incomplete evaluation grid {path}: {missing}")
    result.update({"run_dir": relative(path.parent), "checkpoint": relative(ROOT / "outputs/checkpoints" / path.parent.name / f"step_{FINAL:09d}.pt"),
                   "config": config, "curve": curve, "final_return": curve[FINAL],
                   "return_2000000": curve[2_000_000], "auc": normalized_auc(curve)})
    return result


def stats(rows: list[dict]) -> dict:
    done = [r for r in rows if r["complete"]]
    result = {"n": len(done), "seeds": [r["seed"] for r in done], "expected_n": 3}
    for metric in ("final_return", "auc"):
        values = [r[metric] for r in done]
        result[metric + "_mean"] = statistics.mean(values) if values else None
        result[metric + "_sd"] = statistics.stdev(values) if len(values) > 1 else None
    return result


def config_diff(a: dict, b: dict, allowed: set[str]) -> dict:
    keys = (a.keys() | b.keys()) - allowed - IGNORED_CONFIG_KEYS
    diff = {k: [a.get(k), b.get(k)] for k in keys if a.get(k) != b.get(k)}
    if diff:
        raise ValueError(f"Unexpected between-stage config differences: {diff}")
    return {k: [a.get(k), b.get(k)] for k in (a.keys() | b.keys()) if a.get(k) != b.get(k)}


def cell(entry: dict, metric: str) -> str:
    if entry["n"] != 3:
        return r"\textemdash"
    return f"${entry[metric + '_mean']:.1f}$\\,{{\\scriptsize$\\pm{entry[metric + '_sd']:.1f}$}}"


def table(headers: list[str], rows: list[list[str]]) -> str:
    return "\\begin{tabular}{@{}" + "l" + "r" * (len(headers) - 1) + "@{}}\n\\toprule\n" + " & ".join(headers) + " \\\\\n\\midrule\n" + "\n".join(" & ".join(row) + " \\\\" for row in rows) + "\n\\bottomrule\n\\end{tabular}\n"


def render_tables(output: dict) -> None:
    summary, gaps = output["summary"], output["gaps"]
    dmc_tasks, h1_tasks = tuple(TASKS)[:3], tuple(TASKS)[3:]
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    for metric, suffix in (("final_return", "final"), ("auc", "auc")):
        e3_rows = []
        for env in dmc_tasks:
            for noise in ("0.0", "0.2"):
                e3_rows.append([TASKS[env] + " ($\\sigma=" + noise + "$)"] + [cell(summary[env][noise][m], metric) for m in METHODS])
        (OUT / f"tables/remaining_e3_{suffix}.tex").write_text(table(["Task / smoothing"] + [NAMES[m] for m in METHODS], e3_rows))
        h1_rows = [[TASKS[env]] + [cell(summary[env]["0.0"][m], metric) for m in ("huber", "cat_huber", "mean_ce")] for env in h1_tasks]
        (OUT / f"tables/remaining_h1_{suffix}.tex").write_text(table(["Task", "Huber", "Cat-Huber", "MeanCE"], h1_rows))
    gap_rows = []
    for env in dmc_tasks:
        for noise in ("0.0", "0.2"):
            values = []
            for gap in ("gap1", "gap2", "gap3"):
                g = gaps[env][noise][gap]
                values.append(r"\textemdash" if g["final_return"] is None else f"${g['final_return']:+.1f}\\,/\\,{g['auc']:+.1f}$")
            gap_rows.append([TASKS[env] + " ($\\sigma=" + noise + "$)"] + values)
    (OUT / "tables/remaining_e3_gaps.tex").write_text(table(["Task / smoothing", "Huber $-$ MSE", "MeanCE $-$ Huber", "C51 $-$ MeanCE"], gap_rows))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--from-cache', action='store_true', help='Render tables from remaining_results.json.')
    args = parser.parse_args()
    if args.from_cache:
        render_tables(json.loads((OUT / 'remaining_results.json').read_text()))
        return
    rows = []
    dmc_tasks = tuple(TASKS)[:3]
    h1_tasks = tuple(TASKS)[3:]
    for env in dmc_tasks:
        for method in METHODS:
            for seed in range(3):
                rows.append(select(BASE_STAGES[env], env, method, seed, 0.0))
                rows.append(select(E3_STAGE, env, method, seed, 0.2))
    for env in h1_tasks:
        for method in ("huber", "cat_huber", "mean_ce"):
            for seed in range(3):
                stage = H1_STAGE if method == "cat_huber" else BASE_STAGES[env]
                rows.append(select(stage, env, method, seed, 0.0))
    summary = {}
    for env in TASKS:
        summary[env] = {}
        for noise in ((0.0, 0.2) if env in dmc_tasks else (0.0,)):
            summary[env][str(noise)] = {}
            for method in (METHODS if env in dmc_tasks else ("huber", "cat_huber", "mean_ce")):
                selected = [r for r in rows if r["env_id"] == env and r["policy_noise"] == noise and r["method"] == method]
                summary[env][str(noise)][method] = stats(selected)
    audits = []
    for row in rows:
        if not row["complete"] or row["stage"] not in (E3_STAGE, H1_STAGE):
            continue
        baseline_method = "huber" if row["stage"] == H1_STAGE else row["method"]
        baseline = next(r for r in rows if r["env_id"] == row["env_id"] and r["method"] == baseline_method
                        and r["seed"] == row["seed"] and r["stage"] == BASE_STAGES[row["env_id"]])
        audits.append({"run_dir": row["run_dir"], "baseline_run_dir": baseline["run_dir"],
                       "differences": config_diff(baseline["config"], row["config"], {"critic_variant", "policy_noise"})})
    state_e3 = json.loads((ROOT / "outputs/launcher_logs/factorial_e3/state.json").read_text())
    state_h1 = json.loads((ROOT / "outputs/launcher_logs/factorial_e1_h1/state.json").read_text())
    gaps = {}
    for env in dmc_tasks:
        gaps[env] = {}
        for noise in ("0.0", "0.2"):
            methods = summary[env][noise]
            gaps[env][noise] = {}
            for name, left, right in (("gap1", "mse", "huber"), ("gap2", "huber", "mean_ce"), ("gap3", "mean_ce", "c51")):
                gaps[env][noise][name] = {
                    metric: methods[right][metric + "_mean"] - methods[left][metric + "_mean"]
                    if methods[left]["n"] == methods[right]["n"] == 3 else None for metric in ("final_return", "auc")}
    output = {"generated_at_utc": datetime.now(timezone.utc).isoformat(),
              "protocol": {"evaluation": "10 deterministic episodes from original training event logs; no new evaluation; not E0 fixed 30-reset", "training_seeds": [0, 1, 2], "final_step": FINAL,
                           "auc_steps": list(GRID), "auc_definition": "trapezoidal integral divided by 1900001 vector steps", "std_definition": "sample SD across independent training seeds", "missing_policy": "no three-seed mean in manuscript for incomplete cells; partial values retained in JSON only", "comparison_scope": "descriptive; equal eval count and cadence but resets are not paired/fixed across methods or noise conditions"},
              "queue_snapshot": {"e3": state_e3, "h1_cat_huber": state_h1}, "summary": summary, "gaps": gaps,
              "config_comparisons": audits, "runs": rows}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "tables").mkdir(exist_ok=True)
    (OUT / "remaining_results.json").write_text(json.dumps(output, indent=2) + "\n")
    render_tables(output)
    print(json.dumps({"summary": summary, "gaps": gaps}, indent=2))


if __name__ == "__main__":
    main()
