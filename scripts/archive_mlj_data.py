#!/usr/bin/env python3
"""为 MLJ 稿件整理完整输出快照的可读索引、数值轨迹和校验清单。"""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

from build_mlj_remaining_results import curve_from_events


ROOT = Path(__file__).resolve().parents[1]
MLJ = ROOT / "aaa_latex" / "mlj_latex"
DATA = MLJ / "data"
RAW = DATA / "raw_outputs"
CURATED = DATA / "curated"
INDEX = DATA / "index"
DERIVED = DATA / "derived"


def rel(path: Path) -> str:
    return path.relative_to(DATA).as_posix()


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_rows(path: Path, fields: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def source_run_id(value: str) -> str:
    # 历史 CSV 里保存过本机绝对路径；仅取稳定的 run 目录名。
    return Path(value).name


def included_run_ids() -> tuple[set[str], set[str]]:
    curves = json.loads((MLJ / "learning_curve_data.json").read_text())
    primary = {source_run_id(row["run"])
               for task in curves.values() for method in task.values() for row in method}
    if len(primary) != 144:
        raise ValueError(f"主实验应有 144 个唯一 run，实际 {len(primary)}")
    used = set(primary)
    for source in (
        "factorial_e1_brier/takeoff_runs.csv",
        "gradient_paths/takeoff_runs.csv",
        "cross_task_replication/rep_dmc5/runs.csv",
        "cross_task_replication/rep_h15/runs.csv",
    ):
        used.update(source_run_id(row["run_dir"]) for row in read_rows(RAW / source))
    remaining = json.loads((MLJ / "remaining_results.json").read_text())
    used.update(source_run_id(row["run_dir"])
                for row in remaining["runs"] if row.get("complete") and row.get("run_dir"))
    used.update(path.parent.name for path in
                (RAW / "runs").glob("factorial-e2-hl-gauss-2m__*/config.json"))
    return primary, used


def stage_role(stage: str) -> str:
    if stage.startswith(("pilot", "support-vmax")):
        return "exploratory_pilot"
    if stage.startswith("mechanism-gap3"):
        return "mechanism_probe"
    if stage.startswith("mechanism-gap2"):
        return "early_mechanism_and_reused_E1"
    if stage.startswith("confirmatory"):
        return "primary_or_interrupted_replacement"
    if stage.startswith("factorial-e3"):
        return "target_smoothing_E3"
    if stage.startswith("factorial-e2"):
        return "soft_label_E2"
    if stage.startswith("factorial-e1-h1"):
        return "long_H1_head_control"
    if stage.startswith("factorial"):
        return "early_loss_or_path_intervention"
    if stage.startswith("replication"):
        return "cross_task_replication"
    return "other"


def run_and_checkpoint_indexes(primary: set[str], used: set[str]) -> list[dict]:
    runs = []
    checkpoints = []
    config_paths = sorted((RAW / "runs").glob("*/config.json"))
    for config_path in config_paths:
        run_id = config_path.parent.name
        config = json.loads(config_path.read_text())
        stage = str(config.get("experiment_stage") or run_id.split("__", 1)[0])
        saved = sorted((RAW / "checkpoints" / run_id).glob("*.pt"))
        final_name = f"step_{int(config['total_timesteps']):09d}.pt"
        event_files = sorted(config_path.parent.glob("events.out.tfevents.*"))
        for path in saved:
            checkpoints.append({
                "run_id": run_id, "step": path.stem.removeprefix("step_"),
                "bytes": path.stat().st_size, "path": rel(path),
            })
        runs.append({
            "run_id": run_id, "stage": stage, "role": stage_role(stage),
            "in_primary_144": int(run_id in primary),
            "used_in_manuscript_analysis": int(run_id in used),
            "task": config.get("env_id", ""),
            "method": config.get("critic_variant", ""),
            "seed": config.get("seed", ""),
            "planned_vector_steps": config.get("total_timesteps", ""),
            "final_checkpoint_present": int(any(path.name == final_name for path in saved)),
            "saved_checkpoint_count": len(saved),
            "event_file_count": len(event_files),
            "config_path": rel(config_path),
            "event_directory": rel(config_path.parent),
            "checkpoint_directory": rel(RAW / "checkpoints" / run_id),
        })
    if not runs:
        raise ValueError("原始快照中没有 run 配置")
    missing = used - {row["run_id"] for row in runs}
    if missing:
        raise ValueError("论文使用的 run 缺少配置: " + str(sorted(missing)))
    write_rows(INDEX / "run_index.csv", list(runs[0]), runs)
    write_rows(INDEX / "checkpoint_index.csv", list(checkpoints[0]), checkpoints)
    print(f"Run index: {len(runs)} runs; {len(used)} manuscript-linked; {len(checkpoints)} checkpoints")
    return runs


def evaluation_episodes() -> dict[str, int]:
    fields = ["task", "method", "seed", "reset_seed", "episode_return",
              "episode_length", "terminated", "truncated", "source_path"]
    primary, noisy, e2 = [], [], []

    def append_file(path: Path, destination: list[dict], execution: str | None = None) -> None:
        selected = [row for row in read_rows(path)
                    if execution is None or row.get("execution") == execution]
        if len(selected) != 30 or {int(r["reset_seed"]) for r in selected} != set(range(30000, 30030)):
            raise ValueError(f"30-reset 评估不完整: {path}")
        for row in selected:
            destination.append({
                "task": row["env_id"], "method": row["method"],
                "seed": row["seed"], "reset_seed": row["reset_seed"],
                "episode_return": row["return"], "episode_length": row["length"],
                "terminated": row["terminated"], "truncated": row["truncated"],
                "source_path": rel(path),
            })

    dmc_paths = sorted((RAW / "robust_final_eval" / "dmc").rglob("episodes.csv"))
    h1_paths = sorted((RAW / "mechanism_followup" / "final_policy_pair").rglob("episodes.csv"))
    e2_paths = sorted((RAW / "robust_final_eval" / "e2").rglob("episodes.csv"))
    if (len(dmc_paths), len(h1_paths), len(e2_paths)) != (72, 72, 6):
        raise ValueError("DMC/H1/E2 模型数量不匹配 72/72/6")
    for path in dmc_paths:
        append_file(path, primary)
    for path in h1_paths:
        append_file(path, primary, "deterministic")
        append_file(path, noisy, "noisy")
    for path in e2_paths:
        append_file(path, e2)
    for label, rows in (("primary_final_episodes", primary),
                        ("h1_noisy_episodes", noisy), ("hl_gauss_episodes", e2)):
        rows.sort(key=lambda r: (r["task"], r["method"], int(r["seed"]), int(r["reset_seed"])))
        write_rows(CURATED / (label + ".csv"), fields, rows)
    if (len(primary), len(noisy), len(e2)) != (4320, 2160, 180):
        raise ValueError("逐 episode 行数不匹配")
    primary_keys = {(r["task"], r["method"], r["seed"], r["reset_seed"]) for r in primary}
    if len(primary_keys) != 4320:
        raise ValueError("主实验存在重复 task/method/seed/reset")
    print("Episodes: 4320 primary, 2160 H1 noisy, 180 HL-Gauss")
    return {"primary_final": len(primary), "h1_noisy": len(noisy), "hl_gauss": len(e2)}


def evaluation_curves(runs: list[dict], used: set[str]) -> dict[str, int]:
    # 主实验和长程补跑已有逐 seed 数值；只扫描剩余短程实验的事件文件。
    primary_data = json.loads((MLJ / "learning_curve_data.json").read_text())
    remaining_data = json.loads((MLJ / "remaining_results.json").read_text())
    curves: dict[str, dict[int, float]] = {}
    origins: dict[str, str] = {}
    for task in primary_data.values():
        for method in task.values():
            for entry in method:
                run_id = source_run_id(entry["run"])
                curves[run_id] = {int(step): float(value) for step, value in entry["curve"].items()}
                origins[run_id] = "derived/learning_curve_data.json"
    for entry in remaining_data["runs"]:
        if not entry.get("complete") or not entry.get("run_dir") or not entry.get("curve"):
            continue
        run_id = source_run_id(entry["run_dir"])
        curve = {int(step): float(value) for step, value in entry["curve"].items()}
        if run_id in curves and curves[run_id] != curve:
            raise ValueError("同一 run 的两份曲线不同: " + run_id)
        curves[run_id] = curve
        origins[run_id] = "derived/remaining_results.json"
    rows = []
    for position, run in enumerate(runs, start=1):
        run_id = run["run_id"]
        if run_id not in used:
            continue
        if run_id not in curves:
            curves[run_id] = curve_from_events(RAW / "runs" / run_id)
            origins[run_id] = rel(RAW / "runs" / run_id)
        for step, value in sorted(curves[run_id].items()):
            rows.append({
                "run_id": run_id, "stage": run["stage"], "task": run["task"],
                "method": run["method"], "seed": run["seed"],
                "vector_step": step, "mean_return_10ep": repr(value),
                "source": origins[run_id],
            })
        if position % 50 == 0 or position == len(runs):
            print(f"评估曲线: 检查 {position}/{len(runs)} 个配置", flush=True)
    missing = used - curves.keys()
    if missing:
        raise ValueError("论文 run 缺少评估曲线: " + str(sorted(missing)))
    fields = ["run_id", "stage", "task", "method", "seed", "vector_step",
              "mean_return_10ep", "source"]
    write_rows(CURATED / "evaluation_curves.csv", fields, rows)
    print(f"Evaluation curves: {len(curves)} runs, {len(rows)} points")
    return {"evaluation_curve_run_ids": len(used), "evaluation_curve_rows": len(rows)}


def copy_derived() -> None:
    DERIVED.mkdir(parents=True, exist_ok=True)
    for name in ("assets_manifest.json", "learning_curve_data.json", "remaining_results.json"):
        shutil.copy2(MLJ / name, DERIVED / name)


def verify_raw_copy() -> dict[str, int]:
    original = ROOT / "outputs"
    source = {path.relative_to(original): path.stat().st_size
              for path in original.rglob("*") if path.is_file()}
    snapshot = {path.relative_to(RAW): path.stat().st_size
                for path in RAW.rglob("*") if path.is_file()}
    if source != snapshot:
        missing = sorted(set(source) - set(snapshot))
        extra = sorted(set(snapshot) - set(source))
        different = sorted(k for k in source.keys() & snapshot.keys() if source[k] != snapshot[k])
        raise ValueError(f"原始快照不完整: missing={missing[:3]} extra={extra[:3]} size_different={different[:3]}")
    return {"raw_file_count": len(source), "raw_total_bytes": sum(source.values())}


def hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_paper_input_hashes() -> int:
    manifest = json.loads((MLJ / "assets_manifest.json").read_text())
    sources = manifest["sources_sha256"]
    for source, expected in sources.items():
        if not source.startswith("outputs/"):
            raise ValueError("意外的论文输入路径: " + source)
        archived = RAW / source.removeprefix("outputs/")
        if not archived.is_file() or hash_file(archived) != expected:
            raise ValueError("论文输入与已使用的图表源不一致: " + source)
    return len(sources)


def file_manifest() -> int:
    manifest = INDEX / "files_manifest.csv"
    files = sorted(path for part in (RAW, CURATED, DERIVED, INDEX)
                   for path in part.rglob("*") if path.is_file() and path != manifest)
    with manifest.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["path", "bytes", "sha256"])
        for position, path in enumerate(files, start=1):
            writer.writerow([rel(path), path.stat().st_size, hash_file(path)])
            if position % 1000 == 0 or position == len(files):
                print(f"SHA-256: {position}/{len(files)} files", flush=True)
    return len(files)


def main() -> None:
    if not RAW.is_dir():
        raise FileNotFoundError("先执行: rsync -a outputs/ aaa_latex/mlj_latex/data/raw_outputs/")
    INDEX.mkdir(parents=True, exist_ok=True)
    CURATED.mkdir(parents=True, exist_ok=True)
    raw_counts = verify_raw_copy()
    primary, used = included_run_ids()
    runs = run_and_checkpoint_indexes(primary, used)
    episodes = evaluation_episodes()
    copy_derived()
    input_hashes = verify_paper_input_hashes()
    curve_counts = evaluation_curves(runs, used)
    manifest_count = file_manifest()
    summary = {
        "snapshot_utc": datetime.now(timezone.utc).isoformat(),
        "source": "outputs/ copied verbatim to data/raw_outputs/",
        **raw_counts,
        "run_configs": len(runs),
        "paper_primary_run_ids": len(primary),
        "paper_linked_run_ids": len(used),
        "paper_input_hash_matches": input_hashes,
        "saved_checkpoints": sum(row["saved_checkpoint_count"] for row in runs),
        "curated_episode_rows": episodes,
        **curve_counts,
        "files_with_sha256": manifest_count,
    }
    (DATA / "archive_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
