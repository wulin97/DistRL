#!/usr/bin/env python3
"""两任务四方法三种子确认队列；每卡六个槽位，空位立即补充。"""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]


def alive(pid):
    # 已退出但尚未被父进程回收的进程不占训练槽位。
    try:
        return Path(f"/proc/{pid}/stat").read_text().split(") ", 1)[1][0] != "Z"
    except FileNotFoundError:
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--existing", action="append", default=[], help="仍在训练的 PID:物理GPU")
    parser.add_argument("--old-supervisor", type=int)
    args = parser.parse_args()
    os.chdir(ROOT)
    conda_root = Path(subprocess.check_output(["conda", "info", "--base"], text=True).strip())
    folder = ROOT / "outputs/launcher_logs/confirmatory_core3"
    jobs = []
    # 先覆盖所有方法的第一个种子，再补其余种子，尽早获得完整比较。
    for seed in range(3):
        for variant in ("mse", "huber", "mean_ce", "c51"):
            for task, env in (("dm_control/dog-run-v0", "rl"), ("h1hand-pole-v0", "humanoidbench")):
                label = f"{task.replace('/', '_')}__{variant}__seed{seed}"
                command = [str(conda_root / "envs" / env / "bin/python"), "-u", "train.py",
                           "--env-id", task, "--critic-variant", variant, "--seed", str(seed),
                           "--total-timesteps", "2000001", "--num-envs", "8",
                           "--gamma", "0.975", "--v-min", "-10", "--v-max", "40",
                           "--num-atoms", "51", "--experiment-stage", "confirmatory-core3",
                           "--wandb-project-name", "return-decomp-td3-confirmatory-v1",
                           "--track", "--save-model", "--save-frequency", "500000"]
                jobs.append({"label": label, "command": command})
    if args.dry_run:
        print(json.dumps(jobs, indent=2))
        return
    folder.mkdir(parents=True, exist_ok=True)
    # 独立目录防止误重复启动覆盖已有训练记录。
    with (folder / "manifest.json").open("x") as handle:
        json.dump(jobs, handle, indent=2)
    existing = [(int(item.split(":")[0]), int(item.split(":")[1])) for item in args.existing]
    running = []
    results = []
    pending = list(jobs)
    while pending or running or existing:
        existing = [(pid, gpu) for pid, gpu in existing if alive(pid)]
        # 旧子任务收尾后终止暂停的监督进程，避免继续执行旧的低优先级队列。
        if not existing and args.old_supervisor:
            try:
                os.kill(args.old_supervisor, signal.SIGTERM)
                os.kill(args.old_supervisor, signal.SIGCONT)
            except ProcessLookupError:
                pass
            args.old_supervisor = None
        for entry in running[:]:
            process, gpu, job, log = entry
            code = process.poll()
            if code is not None:
                log.close()
                results.append({"label": job["label"], "gpu": gpu, "exit_code": code})
                running.remove(entry)
                (folder / "results.json").write_text(json.dumps(results, indent=2))
                print(f"结束 {job['label']} GPU={gpu} exit={code}", flush=True)
        while pending:
            counts = {gpu: sum(e[1] == gpu for e in running) + sum(e[1] == gpu for e in existing) for gpu in (0, 1)}
            gpu = min(counts, key=counts.get)
            if counts[gpu] >= 6:
                break
            job = pending.pop(0)
            env = os.environ.copy()
            env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(gpu),
                       MUJOCO_EGL_DEVICE_ID=str(gpu), MUJOCO_GL="egl",
                       JAX_PLATFORMS="cpu", XLA_PYTHON_CLIENT_PREALLOCATE="false")
            log = (folder / f"{job['label']}.log").open("x")
            process = subprocess.Popen(job["command"], env=env, stdout=log, stderr=subprocess.STDOUT)
            running.append((process, gpu, job, log))
            print(f"启动 {job['label']} GPU={gpu} PID={process.pid} 待运行={len(pending)}", flush=True)
        if pending or running or existing:
            time.sleep(5)
    failures = sum(item["exit_code"] != 0 for item in results)
    print(f"24 个确认实验队列结束，失败数={failures}；详见 results.json。", flush=True)
    raise SystemExit(bool(failures))


if __name__ == "__main__":
    main()
