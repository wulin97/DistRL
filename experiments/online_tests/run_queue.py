#!/usr/bin/env python3
"""可移植的附录 G 训练队列。

用法（在包根目录）：
  python experiments/online_tests/run_queue.py --phase pilot --gpus 0 --per-gpu 2
  python experiments/online_tests/run_queue.py --phase g1b g2 --gpus 0 --per-gpu 2

- 每个 job 一个子进程：python train.py <args> --output-dir outputs，CUDA_VISIBLE_DEVICES 绑定到一张卡。
- 完成判定：子进程返回 0 且 stdout 有 “Run completed:”；写 results/done/<id>.json。已完成的 job 自动跳过，
  中断后重跑同一命令即可续跑。失败的 job 不会自动重试，重跑命令会再次尝试，并保留失败的日志与 run 目录。
- 全过程写入 results/ledger.jsonl（start / end / interrupted，含时间、主机、GPU、返回码、耗时、run 目录）。
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

RES = ROOT / "results"


def log_event(**event):
    event.setdefault("time", time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    event.setdefault("host", socket.gethostname())
    RES.mkdir(exist_ok=True)
    with (RES / "ledger.jsonl").open("a") as f:
        f.write(json.dumps(event) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=Path, default=HERE / "jobs.py", help="运行矩阵文件（含 PHASES）")
    ap.add_argument("--phase", nargs="+", required=True)
    ap.add_argument("--max-concurrency", type=int, default=2, help="总并发上限（各服务器自行设定）")
    ap.add_argument("--gpus", default="0", help="逗号分隔的 GPU 编号")
    ap.add_argument("--per-gpu", type=int, default=2, help="每张卡并发的 run 数；总计最多 2")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--h1-python", default=None, help="HumanoidBench (h1*) 任务使用的 Python；缺省同 --python")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--min-free-mib", type=int, default=10240,
                    help="启动前至少空闲显存；默认预留 6GiB/run + 4GiB 余量")
    args = ap.parse_args()
    import importlib.util
    spec = importlib.util.spec_from_file_location("jobs_module", args.jobs)
    jobs_module = importlib.util.module_from_spec(spec); spec.loader.exec_module(jobs_module)
    PHASES = jobs_module.PHASES
    unknown = [p for p in args.phase if p not in PHASES]
    if unknown:
        ap.error(f"未知阶段 {unknown}；可选 {sorted(PHASES)}")

    def py_for(job):
        is_h1 = job.get("env_id", "").startswith("h1")
        return (args.h1_python or args.python) if is_h1 else args.python

    jobs = [j for p in args.phase for j in PHASES[p]()]
    done_dir = RES / "done"; done_dir.mkdir(parents=True, exist_ok=True)
    (RES / "logs").mkdir(exist_ok=True)
    pending = [j for j in jobs if not (done_dir / f"{j['id']}.json").exists()]
    print(f"[queue] phases={args.phase} total={len(jobs)} pending={len(pending)}", flush=True)
    if args.dry_run:
        for j in pending:
            print(" ".join([py_for(j), j.get("entry", "train.py"), *j["args"], "--output-dir", "outputs"]))
        return
    if args.per_gpu < 1 or len(args.gpus.split(",")) * args.per_gpu > args.max_concurrency:
        ap.error(f"总并发超过上限 {args.max_concurrency}")
    lock = (RES / "queue.lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit("已有队列运行；禁止重复启动以免超过总并发上限")
    slots = [g for g in args.gpus.split(",") for _ in range(args.per_gpu)]
    running = {}  # slot index -> (job, proc, start, logfile)
    failures = []
    last_launch = 0.0
    last_wait = 0.0

    def stop_all(signum, _frame):
        for job, proc, start, _ in running.values():
            proc.terminate()
            log_event(event="interrupted", id=job["id"], signal=signum, duration_s=round(time.time() - start))
        for job, proc, start, logf in running.values():
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            logf.close()
        sys.exit(130)

    signal.signal(signal.SIGINT, stop_all)
    signal.signal(signal.SIGTERM, stop_all)
    while pending or running:
        for k in list(running):
            job, proc, start, logf = running[k]
            if proc.poll() is None:
                continue
            logf.close()
            text = (RES / "logs" / f"{job['id']}.log").read_text(errors="replace")
            run_dir = next((ln.split("Run completed:", 1)[1].strip() for ln in text.splitlines()
                            if "Run completed:" in ln), None)
            ok = proc.returncode == 0 and run_dir is not None
            validation_error = None
            if ok:
                try:
                    from curves import eval_curve, GRID
                    import math
                    path = Path(run_dir)
                    if not path.is_absolute():
                        path = ROOT / path
                    curve = eval_curve(path)
                    a = job["args"]  # 与训练程序一致：取最后一次出现的 --total-timesteps
                    expected = int(a[len(a) - 1 - a[::-1].index("--total-timesteps") + 1])
                    config = json.loads((path / "config.json").read_text())
                    assert config["total_timesteps"] == expected
                    required = [*GRID, expected] if expected == 500_001 else [expected]  # 缩短演练只查终点
                    assert all(s in curve for s in required), "missing evaluation steps"
                    assert all(math.isfinite(v) for v in curve.values()), "nonfinite evaluation"
                    ckpt = ROOT / "outputs" / "checkpoints" / path.name / f"step_{expected:09d}.pt"
                    assert ckpt.exists() and ckpt.stat().st_size > 0, "missing final checkpoint"
                except Exception as exc:
                    ok = False
                    validation_error = str(exc)
            rec = dict(event="end", id=job["id"], rc=proc.returncode, ok=ok, run_dir=run_dir,
                       duration_s=round(time.time() - start), gpu=slots[k], validation_error=validation_error)
            log_event(**rec)
            if ok:
                (done_dir / f"{job['id']}.json").write_text(json.dumps({**rec, "job": job}, indent=2))
            else:
                failures.append(job["id"])
            print(f"[queue] {'done' if ok else 'FAIL'} {job['id']} rc={proc.returncode} "
                  f"{rec['duration_s']}s  ({len(pending)} pending, {len(running) - 1} running)", flush=True)
            del running[k]
        for k in range(len(slots)):
            if k in running or not pending or failures:
                continue
            # 错开启动，让前一个进程完成 CUDA 分配，再读取显存。
            if time.time() - last_launch < 60:
                continue
            try:
                free_mib = int(subprocess.check_output([
                    "nvidia-smi", "-i", slots[k], "--query-gpu=memory.free",
                    "--format=csv,noheader,nounits"], text=True, timeout=10).strip())
            except Exception as exc:
                try:   # nvidia-smi 不可用（如驱动与 NVML 版本不匹配）时改用 PyTorch 查询
                    free_mib = int(subprocess.check_output([
                        args.python, "-c", "import torch; print(torch.cuda.mem_get_info()[0] // 2**20)"],
                        text=True, timeout=60, env={**os.environ, "CUDA_VISIBLE_DEVICES": slots[k]}).strip().splitlines()[-1])
                except Exception:
                    free_mib = -1
            if free_mib < args.min_free_mib:
                if time.time() - last_wait >= 60:
                    log_event(event="memory_wait", gpu=slots[k], free_mib=free_mib,
                              required_mib=args.min_free_mib)
                    print(f"[queue] wait GPU {slots[k]} free={free_mib}MiB required={args.min_free_mib}MiB", flush=True)
                    last_wait = time.time()
                continue
            job = pending.pop(0)
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": slots[k], "PYTHONUNBUFFERED": "1",
                   "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                   "MUJOCO_GL": os.environ.get("MUJOCO_GL", "egl")}
            cmd = [py_for(job), str(ROOT / job.get("entry", "train.py")), *job["args"], "--output-dir", str(ROOT / "outputs")]
            logpath = RES / "logs" / f"{job['id']}.log"
            if logpath.exists():
                logpath.rename(logpath.with_suffix(f".{time.time_ns()}.log"))
            logf = logpath.open("w")
            logf.write("# " + " ".join(cmd) + "\n"); logf.flush()
            proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=logf, stderr=subprocess.STDOUT)
            running[k] = (job, proc, time.time(), logf)
            last_launch = time.time()
            log_event(event="start", id=job["id"], gpu=slots[k], pid=proc.pid, cmd=cmd,
                      free_mib_before=free_mib)
            print(f"[queue] start {job['id']} on GPU {slots[k]}", flush=True)
        if failures and not running:
            sys.exit(f"队列停止，失败 run: {failures}；修复后重跑同一命令")
        time.sleep(15)
    print("[queue] all done", flush=True)


if __name__ == "__main__":
    main()
