#!/usr/bin/env python3
"""H1 五任务扩展：共享物理 GPU 占用计数，每卡最多四个 H1、六个总任务。"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

from run_dmc_extension import occupancy

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/launcher_logs/h1_extension3'
TASKS = ('sit_simple', 'stand', 'walk', 'run', 'slide')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    os.chdir(ROOT)
    conda_root = Path(subprocess.check_output(['conda', 'info', '--base'], text=True).strip())
    jobs = []
    for seed in range(3):
        for task in TASKS:
            for variant in ('mse', 'huber', 'mean_ce', 'c51'):
                env_id = f'h1hand-{task}-v0'
                command = [str(conda_root / 'envs/humanoidbench/bin/python'), '-u', 'train.py',
                           '--env-id', env_id, '--critic-variant', variant, '--seed', str(seed),
                           '--total-timesteps', '2000001', '--num-envs', '8', '--gamma', '0.975',
                           '--v-min', '-10', '--v-max', '40', '--num-atoms', '51',
                           '--experiment-stage', 'confirmatory-h1-3',
                           '--wandb-project-name', 'return-decomp-td3-confirmatory-v1',
                           '--track', '--save-model', '--save-frequency', '500000']
                jobs.append(dict(label=f'h1hand-{task}__{variant}__seed{seed}', env=env_id, command=command))
    if args.dry_run:
        print(json.dumps(jobs, indent=2))
        return
    OUT.mkdir(parents=True, exist_ok=True)
    lock = (OUT / 'queue.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    with (OUT / 'manifest.json').open('x') as handle:
        json.dump(jobs, handle, indent=2)
    pending = [(job, 0, 0) for job in jobs]
    running, results = [], []
    next_launch = 0
    while pending or running:
        for entry in running[:]:
            code = entry['process'].poll()
            if code is None:
                continue
            entry['handle'].close()
            results.append(dict(label=entry['job']['label'], gpu=entry['gpu'],
                                attempt=entry['attempt'], exit_code=code))
            running.remove(entry)
            print(f"结束 {entry['job']['label']} exit={code}", flush=True)
            if code and entry['attempt'] == 0 and 'out of memory' in entry['log'].read_text().lower():
                pending.append((entry['job'], 1, time.time() + 120))
        counts = occupancy(running)
        # 同时读取 Pole 和 DMC 的真实进程，不能只统计本队列。
        eligible = [g for g in (0, 1) if counts[g]['h1'] < 4 and counts[g]['total'] < 6]
        ready = next((i for i, (_, _, not_before) in enumerate(pending) if time.time() >= not_before), None)
        if eligible and ready is not None and time.time() >= next_launch:
            gpu = min(eligible, key=lambda g: (counts[g]['h1'], counts[g]['total']))
            job, attempt, _ = pending.pop(ready)
            env = os.environ.copy()
            env.update(CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=str(gpu),
                       MUJOCO_EGL_DEVICE_ID=str(gpu), MUJOCO_GL='egl',
                       JAX_PLATFORMS='cpu', XLA_PYTHON_CLIENT_PREALLOCATE='false')
            logfile = OUT / f"{job['label']}.attempt{attempt}.log"
            handle = logfile.open('x')
            process = subprocess.Popen(job['command'], env=env, stdout=handle, stderr=subprocess.STDOUT)
            running.append(dict(job=job, attempt=attempt, gpu=gpu, process=process, handle=handle, log=logfile))
            # 错峰初始化，避免同时创建多个 MuJoCo EGL 上下文。
            next_launch = time.time() + 20
            print(f"启动 {job['label']} GPU={gpu} PID={process.pid} 待运行={len(pending)}", flush=True)
        state = dict(limits=dict(h1_per_gpu=4, total_per_gpu=6), results=results,
                     pending=[j['label'] for j, _, _ in pending],
                     running=[dict(label=e['job']['label'], pid=e['process'].pid, gpu=e['gpu'], attempt=e['attempt']) for e in running])
        tmp = OUT / 'state.tmp'
        tmp.write_text(json.dumps(state, indent=2))
        tmp.replace(OUT / 'state.json')
        if pending or running:
            time.sleep(5)
    success = len({r['label'] for r in results if r['exit_code'] == 0})
    print(f'H1 扩展队列结束，成功 {success}/60；Pole 复用核心确认实验。', flush=True)
    raise SystemExit(success != 60)


if __name__ == '__main__':
    main()
