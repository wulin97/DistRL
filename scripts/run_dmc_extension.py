#!/usr/bin/env python3
"""DMC 五任务扩展队列：复用 Dog-Run，每卡最多两个 DMC、六个总训练进程。"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/launcher_logs/dmc_extension3'
TASKS = ('humanoid-walk', 'humanoid-run', 'dog-stand', 'dog-walk', 'dog-trot')


def occupancy(running):
    # 合并实际进程和刚启动的槽位预留，避免启动阶段尚未出现在 /proc 时超发。
    found = {}
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():
            continue
        try:
            cmd = (p / 'cmdline').read_bytes().split(b'\0')
            if b'train.py' not in cmd or b'--env-id' not in cmd:
                continue
            env = dict(x.split(b'=', 1) for x in (p / 'environ').read_bytes().split(b'\0') if b'=' in x)
            gpu = int(env.get(b'CUDA_VISIBLE_DEVICES', b'-1'))
            task = cmd[cmd.index(b'--env-id') + 1].decode()
            if gpu in (0, 1):
                found[int(p.name)] = (gpu, task)
        except (FileNotFoundError, ProcessLookupError, PermissionError, ValueError):
            continue
    for entry in running:
        found[entry['process'].pid] = (entry['gpu'], entry['job']['env'])
    return {g: {'total': sum(v[0] == g for v in found.values()),
                'dmc': sum(v[0] == g and v[1].startswith('dm_control/') for v in found.values()),
                'h1': sum(v[0] == g and v[1].startswith('h1') for v in found.values())} for g in (0, 1)}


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
                env = f'dm_control/{task}-v0'
                command = [str(conda_root / 'envs/rl/bin/python'), '-u', 'train.py',
                           '--env-id', env, '--critic-variant', variant, '--seed', str(seed),
                           '--total-timesteps', '2000001', '--num-envs', '8', '--gamma', '0.975',
                           '--v-min', '-10', '--v-max', '40', '--num-atoms', '51',
                           '--experiment-stage', 'confirmatory-dmc3',
                           '--wandb-project-name', 'return-decomp-td3-confirmatory-v1',
                           '--track', '--save-model', '--save-frequency', '500000']
                jobs.append(dict(label=f'{task}__{variant}__seed{seed}', env=env, command=command))
    if args.dry_run:
        print(json.dumps(jobs, indent=2))
        return
    OUT.mkdir(parents=True, exist_ok=True)
    lock = (OUT / 'queue.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    # 独占清单，避免重复启动同一套实验或覆盖历史日志。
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
        # 每次启动间隔二十秒，降低环境和 CUDA 同时初始化的峰值。
        eligible = [g for g in (0, 1) if counts[g]['dmc'] < 2 and counts[g]['total'] < 6 and counts[g]['h1'] <= 4]
        ready = next((i for i, (_, _, not_before) in enumerate(pending) if time.time() >= not_before), None)
        if eligible and ready is not None and time.time() >= next_launch:
            gpu = min(eligible, key=lambda g: (counts[g]['dmc'], counts[g]['total']))
            job, attempt, _ = pending.pop(ready)
            env = os.environ.copy()
            env.update(CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=str(gpu),
                       MUJOCO_EGL_DEVICE_ID=str(gpu), MUJOCO_GL='egl',
                       JAX_PLATFORMS='cpu', XLA_PYTHON_CLIENT_PREALLOCATE='false')
            logfile = OUT / f"{job['label']}.attempt{attempt}.log"
            handle = logfile.open('x')
            process = subprocess.Popen(job['command'], env=env, stdout=handle, stderr=subprocess.STDOUT)
            running.append(dict(job=job, attempt=attempt, gpu=gpu, process=process, handle=handle, log=logfile))
            next_launch = time.time() + 20
            print(f"启动 {job['label']} GPU={gpu} PID={process.pid} 待运行={len(pending)}", flush=True)
        state = dict(limits=dict(dmc_per_gpu=2, total_per_gpu=6), results=results,
                     pending=[j['label'] for j, _, _ in pending],
                     running=[dict(label=e['job']['label'], pid=e['process'].pid, gpu=e['gpu'], attempt=e['attempt']) for e in running])
        tmp = OUT / 'state.tmp'
        tmp.write_text(json.dumps(state, indent=2))
        tmp.replace(OUT / 'state.json')
        if pending or running:
            time.sleep(5)
    success = len({r['label'] for r in results if r['exit_code'] == 0})
    print(f'扩展队列结束，成功 {success}/60；Dog-Run 复用此前 12 runs。', flush=True)
    raise SystemExit(success != 60)


if __name__ == '__main__':
    main()
