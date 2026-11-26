#!/usr/bin/env python3
"""接管确认实验；每卡最多四个 H1、六个总任务，保留现有训练进程。"""
import json
import os
from pathlib import Path
import signal
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / 'outputs/launcher_logs/confirmatory_core3'
MAX_H1 = 4
MAX_TOTAL = 6


def choose_gpu(running, is_h1):
    counts = {g: sum(r['gpu'] == g for r in running.values()) for g in (0, 1)}
    h1 = {g: sum(r['gpu'] == g and r['is_h1'] for r in running.values()) for g in (0, 1)}
    eligible = [g for g in counts if counts[g] < MAX_TOTAL and (not is_h1 or h1[g] < MAX_H1)]
    return min(eligible, key=lambda g: (h1[g], counts[g]) if is_h1 else (counts[g], h1[g])) if eligible else None


def main():
    os.chdir(ROOT)
    jobs = {j['label']: j for j in json.loads((FOLDER / 'manifest.json').read_text())}
    old_results = json.loads((FOLDER / 'results.json').read_text())
    running = {}
    results = list(old_results)
    # 从现有进程取真实 GPU 和命令，不重新启动健康任务。
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():
            continue
        try:
            args = [x.decode() for x in (proc / 'cmdline').read_bytes().split(b'\0') if x]
            if 'train.py' not in args or 'confirmatory-core3' not in args:
                continue
            task = args[args.index('--env-id') + 1]
            variant = args[args.index('--critic-variant') + 1]
            seed = args[args.index('--seed') + 1]
            label = f"{task.replace('/', '_')}__{variant}__seed{seed}"
            env = dict(x.split(b'=', 1) for x in (proc / 'environ').read_bytes().split(b'\0') if b'=' in x)
            gpu = int(env[b'CUDA_VISIBLE_DEVICES'])
            running[label] = dict(pid=int(proc.name), gpu=gpu, is_h1=task.startswith('h1'), process=None, attempt=0)
        except (FileNotFoundError, ProcessLookupError):
            continue
    done = {r['label'] for r in old_results if r['exit_code'] == 0}
    failed = {r['label'] for r in old_results if r['exit_code'] != 0}
    pending = []
    for label in jobs:
        if label in done or label in running:
            continue
        if label in failed and 'out of memory' not in (FOLDER / f'{label}.log').read_text().lower():
            continue
        pending.append((label, 1 if label in failed else 0))
    print(f'接管 {len(running)} 个训练进程；待运行/补跑 {len(pending)}；每卡 H1≤4，总数≤6。', flush=True)
    while running or pending:
        for label, entry in list(running.items()):
            code = None
            if entry['process'] is not None:
                code = entry['process'].poll()
            else:
                try:
                    fields = Path(f"/proc/{entry['pid']}/stat").read_text().split(') ', 1)[1].split()
                    if fields[0] == 'Z':
                        status = int(fields[49])
                        code = os.waitstatus_to_exitcode(status)
                except FileNotFoundError:
                    code = 0 if 'Run completed:' in (FOLDER / f'{label}.log').read_text() else 1
            if code is None:
                continue
            if entry.get('handle'):
                entry['handle'].close()
            results.append(dict(label=label, gpu=entry['gpu'], exit_code=code, attempt=entry['attempt']))
            del running[label]
            print(f'结束 {label} attempt={entry["attempt"]} exit={code}', flush=True)
            if code != 0 and entry['attempt'] == 0 and 'out of memory' in (FOLDER / f'{label}.log').read_text().lower():
                pending.append((label, 1))
        # 跳过受 H1 上限阻塞的任务，其他任务可先使用空槽。
        for label, attempt in pending[:]:
            is_h1 = label.startswith('h1')
            gpu = choose_gpu(running, is_h1)
            if gpu is None:
                continue
            env = os.environ.copy()
            env.update(CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=str(gpu),
                       MUJOCO_EGL_DEVICE_ID=str(gpu), MUJOCO_GL='egl', JAX_PLATFORMS='cpu',
                       XLA_PYTHON_CLIENT_PREALLOCATE='false')
            suffix = '.retry1' if attempt else ''
            handle = (FOLDER / f'{label}{suffix}.log').open('x')
            process = subprocess.Popen(jobs[label]['command'], env=env, stdout=handle, stderr=subprocess.STDOUT)
            running[label] = dict(pid=process.pid, gpu=gpu, is_h1=is_h1, process=process, handle=handle, attempt=attempt)
            pending.remove((label, attempt))
            print(f'启动 {label} GPU={gpu} PID={process.pid} attempt={attempt}', flush=True)
        state = dict(limits=dict(h1_per_gpu=4, total_per_gpu=6), pending=pending, results=results,
                     running={k: {f: v[f] for f in ('pid', 'gpu', 'is_h1', 'attempt')} for k, v in running.items()})
        temporary = FOLDER / 'capped_state.tmp'
        temporary.write_text(json.dumps(state, indent=2))
        temporary.replace(FOLDER / 'capped_state.json')
        if running or pending:
            time.sleep(5)
    # 被暂停的旧调度器到此已无活跃训练子进程，可以安全退出。
    try:
        os.kill(4022202, signal.SIGTERM)
        os.kill(4022202, signal.SIGCONT)
    except ProcessLookupError:
        pass
    succeeded = {r['label'] for r in results if r['exit_code'] == 0}
    print(f'成功完成 {len(succeeded)}/24；完整退出记录见 capped_state.json。', flush=True)
    raise SystemExit(len(succeeded) != 24)


if __name__ == '__main__':
    main()
