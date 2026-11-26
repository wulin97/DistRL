#!/usr/bin/env python3
"""保留启动失败记录，在主队列分配完任务后利用空槽补跑显存初始化失败。"""
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "outputs/launcher_logs/confirmatory_core3"


def occupancy():
    counts = {0: 0, 1: 0}
    h1 = {0: 0, 1: 0}
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():
            continue
        try:
            cmd = (proc / 'cmdline').read_bytes().split(b'\0')
            if b'train.py' not in cmd or b'confirmatory-core3' not in cmd:
                continue
            env = dict(x.split(b'=', 1) for x in (proc / 'environ').read_bytes().split(b'\0') if b'=' in x)
            gpu = int(env.get(b'CUDA_VISIBLE_DEVICES', b'-1'))
            if gpu in counts:
                counts[gpu] += 1
                h1[gpu] += b'h1hand-pole-v0' in cmd
        except (FileNotFoundError, PermissionError, ValueError, ProcessLookupError):
            continue
    return counts, h1


def main():
    os.chdir(ROOT)
    jobs = {j['label']: j for j in json.loads((FOLDER / 'manifest.json').read_text())}
    running = {}
    attempted = set()
    recovered = []
    while True:
        supervisor = (FOLDER.parent / 'confirmatory_core3_supervisor.log').read_text()
        try:
            results = json.loads((FOLDER / 'results.json').read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            results = []
        for label, (process, handle, gpu) in list(running.items()):
            code = process.poll()
            if code is not None:
                handle.close()
                recovered.append(dict(label=label, gpu=gpu, exit_code=code))
                (FOLDER / 'recovery_results.json').write_text(json.dumps(recovered, indent=2))
                print(f'补跑结束 {label} exit={code}', flush=True)
                del running[label]
        # 主队列无待启动任务后，槽位只会释放，不会与其抢占空位。
        if '待运行=0' in supervisor:
            for result in results:
                label = result['label']
                if result['exit_code'] == 0 or label in attempted:
                    continue
                original = (FOLDER / f'{label}.log').read_text()
                if 'out of memory' not in original.lower():
                    print(f'需人工诊断，非 OOM：{label}', flush=True)
                    attempted.add(label)
                    continue
                counts, h1 = occupancy()
                eligible = [g for g in (0, 1) if counts[g] < 6 and h1[g] < 3]
                if not eligible:
                    break
                gpu = min(eligible, key=lambda g: (h1[g], counts[g]))
                env = os.environ.copy()
                env.update(CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=str(gpu),
                           MUJOCO_EGL_DEVICE_ID=str(gpu), MUJOCO_GL='egl',
                           JAX_PLATFORMS='cpu', XLA_PYTHON_CLIENT_PREALLOCATE='false')
                handle = (FOLDER / f'{label}.retry1.log').open('x')
                process = subprocess.Popen(jobs[label]['command'], env=env, stdout=handle, stderr=subprocess.STDOUT)
                running[label] = (process, handle, gpu)
                attempted.add(label)
                print(f'补跑启动 {label} GPU={gpu} PID={process.pid}', flush=True)
        if len(results) == 24 and not running and all(r['exit_code'] == 0 or r['label'] in attempted for r in results):
            success = sum(r['exit_code'] == 0 for r in results) + sum(r['exit_code'] == 0 for r in recovered)
            print(f'确认实验成功完成数：{success}/24；保留所有首次失败记录。', flush=True)
            raise SystemExit(success != 24)
        time.sleep(15)


if __name__ == '__main__':
    main()
