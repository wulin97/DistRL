"""Split the selected SAC experiment into one independently usable archive per task.

Only completed runs selected in the source curves.json are included. Archives
preserve outputs/ and appg_results/ paths so the same analysis CLI can read them.
The original source archive is retained separately for all historical/preflight data.
"""
import argparse
import contextlib
import csv
import hashlib
import io
import json
from pathlib import Path
import tarfile

TASKS = {
    'dm_control/humanoid-walk-v0': ('dmc', 'humanoid_walk'),
    'dm_control/humanoid-run-v0': ('dmc', 'humanoid_run'),
    'h1hand-walk-v0': ('humanoidbench', 'h1_walk'),
    'h1hand-slide-v0': ('humanoidbench', 'h1_slide'),
}
VARIANTS = {'huber', 'cat_brier', 'mean_ce', 'c51'}


def sha256_file(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_csv(path, rows, fields=None):
    fields = fields or list(rows[0])
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--analysis-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    stats = json.loads((args.analysis_dir / 'summary.json').read_text())
    metric_rows = list(csv.DictReader((args.analysis_dir / 'per_run.csv').open()))
    source_sha = sha256_file(args.archive)
    with tarfile.open(args.archive) as source:
        curves = json.load(source.extractfile('appg_results/curves.json'))
        run_task = {v['run_dir']: v['job']['env_id'] for v in curves.values()}
        job_task = {job: v['job']['env_id'] for job, v in curves.items()}
        assert len(run_task) == 80 and set(run_task.values()) == set(TASKS)
        manifests = {task: [] for task in TASKS}
        selected = {}
        folders = {}
        for task, (suite, name) in TASKS.items():
            folder = args.output_dir / 'sac' / suite / name
            folder.mkdir(parents=True, exist_ok=True)
            folders[task] = folder
            selected[task] = {k: v for k, v in curves.items() if v['job']['env_id'] == task}
            assert len(selected[task]) == 20
            assert {(v['job']['variant'], v['job']['seed']) for v in selected[task].values()} == {(v, s) for v in VARIANTS for s in range(5)}
        common = {
            'appg_results/sac_stage_decision.json',
            'appg_results/env/20261119_203107/code_sha256.txt',
            'appg_results/env/20261126_023349/code_sha256.txt',
            'experiments/sac_backbone/STAGE_DECISION.json',
        }
        with contextlib.ExitStack() as stack:
            writers = {task: stack.enter_context(tarfile.open(folders[task] / 'runs.tar.gz', 'w:gz', compresslevel=4)) for task in TASKS}
            for member in source:
                if not member.isfile():
                    continue
                name = member.name
                parts = name.split('/')
                tasks = []
                if name in common:
                    tasks = list(TASKS)
                elif len(parts) >= 4 and parts[:2] in [['outputs', 'runs'], ['outputs', 'checkpoints']]:
                    if parts[2] in run_task:
                        tasks = [run_task[parts[2]]]
                elif len(parts) == 3 and parts[:2] in [['appg_results', 'done'], ['appg_results', 'logs']]:
                    job = Path(parts[2]).stem
                    if job in job_task:
                        tasks = [job_task[job]]
                if not tasks:
                    continue
                assert not Path(name).is_absolute() and '..' not in Path(name).parts
                payload = source.extractfile(member).read()
                assert len(payload) == member.size
                entry = {'path': name, 'bytes': len(payload), 'sha256': hashlib.sha256(payload).hexdigest()}
                for task in tasks:
                    writers[task].addfile(member, io.BytesIO(payload))
                    manifests[task].append(entry)
                    if name.endswith('/config.json') and parts[:2] == ['outputs', 'runs']:
                        config = json.loads(payload)
                        dest = folders[task] / 'configs' / config['critic_variant'] / ('seed_' + str(config['seed']) + '.json')
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        dest.write_bytes(payload)
            for task, writer in writers.items():
                payload = (json.dumps(selected[task], indent=2, allow_nan=True) + '\n').encode()
                info = tarfile.TarInfo('appg_results/curves.json')
                info.size = len(payload)
                writer.addfile(info, io.BytesIO(payload))
                manifests[task].append({'path': info.name, 'bytes': len(payload), 'sha256': hashlib.sha256(payload).hexdigest()})
        for task, folder in folders.items():
            entries = manifests[task]
            configs = [x for x in entries if x['path'].startswith('outputs/runs/') and x['path'].endswith('/config.json')]
            events = [x for x in entries if x['path'].startswith('outputs/runs/') and '/events.out.' in x['path']]
            checkpoints = [x for x in entries if x['path'].startswith('outputs/checkpoints/') and x['path'].endswith('.pt')]
            assert len(configs) == len(events) == 20, task
            assert len(checkpoints) == 60, task
            write_csv(folder / 'archive_files.csv', entries)
            rows = [dict(r) for r in metric_rows if r['task'] == task]
            assert len(rows) == 20
            for r in rows:
                run = next(v for v in selected[task].values() if v['run_dir'] == r['run_dir'])
                metric = 'auc_50k_500k' if task.startswith('dm_control/') else 'auc_100k_1m'
                r['protocol_auc_metric'] = metric
                r['protocol_auc'] = run[metric]
            write_csv(folder / 'results.csv', rows)
            index = []
            curve_rows = []
            for job, run in sorted(selected[task].items()):
                variant = run['job']['variant']
                seed = run['job']['seed']
                index.append({'variant': variant, 'seed': seed, 'run_id': run['run_dir'], 'job_id': job,
                              'config': f'configs/{variant}/seed_{seed}.json',
                              'logs_in_archive': 'outputs/runs/' + run['run_dir'],
                              'checkpoints_in_archive': 'outputs/checkpoints/' + run['run_dir']})
                for step, value in sorted(run['curve'].items(), key=lambda x: int(x[0])):
                    curve_rows.append({'variant': variant, 'seed': seed, 'run_id': run['run_dir'], 'vector_step': step, 'mean_return_10ep': value})
            write_csv(folder / 'run_index.csv', index)
            write_csv(folder / 'learning_curves.csv', curve_rows)
            summary = {'task': task, 'run_count': 20, 'variants': sorted(VARIANTS), 'seeds': list(range(5)),
                       'protocol_auc': stats['protocol_primary'][task],
                       'protocol_auc_differences': {contrast: values[task] for contrast, values in stats['protocol_primary_comparisons'].items()},
                       'source_archive': args.archive.name, 'source_archive_sha256': source_sha,
                       'archive_sha256': sha256_file(folder / 'runs.tar.gz'),
                       'archive_counts': {'configs': 20, 'event_files': 20, 'checkpoints': 60},
                       'note': 'Selected completed runs only. Pilot trajectories are included once. Bootstrap intervals are exploratory and unadjusted. Original aggregate archive retains preflight and other global records.'}
            (folder / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
            (folder / 'runs.tar.gz.sha256').write_text(summary['archive_sha256'] + '  runs.tar.gz\n')
            print(task, '->', folder, (folder / 'runs.tar.gz').stat().st_size, 'bytes; 20 runs, 60 checkpoints', flush=True)


if __name__ == '__main__':
    main()
