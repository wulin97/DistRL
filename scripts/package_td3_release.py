"""Package TD3 results by task and study, preserving paths for analysis scripts."""
import argparse
import concurrent.futures
import csv
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import tarfile

STUDIES = {
    'main': 'Main attribution', 'loss_controls': 'Loss controls',
    'gradient_routing': 'Gradient routing', 'optimizer': 'Optimizer experiments',
    'reward_scaling': 'Reward and support scaling', 'robustness': 'Target smoothing',
    'support': 'Support experiments', 'diagnostics': 'Mechanism diagnostics',
    'additional_runs': 'Additional runs', 'preliminary': 'Pilot and preflight runs',
}


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def csv_write(path, rows, fields=None):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def task_path(env):
    if env.startswith('dm_control/'):
        return 'dmc', env.split('/')[1].removesuffix('-v0').replace('-', '_')
    if env.startswith('h1hand-'):
        return 'humanoidbench', 'h1_' + env.removeprefix('h1hand-').removesuffix('-v0').replace('-', '_')
    raise ValueError(env)


def classify(config, original):
    stage = config['experiment_stage']
    variant = config['critic_variant']
    if original.get('in_primary_144') == '1':
        return 'main'
    if 'preflight' in stage or stage in {'pilot', 'pilot-extension'}:
        return 'preliminary'
    if 'g1a' in stage:
        return 'optimizer'
    if 'g2-scale' in stage:
        return 'reward_scaling'
    if stage.startswith('support-'):
        return 'support'
    if 'policy-noise' in stage:
        return 'robustness'
    if 'mechanism-' in stage:
        return 'diagnostics'
    if variant in {'p1_ce_aux', 'p1_huber_aux', 'p1_brier_aux', 'p2_split', 'split_brier_head_ce_trunk', 'split_ce_head_brier_trunk'} or 'gradient-paths' in stage or 'g1b' in stage:
        return 'gradient_routing'
    if stage.startswith(('factorial-e1', 'factorial-e2', 'replication-')):
        return 'loss_controls'
    return 'additional_runs'


def make_archive(project, target, paths):
    records = []
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open('wb') as raw:
        with gzip.GzipFile(filename='', mode='wb', fileobj=raw, compresslevel=4, mtime=0) as compressed:
            with tarfile.open(mode='w', fileobj=compressed) as archive:
                for path in sorted(set(paths)):
                    name = path.relative_to(project).as_posix()
                    assert not path.is_symlink(), path
                    records.append({'path': name, 'bytes': path.stat().st_size, 'sha256': digest(path)})
                    archive.add(path, arcname=name, recursive=False)
    manifest = target.with_name(target.name.removesuffix('.tar.gz') + '_files.csv')
    csv_write(manifest, records)
    checksum = digest(target)
    target.with_name(target.name + '.sha256').write_text(checksum + '  ' + target.name + '\n')
    return {'path': str(target), 'bytes': target.stat().st_size, 'sha256': checksum, 'files': len(records), 'uncompressed_bytes': sum(r['bytes'] for r in records)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    root, out = args.project_root.resolve(), args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    local_index = {r['run_id']: r for r in csv.DictReader((root / 'aaa_latex/mlj_latex/data/index/run_index.csv').open())}
    bases = [root / 'outputs', root / 'outputs/appg_server_results/icl-5090_20261115_075119/outputs', root / 'outputs/server_returns/appg_5090_20261119/outputs']
    bases += [root / 'outputs/appg_server_results/icl-5090_20261115_075119/appg_results/preflight/outputs', root / 'outputs/server_returns/appg_5090_20261119/appg_results/preflight_supplement/outputs']
    rows, groups, covered = [], {}, set()
    ids = set()
    cached_curves = {}
    for r in csv.DictReader((root / 'aaa_latex/mlj_latex/data/curated/evaluation_curves.csv').open()):
        cached_curves.setdefault(r['run_id'], {})[int(r['vector_step'])] = float(r['mean_return_10ep'])
    server_completed = set()
    for base in bases[1:]:
        p = base.parent / 'appg_results/curves.json'
        if not p.exists():
            continue
        for r in json.loads(p.read_text()).values():
            cached_curves[r['run_dir']] = {int(k): v for k, v in r['curve'].items()}
            server_completed.add(r['run_dir'])
    for base in bases:
        for config_path in sorted((base / 'runs').glob('*/config.json')):
            run = config_path.parent
            run_id = run.name
            assert run_id not in ids, run_id
            ids.add(run_id)
            c = json.loads(config_path.read_text())
            original = local_index.get(run_id, {})
            study = classify(c, original)
            suite, task = task_path(c['env_id'])
            key = (suite, task, study)
            folder = out / 'td3' / suite / task / study
            group = groups.setdefault(key, {'folder': folder, 'rows': [], 'logs': [], 'checkpoints': [], 'curves': []})
            logs = [p for p in run.rglob('*') if p.is_file()]
            checkpoint_dir = base / 'checkpoints' / run_id
            weights = [p for p in checkpoint_dir.rglob('*') if p.is_file()]
            covered.update(logs + weights)
            group['logs'].extend(logs)
            group['checkpoints'].extend(weights)
            config_target = folder / 'configs' / (run_id + '.json')
            config_target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(config_path, config_target)
            final_name = f"step_{c['total_timesteps']:09d}.pt"
            final_present = (checkpoint_dir / final_name).is_file()
            paper_used = original.get('used_in_manuscript_analysis') == '1' or run_id in server_completed
            row = {'algorithm': 'td3', 'suite': suite, 'task': task, 'env_id': c['env_id'], 'study': study, 'variant': c['critic_variant'], 'seed': c['seed'],
                   'run_id': run_id, 'stage': c['experiment_stage'], 'vector_steps': c['total_timesteps'], 'paper_used': int(paper_used),
                   'final_checkpoint_present': int(final_present), 'checkpoint_files': len(weights),
                   'run_path': run.relative_to(root).as_posix(), 'checkpoint_path': checkpoint_dir.relative_to(root).as_posix(),
                   'config': config_target.relative_to(out).as_posix()}
            rows.append(row)
            group['rows'].append(row)
            for step, value in sorted(cached_curves.get(run_id, {}).items()):
                group['curves'].append({'run_id': run_id, 'variant': c['critic_variant'], 'seed': c['seed'], 'vector_step': step, 'mean_return_10ep': value})
    assert len(rows) == 541 and sum(r['study'] == 'main' for r in rows) == 144
    csv_write(out / 'td3/run_index.csv', rows)
    jobs = []
    for key, group in sorted(groups.items()):
        folder = group['folder']
        csv_write(folder / 'runs.csv', group['rows'])
        csv_write(folder / 'evaluation_curves.csv', group['curves'])
        for kind in ['logs', 'checkpoints']:
            if group[kind]:
                jobs.append((key, kind, folder / (kind + '.tar.gz'), group[kind]))
    residual = [p for p in (root / 'outputs').rglob('*') if p.is_file() and p not in covered and '__pycache__' not in p.parts and p.suffix not in {'.pyc', '.lock', '.pid'}]
    residual += list((root / 'aaa_latex/mlj_latex').glob('*.json'))
    residual += [p for directory in ['curated', 'index', 'derived'] for p in (root / 'aaa_latex/mlj_latex/data' / directory).glob('*') if p.is_file()]
    residual += [root / 'aaa_latex/mlj_latex/data/archive_summary.json']
    jobs.append((('reproduction', '', ''), 'analysis', out / 'reproduction/analysis_inputs.tar.gz', residual))
    packages = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending = {pool.submit(make_archive, root, target, files): (key, kind) for key, kind, target, files in jobs}
        for future in concurrent.futures.as_completed(pending):
            key, kind = pending[future]
            record = future.result()
            record['path'] = Path(record['path']).relative_to(out).as_posix()
            record.update({'algorithm': 'td3', 'suite': key[0], 'task': key[1], 'study': key[2], 'kind': kind})
            packages.append(record)
            print(record['path'], record['bytes'], 'bytes;', record['files'], 'files', flush=True)
    report = {'runs': len(rows), 'primary_runs': 144, 'tasks': len({(r['suite'],r['task']) for r in rows}),
              'paper_completed_runs': sum(r['paper_used'] and r['final_checkpoint_present'] for r in rows),
              'groups': len(groups), 'packages': sorted(packages, key=lambda p: p['path']),
              'covered_training_files': len(covered), 'analysis_input_files': len(set(residual)),
              'input_files': len(covered | set(residual))}
    (out / 'packaging_report.json').write_text(json.dumps(report, indent=2) + '\n')
    print('COMPLETE',json.dumps({k:v for k,v in report.items() if k!='packages'}),flush=True)


if __name__ == '__main__':
    main()
