"""Publish browsable task-specific primary TD3 numeric results and configurations.

Raw logs and checkpoints are not copied by this numeric-index exporter.
"""
import argparse
import csv
import json
from pathlib import Path
import shutil


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--main-dir', type=Path, required=True, help='Existing td3/main directory.')
    parser.add_argument('--output-dir', type=Path, required=True, help='Destination repository root.')
    args = parser.parse_args()
    episodes = list(csv.DictReader((args.main_dir / 'primary_final_episodes.csv').open()))
    index = list(csv.DictReader((args.main_dir / 'run_index.csv').open()))
    summary = json.loads((args.main_dir / 'final_summary.json').read_text())
    assert len(episodes) == 4320 and len(index) == 144
    for task in sorted({r['task'] for r in index}):
        if task.startswith('dm_control/'):
            suite = 'dmc'
            name = task.split('/')[1].removesuffix('-v0').replace('-', '_')
        else:
            assert task.startswith('h1hand-')
            suite = 'humanoidbench'
            name = 'h1_' + task.removeprefix('h1hand-').removesuffix('-v0').replace('-', '_')
        folder = args.output_dir / 'td3' / suite / name
        folder.mkdir(parents=True, exist_ok=True)
        selected = [dict(r) for r in index if r['task'] == task]
        selected_episodes = [r for r in episodes if r['task'] == task]
        assert len(selected) == 12 and len(selected_episodes) == 360
        for r in selected:
            source = args.main_dir / r['config_path']
            target = folder / 'main_configs' / r['method'] / ('seed_' + r['seed'] + '.json')
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            r['config_path'] = target.relative_to(folder).as_posix()
        write_csv(folder / 'main_results.csv', selected_episodes)
        write_csv(folder / 'main_run_index.csv', selected)
        (folder / 'main_summary.json').write_text(json.dumps({'task': task, 'scope': 'primary 12-task TD3 matrix only', 'protocol': summary['protocol'], 'methods': summary['per_task'][task], 'raw_logs_and_checkpoints_included': False}, indent=2) + '\n')
        print(task, '->', folder, '12 models, 360 episodes')


if __name__ == '__main__':
    main()
