"""Download and extract DistRL data selected by algorithm, task and experiment."""
import argparse
import concurrent.futures
import hashlib
import inspect
import json
from pathlib import Path
import tarfile
from urllib.parse import quote
from urllib.request import urlopen

REPO = 'https://huggingface.co/UoGLinWU/DistRL/resolve/main/'


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def download(package, cache):
    path = cache / package['path']
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or sha256(path) != package['sha256']:
        partial = path.with_name(path.name + '.part')
        with urlopen(REPO + quote(package['path'], safe='/'), timeout=120) as response, partial.open('wb') as f:
            for chunk in iter(lambda: response.read(8 * 1024 * 1024), b''):
                f.write(chunk)
        if partial.stat().st_size != package['bytes'] or sha256(partial) != package['sha256']:
            raise ValueError('Checksum mismatch: ' + package['path'])
        partial.replace(path)
    return package, path


# Archive members written before the repository layout was finalized are mapped to it here.
PATH_MAP = {'aaa_latex/mlj_latex/': 'paper/', 'outputs/appg_x_summary.json': 'outputs/trunk_split_summary.json'}


def remap(name):
    for old, new in PATH_MAP.items():
        if name.startswith(old):
            return new + name[len(old):]
    return name


def extract(path, destination):
    destination.mkdir(parents=True, exist_ok=True)
    base = destination.resolve()
    with tarfile.open(path) as archive:
        options = {'filter': 'data'} if 'filter' in inspect.signature(archive.extract).parameters else {}
        for member in archive:
            member.name = remap(member.name)
            target = (base / member.name).resolve()
            if not target.is_relative_to(base):
                raise ValueError('Archive path escapes destination: ' + member.name)
            if member.issym():
                link_target = (target.parent / member.linkname).resolve()
                if not link_target.is_relative_to(base):
                    raise ValueError('Archive link escapes destination: ' + member.name)
            elif member.islnk():
                if not (base / member.linkname).resolve().is_relative_to(base):
                    raise ValueError('Archive link escapes destination: ' + member.name)
            elif not (member.isfile() or member.isdir()):
                raise ValueError('Unsupported archive entry: ' + member.name)
            archive.extract(member, base, **options)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--algorithm', choices=['td3', 'sac', 'supermimic'], default='td3')
    parser.add_argument('--suite', choices=['dmc', 'humanoidbench'])
    parser.add_argument('--task')
    parser.add_argument('--study')
    parser.add_argument('--all', action='store_true', help='Select every task for the algorithm.')
    parser.add_argument('--weights', action='store_true', help='Include checkpoint archives.')
    parser.add_argument('--analysis', action='store_true', help='Include the shared figure-analysis inputs.')
    parser.add_argument('--list', action='store_true')
    parser.add_argument('--no-extract', action='store_true')
    parser.add_argument('--output-dir', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--cache-dir', type=Path)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    with urlopen(REPO + 'data_index.json', timeout=60) as response:
        packages = json.load(response)['packages']
    selected = []
    for package in packages:
        if package['kind'] == 'analysis':
            if args.analysis:
                selected.append(package)
            continue
        if not (args.task or args.all or args.list):
            continue
        if package['algorithm'] != args.algorithm:
            continue
        if args.suite and package['suite'] != args.suite:
            continue
        if args.task and package['task'] != args.task:
            continue
        if args.study and package['study'] != args.study:
            continue
        if package['kind'] == 'checkpoints' and not args.weights:
            continue
        if package['kind'] == 'source':
            continue
        selected.append(package)
    if not selected:
        parser.error('Select --task, --all, --analysis or --list.')
    for package in selected:
        print(f"{package['path']}  {package['bytes']/1e6:.1f} MB")
    if args.list:
        return
    cache = args.cache_dir or args.output_dir / 'outputs/downloads'
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for package, path in pool.map(lambda p: download(p, cache), selected):
            if not args.no_extract:
                extract(path, args.output_dir / package.get('extract_to', '.'))
            print('Ready:', package['path'], flush=True)


if __name__ == '__main__':
    main()
