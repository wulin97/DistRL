"""Audit the selected SAC task(s), with protocol endpoints and a common 500k window.

Run with the project's Python environment. No model weights are required.
Seed bootstrap intervals condition on these four fixed tasks; they are exploratory.
"""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
trapezoid = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--data-root', type=Path, nargs='+', default=sorted((ROOT / 'data/sac').glob('*/*')),
                    help='One or more extracted SAC task folders, each containing outputs/ and appg_results/.')
parser.add_argument('--output-dir', type=Path, default=ROOT / 'outputs/sac_analysis')
args = parser.parse_args()
ROOTS = [r.resolve() for r in args.data_root]
assert ROOTS, 'No SAC data found; run scripts/download_data.py --algorithm sac --all'
OUT = args.output_dir.resolve()
VARIANTS = ['huber', 'cat_brier', 'mean_ce', 'c51']
OUT.mkdir(parents=True, exist_ok=True)
curves_files = [r / 'appg_results/curves.json' for r in ROOTS]
export, BASE_OF = {}, {}
for root, f in zip(ROOTS, curves_files):
    for job_id, run in json.loads(f.read_text()).items():
        export[job_id] = run; BASE_OF[job_id] = root
rows, audits, curves = [], [], {}
configs = []
for job_id, run in sorted(export.items()):
    job = run['job']
    folder = BASE_OF[job_id] / 'outputs/runs' / run['run_dir']
    config = json.loads((folder / 'config.json').read_text())
    done = json.loads((BASE_OF[job_id] / 'appg_results/done' / (job_id + '.json')).read_text())
    assert done['ok'] and done['rc'] == 0, job_id
    assert config['seed'] == job['seed'] and config['critic_variant'] == job['variant']
    configs.append(config)
    ea = EventAccumulator(str(folder), size_guidance={'scalars': 0})
    ea.Reload()
    curve = {e.step: e.value for e in ea.Scalars('eval/mean_return')}
    assert all(np.isfinite(list(curve.values()))), job_id
    assert max(curve) == config['total_timesteps'], job_id
    assert all(abs(curve[int(s)] - value) < 1e-5 for s, value in run['curve'].items()), job_id
    steps = np.arange(100000, 500001, 100000)
    values = np.array([curve[int(s)] for s in steps])
    auc = float(trapezoid(values, steps) / 400000)
    assert abs(auc - run['auc_100k_500k']) < 1e-5, job_id
    dense_steps = np.arange(100000, 500001, 50000)
    dense_auc = float(trapezoid([curve[int(t)] for t in dense_steps], dense_steps) / 400000)
    row = dict(auc_dense_100k_500k=dense_auc, task=job['env_id'], variant=job['variant'], seed=job['seed'],
               stage=job['stage'], run_dir=run['run_dir'], auc_100k_500k=auc,
               return_500k=curve[500000], final_step=max(curve), final_return=curve[max(curve)])
    if 1000000 in curve:
        s = np.arange(100000, 1000001, 100000)
        row['auc_100k_1m'] = float(trapezoid([curve[int(t)] for t in s], s) / 900000)
        row['return_1m'] = curve[1000000]
    rows.append(row)
    identity = (row['task'], row['variant'], row['seed'])
    assert identity not in curves, identity
    curves[identity] = curve
    audit = dict(job_id=job_id, eval_points=len(curve), support={})
    for tag in ea.Tags()['scalars']:
        if tag.startswith('support/'):
            vals = [e.value for e in ea.Scalars(tag) if e.step >= 50000]
            audit['support'][tag] = dict(max=float(max(vals)), mean=float(np.mean(vals)))
    audits.append(audit)
    print('Audited', len(rows), '/', len(export), job_id, flush=True)
assert len(rows) == 20 * len({r['task'] for r in rows})
TASKS = sorted({r['task'] for r in rows})
for task in TASKS:
    for variant in VARIANTS:
        assert sorted(r['seed'] for r in rows if r['task']==task and r['variant']==variant)==list(range(5))
config_keys = sorted(set().union(*(set(c) for c in configs)))
config_variation = {key: sorted({json.dumps(c.get(key), sort_keys=True) for c in configs}) for key in config_keys}
config_variation = {key: vals for key, vals in config_variation.items() if len(vals)>1}
allowed = {'critic_variant','env_id','seed','total_timesteps','experiment_stage','save_frequency'}
assert set(config_variation) <= allowed, config_variation
fields = list(dict.fromkeys(k for r in rows for k in r))
with (OUT/'per_run.csv').open('w') as f:
    w=csv.DictWriter(f,fields);w.writeheader();w.writerows(rows)
rng=np.random.default_rng(20261126)
summary = {}
for metric in ['auc_100k_500k','auc_dense_100k_500k','return_500k','auc_100k_1m','return_1m','final_return']:
    groups={}
    for task in TASKS:
        groups[task]={}
        for variant in VARIANTS:
            a=[r[metric] for r in sorted(rows,key=lambda r:r['seed']) if r['task']==task and r['variant']==variant and metric in r]
            if not a: continue
            groups[task][variant]=dict(mean=float(np.mean(a)),sd=float(np.std(a,ddof=1)),seeds=a)
    summary[metric]=groups
comparisons={}
# Independent within-arm seed resampling avoids assuming common seed IDs imply paired trajectories.
for metric in ['auc_100k_500k','auc_dense_100k_500k','return_500k']:
    comparisons[metric]={}
    for lhs,rhs in [('mean_ce','huber'),('mean_ce','cat_brier'),('c51','mean_ce')]:
        effects={}; boot=[]
        for task in TASKS:
            a=np.array(summary[metric][task][lhs]['seeds']);b=np.array(summary[metric][task][rhs]['seeds'])
            d=a[rng.integers(0,5,(10000,5))].mean(1)-b[rng.integers(0,5,(10000,5))].mean(1)
            effects[task]=dict(delta=float(a.mean()-b.mean()),ci95=np.quantile(d,[.025,.975]).tolist(),poi=float(((a[:,None]>b[None,:])+.5*(a[:,None]==b[None,:])).mean()))
            boot.append(d)
        d=np.array(boot).mean(0)
        effects['fixed_task_mean']=dict(delta=float(np.mean([effects[t]['delta'] for t in TASKS])),ci95=np.quantile(d,[.025,.975]).tolist())
        comparisons[metric][lhs+' minus '+rhs]=effects
source_hash_checks = {}
for snapshot in ['20261119_203107', '20261126_023349']:
    source_hash_checks[snapshot] = {}
    found = [r/'appg_results/env'/snapshot/'code_sha256.txt' for r in ROOTS if (r/'appg_results/env'/snapshot/'code_sha256.txt').exists()]
    for line in (found[0].read_text().splitlines() if found else []):
        expected, relative = line.split(maxsplit=1)
        if relative in ['src/return_decomp/sac.py', 'src/return_decomp/replay.py', 'src/return_decomp/targets.py', 'src/return_decomp/trainer.py']:
            actual = hashlib.sha256((ROOT/relative).read_bytes()).hexdigest()
            assert actual == expected, relative
            source_hash_checks[snapshot][relative] = actual
result=dict(source_hash_checks=source_hash_checks, source_sha256=hashlib.sha256(b''.join(f.read_bytes() for f in curves_files)).hexdigest(),
            protocol=f'{len(rows)} unique task/variant/seed runs on {len(TASKS)} selected task(s); pilot seeds reused, not independent replications; common-horizon sensitivity at 500k vector steps; normalized trapezoidal AUC 100k-500k on the archived 100k grid, with a 50k-grid sensitivity analysis; 10 deterministic evaluation episodes per logged point; intervals are exploratory fixed-task independent-arm seed bootstrap (10000 resamples), not multiple-comparison adjusted. See protocol_primary for the primary endpoints.',
            config_variation=config_variation,summary=summary,comparisons=comparisons,audits=audits,
            limitations=['Archived code hashes verify local SAC, replay, targets and trainer against stage1 and final environment snapshots.',
                         'SAC implementation uses n-step reward replay with entropy only at bootstrap, not accumulated at intermediate steps.',
                         'No frozen-data or gradient-routing interventions establish causal mechanism in SAC.',
                         'No 30-common-reset final policy re-evaluation is included.',
                         'Exported final_return fields are NaN; use validated event scalars instead.',
                         'Support audit uses logged samples, not every replay update.'])
(OUT/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
colors=['#777777','#cd853f','#238b45','#2166ac']
ncols = 2 if len(TASKS) > 1 else 1
nrows = (len(TASKS) + ncols - 1) // ncols
fig,axes=plt.subplots(nrows,ncols,figsize=(4.5*ncols,3*nrows),sharex=True,squeeze=False)
for ax,task in zip(axes.flat,TASKS):
    for variant,color in zip(VARIANTS,colors):
        s=np.arange(50000,500001,50000)
        a=np.array([[curves[(task,variant,seed)][int(t)] for t in s] for seed in range(5)])
        m=a.mean(0);sd=a.std(0,ddof=1)
        ax.plot(s/1000,m,label=variant,color=color)
        ax.fill_between(s/1000,m-sd,m+sd,color=color,alpha=.12)
    ax.set_title(task);ax.set_xlabel('Vector steps (k)');ax.set_ylabel('Evaluation return');ax.grid(alpha=.2)
axes.flat[0].legend(fontsize=8)
fig.tight_layout();fig.savefig(OUT/'learning_curves.pdf');fig.savefig(OUT/'learning_curves.png',dpi=160);plt.close(fig)
print(json.dumps(dict(summary=summary,comparisons=comparisons,config_variation=config_variation),indent=2))
# Protocol endpoints: preserve the prewritten family-specific budgets.
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ['huber','cat_brier','mean_ce','c51']
TASKS = sorted({v['job']['env_id'] for v in export.values()})
primary={}; primary_comparisons={}
rng=np.random.default_rng(20261126)
for task in TASKS:
    key='auc_50k_500k' if task.startswith('dm_control') else 'auc_100k_1m'
    primary[task]={}
    for variant in VARIANTS:
        runs=sorted([v for v in export.values() if v['job']['env_id']==task and v['job']['variant']==variant],key=lambda v:v['job']['seed'])
        values=np.array([r[key] for r in runs])
        primary[task][variant]=dict(endpoint=key,mean=float(values.mean()),sd=float(values.std(ddof=1)),seeds=values.tolist())
for lhs,rhs in [('mean_ce','huber'),('mean_ce','cat_brier'),('c51','mean_ce')]:
    effects={}; boot=[]
    for task in TASKS:
        a=np.array(primary[task][lhs]['seeds']);b=np.array(primary[task][rhs]['seeds'])
        d=a[rng.integers(0,5,(10000,5))].mean(1)-b[rng.integers(0,5,(10000,5))].mean(1)
        effects[task]=dict(delta=float(a.mean()-b.mean()),ci95=np.quantile(d,[.025,.975]).tolist(),poi=float(((a[:,None]>b[None,:])+.5*(a[:,None]==b[None,:])).mean()))
        boot.append(d)
    d=np.array(boot).mean(0)
    effects['fixed_task_mean']=dict(delta=float(np.mean([effects[t]['delta'] for t in TASKS])),ci95=np.quantile(d,[.025,.975]).tolist(),note='Equal task weight, original return units, family-specific protocol horizons; not an IQM.')
    primary_comparisons[lhs+' minus '+rhs]=effects
result=json.loads((OUT/'summary.json').read_text()) if (OUT/'summary.json').exists() else {}
result['protocol_primary']=primary
result['protocol_primary_comparisons']=primary_comparisons
result['protocol_primary_note']='Prewritten endpoints: DMC 50k-500k (50k grid); H1 100k-1M (100k grid). Common 500k and dense-grid analyses are sensitivity checks, not replacements for the protocol endpoints.'
(OUT/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
ncols = 2 if len(TASKS) > 1 else 1
nrows = (len(TASKS) + ncols - 1) // ncols
fig,axes=plt.subplots(nrows,ncols,figsize=(4.5*ncols,3*nrows),squeeze=False)
for ax,task in zip(axes.flat,TASKS):
    end=500000 if task.startswith('dm_control') else 1000000
    steps=np.arange(50000,end+1,50000)
    for variant,color in zip(VARIANTS,['#777777','#cd853f','#238b45','#2166ac']):
        runs=sorted([v for v in export.values() if v['job']['env_id']==task and v['job']['variant']==variant],key=lambda v:v['job']['seed'])
        a=np.array([[r['curve'][str(t)] for t in steps] for r in runs])
        m=a.mean(0);sd=a.std(0,ddof=1)
        ax.plot(steps/1000,m,label=variant,color=color)
        ax.fill_between(steps/1000,m-sd,m+sd,color=color,alpha=.12)
    ax.set_title(task);ax.set_xlabel('Vector steps (k)');ax.set_ylabel('Evaluation return');ax.grid(alpha=.2)
axes.flat[0].legend(fontsize=8)
fig.tight_layout();fig.savefig(OUT/'protocol_learning_curves.pdf');fig.savefig(OUT/'protocol_learning_curves.png',dpi=160);plt.close(fig)
print(json.dumps(primary_comparisons,indent=2))

latex = [r"\begin{tabular}{lrrrr}", r"\toprule", "Task & Huber & Brier & MeanCE & C51 " + chr(92)*2, r"\midrule"]
for task, variants in primary.items():
    label = task.replace('dm_control/humanoid-', 'Humanoid-').replace('h1hand-', 'H1-').replace('-v0', '').title()
    cells = [f"${variants[v]['mean']:.1f}\\pm{variants[v]['sd']:.1f}$" for v in VARIANTS]
    latex.append(label + ' & ' + ' & '.join(cells) + ' ' + chr(92)*2)
latex += [r"\bottomrule", r"\end{tabular}"]
(OUT/'protocol_auc.tex').write_text('\n'.join(latex)+'\n')
