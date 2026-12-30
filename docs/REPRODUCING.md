# Reproducing DistRL

## Installation

Use Python 3.10. The recorded environments are listed in:

- DMC: `experiments/online_tests/requirements-online-tests.txt`
- HumanoidBench: `experiments/online_tests/requirements-h1.txt`
- SuperMimic: the lockfiles in its [source archive](https://huggingface.co/UoGLinWU/DistRL/tree/main/supermimic/g1_tracking)

For DMC, install PyTorch, the DMC package list with the Shimmy line removed, and then Shimmy separately:

```bash
python -m pip install torch==2.8.0
python -c "from pathlib import Path; p=Path('experiments/online_tests/requirements-online-tests.txt'); Path('/tmp/distrl-dmc-requirements.txt').write_text(chr(10).join(x for x in p.read_text().splitlines() if not x.lower().startswith('shimmy')))"
python -m pip install -r /tmp/distrl-dmc-requirements.txt
python -m pip install --no-deps 'Shimmy[dm-control]==2.0.0'
python -m pip install matplotlib
python -m pip install --no-deps -e .
```

For HumanoidBench, follow `experiments/sac_backbone/README.md` for its environment source commit and dependencies. Both TD3 and SAC use Gymnasium 0.29.1.

## Download data

Browse [HF](https://huggingface.co/UoGLinWU/DistRL) by algorithm, benchmark family, task and experiment. `runs.csv` lists the methods, seeds, configurations and checkpoint paths. Downloads are verified with SHA-256 and extracted into the paths used by the code.

One TD3 main experiment:

```bash
python scripts/download_data.py --algorithm td3 --suite dmc \
  --task humanoid_walk --study main --weights
```

All TD3 data:

```bash
python scripts/download_data.py --algorithm td3 --all --weights --analysis
```

One SAC task:

```bash
python scripts/download_data.py --algorithm sac --suite dmc --task humanoid_walk
python scripts/analyze_sac_backbone.py \
  --data-root data/sac/dmc/humanoid_walk --output-dir outputs/sac_analysis
```

Use `--list` to display matching packages, `--no-extract` to retain downloads only, and `--cache-dir` to choose a download cache.

## Figures and tables

```bash
python scripts/download_data.py --analysis
python scripts/build_paper_assets.py
python scripts/build_remaining_results.py --from-cache
python scripts/build_trunk_split_assets.py
python scripts/build_supermimic_assets.py
python scripts/build_reader_examples.py
python scripts/build_schematics.py
python scripts/build_mechanism_schematic.py
python scripts/build_branch_assets.py
python scripts/routing_data.py
python scripts/summarize_ladder.py
python scripts/build_main_returns.py

# SAC tables and curves
python scripts/download_data.py --algorithm sac --all
python scripts/analyze_sac_backbone.py
python scripts/build_sac_assets.py
```

Outputs are written to `paper/figures/` and `paper/tables/`. Figure builders require matplotlib, scipy and a LaTeX installation.

## Train and evaluate

An example main-study run:

```bash
python train.py --env-id dm_control/humanoid-walk-v0 \
  --critic-variant mean_ce --seed 0 --v-min -10 --v-max 40 --num-atoms 51 \
  --total-timesteps 2000001 --num-envs 8 \
  --eval-frequency 100000 --eval-episodes 10 --save-model
```

The Cat-Huber critics of the main comparison use the same settings with `--critic-variant cat_huber`. `scripts/run_factorial_queue.py` lists them as phases `e1_dmc_2m`, `e1_h1` and `e1_h1_2m`; add `--dry-run` to print the commands.

A branch continues training from a saved checkpoint with `--init-checkpoint`; see `experiments/branch/README.md`. Use `train_sac.py` for SAC. Select the saved `config.json` for each experiment's settings. Final policy evaluation tools are `scripts/evaluate_dmc_final.py` and `scripts/evaluate_final_policy_pair.py`.

The main TD3 endpoint uses 30 common deterministic reset seeds. Training-curve points use 10 episodes. SAC AUC windows are DMC 50k–500k and HumanoidBench 100k–1M. SuperMimic results are grouped by horizon, method and training seed.

## Tests

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q
```
