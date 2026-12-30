# Checkpoint branching

TD3 on Humanoid-Walk. Each branch starts from a saved checkpoint (actor, both critics and their target networks) and continues online training with one of three critic losses: MeanCE, Brier or Cat-Huber. Replay and optimizer states start empty. The first 10k vector steps are collected with the loaded actor plus exploration noise, identically for all branches.

| Start | Source run (seed, step) | Branch length | Losses | Branch seeds | Runs |
| --- | --- | ---: | --- | --- | ---: |
| Late (`stall-*`) | MeanCE 4 @250k, 6 @300k, 8 @200k | 150k | 3 | 1000–1004 | 45 |
| Rescue (`rescue-*`) | Brier 0, 1, 7 @250k | 150k | 3 | 1000–1004 | 45 |
| Rescue, extended (`adamlong-rescue`) | Brier 0, 1, 7 @250k | 250k | MeanCE, Brier | 1000–1004 | 30 |
| Early (`early-*`) | MeanCE 4, 6, 8 @50k, 100k, 150k | 150k | 3 | 1000–1004 | 135 |
| Early, extended (`adamlong`) | MeanCE 4, 6, 8 @50k, 100k, 150k | 400k | 3 | 1000–1004 | 135 |
| Readout diagnostic (`readoutT5`) | MeanCE 4, 6, 8 @50k, 100k, 150k | 400k | Cat-Huber; MeanCE @100k | 1000–1004 | 60 |

Source runs are the `loss_controls` runs of Humanoid-Walk (`factorial-e1-*`). The readout diagnostic trains the actor through `softmax(logits / 5)`; critic training is unchanged.

[Data](https://huggingface.co/UoGLinWU/DistRL/tree/main/td3/dmc/humanoid_walk/checkpoint_branching) · [Readout diagnostic](https://huggingface.co/UoGLinWU/DistRL/tree/main/td3/dmc/humanoid_walk/readout_diagnostic) · [Analysis data](https://huggingface.co/UoGLinWU/DistRL/tree/main/td3/analysis/checkpoint_branching)

## Run

The start checkpoints are included in the branching checkpoint archive (`experiments/branch/init/<instance>.pt`):

```bash
python scripts/download_data.py --algorithm td3 --suite dmc --task humanoid_walk \
  --study checkpoint_branching --weights
```

A single branch:

```bash
python train.py --env-id dm_control/humanoid-walk-v0 --critic-variant cat_brier --seed 1000 \
  --init-checkpoint experiments/branch/init/early-hw-s4-100k.pt \
  --total-timesteps 400001 --num-envs 8 --learning-starts 10000 \
  --eval-frequency 10000 --eval-episodes 10 --v-min -10 --v-max 40 --save-model
```

The full matrix, with `jobs.py` phases `adam`, `early`, `early_long`, `rescue_long` and `readout`:

```bash
python experiments/online_tests/run_queue.py --jobs experiments/branch/jobs.py \
  --phase early_long --gpus 0,1,2,3 --per-gpu 4 --max-concurrency 16
python experiments/online_tests/curves.py
```

## Analysis

```bash
python experiments/branch/mediators.py      # after the adam phase: p^T m and trunk effective rank
python scripts/build_branch_assets.py       # paper/figures/training_ways.pdf, branch tables
```

`build_branch_assets.py` reads `branch_adam_curves_all.json`, `branch_adamlong_curves.json` and `branch_rescue250_curves.json` in `outputs/theory_probe/`, included in `download_data.py --analysis`. `build_paper_figures.py` plots the curves together with the source runs before each checkpoint (`branch_source_curves.json`, from `scripts/extract_branch_sources.py`) and training from scratch (`scratch_curves.json`, from `scripts/extract_scratch_curves.py`).

Relative AUC is the mean AUC of the five branch seeds of a loss divided by that of MeanCE. AUC averages the 10-episode evaluation return every 10k steps from 10k to the branch end; takeoff means a final return above 200.

## Fixed-data probes

`scripts/theory_probe.py` runs fixed-data measurements at a single checkpoint: Bellman-target construction (`build`), Monte Carlo action gradients (`mcgrad`), Gauss–Newton curvature at a common reference point (`reference`), SGD refits (`refit`), one-step improvement (`onestep`) and directional derivatives (`dirderiv`). Outputs are written to `outputs/theory_probe/<env>_<method>_seed<seed>_<step>k/`.

```bash
python scripts/theory_probe.py build --seed 5 --step 300000
python scripts/theory_probe.py reference --seed 5 --step 300000
```
