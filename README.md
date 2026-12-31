# DistRL

### 🌐 Project page: [wulin97.github.io/distrl](https://wulin97.github.io/distrl)

Videos of the trained agents and interactive figures.

Code for **Disentangling the Mechanisms of Distributional RL: Representation, Loss, and Bellman Backup**.

[Experiment data on Hugging Face](https://huggingface.co/UoGLinWU/DistRL) · [Installation and reproduction](docs/REPRODUCING.md)

## Results

![TD3 attribution overview: representation, loss, and Bellman backup, with aggregate performance across 12 tasks](docs/assets/td3-overview.png)

**TD3, 12 tasks:** final-return IQM is 0.748 for Huber, 0.662 for Cat-Huber, 0.911 for MeanCE and 0.910 for C51 (returns divided by 1,000). Cat-Huber changes only the representation, MeanCE adds the cross-entropy loss, and C51 adds the distributional backup. [Results and data](https://huggingface.co/UoGLinWU/DistRL/blob/main/td3/README.md).

<details>
<summary><strong>TD3 learning curves — DMC and HumanoidBench (12 tasks)</strong></summary>

Evaluation return, mean ± standard deviation across three training seeds.

![TD3 learning curves on all 12 DMC and HumanoidBench tasks, four tasks per row](docs/assets/td3-learning-curves.png)

[Task data](https://huggingface.co/UoGLinWU/DistRL/blob/main/td3/README.md) · [Paper figures](https://huggingface.co/UoGLinWU/DistRL/tree/main/reproduction/figures)

</details>

<details>
<summary><strong>SAC learning curves — four tasks, four critic variants</strong></summary>

Evaluation return, mean ± standard deviation across five training seeds. DMC runs use 500k vector steps; HumanoidBench runs use 1M.

![SAC learning curves comparing Huber, categorical Brier, MeanCE and C51 on four tasks](docs/assets/sac-learning-curves.png)

[Task data and summaries](https://huggingface.co/UoGLinWU/DistRL/blob/main/sac/README.md)

</details>

<details>
<summary><strong>SuperMimic learning curves — G1 motion tracking</strong></summary>

Online training return and paired MeanCE − MSE differences at horizons 16 and 32; mean ± standard deviation across five paired training seeds.

![SuperMimic G1 tracking returns and paired MeanCE minus MSE differences](docs/assets/supermimic-learning-curves.png)

[Logs, summaries and checkpoints](https://huggingface.co/UoGLinWU/DistRL/tree/main/supermimic/g1_tracking)

</details>

## Find an experiment

Data are organized as **algorithm → benchmark → task → experiment**. Each experiment includes its methods, seeds, configurations, logs and checkpoints.

| Experiment | Code | Data |
| --- | --- | --- |
| Main attribution (MSE, Huber, MeanCE, C51) | `train.py` | TD3 task → `main` |
| Cat-Huber, Brier and HL-Gauss critics | `scripts/run_factorial_queue.py` | TD3 task → `loss_controls` |
| Gradient routing | `src/return_decomp/gradient_paths.py` | TD3 task → `gradient_routing` |
| Optimizer and reward scaling | `experiments/online_tests/` | TD3 task → `optimizer` / `reward_scaling` |
| Checkpoint branching | `experiments/branch/` | TD3 Humanoid-Walk → `checkpoint_branching` |
| Fixed-data probes and action ranking | `scripts/run_fixed_data_correction.py`, `scripts/action_ranking_probe.py` | [Analysis data](https://huggingface.co/UoGLinWU/DistRL/blob/main/td3/analysis/README.md) |
| SAC attribution | `train_sac.py` | [SAC tasks](https://huggingface.co/UoGLinWU/DistRL/blob/main/sac/README.md) |
| SuperMimic | `scripts/build_supermimic_assets.py` | [G1 tracking](https://huggingface.co/UoGLinWU/DistRL/tree/main/supermimic/g1_tracking) |

## Quick start

Install dependencies using the [environment instructions](docs/REPRODUCING.md#installation), then:

```bash
python -m pip install --no-deps -e .
python train.py --help
python train_sac.py --help
```

Download one task's main experiment, including weights:

```bash
python scripts/download_data.py --algorithm td3 --suite dmc \
  --task humanoid_walk --study main --weights
```

Regenerate the paper's figures and tables:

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

## Conventions

- TD3/SAC budgets count vector steps, with eight environments in the main runs.
- Main categorical critics use 51 atoms on `[-10, 40]`.
- Main final returns use 30 common reset seeds per model; training curves use 10 evaluation episodes per point.
- Run indexes identify training seed, configuration, experiment and paper membership.

## Repository

`src/return_decomp/` contains the agents and losses; `scripts/` contains training, evaluation and analysis tools; `tests/` contains the checks; `experiments/` contains the run matrices of the batched experiments; `docs/REPRODUCING.md` covers installation and reproduction.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q
```

Code is licensed under [MIT](LICENSE). Dataset and environment licenses are included with their respective sources.
