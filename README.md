# DistRL

Code for **What Makes Distributional RL Work? Disentangling Representation, Loss, and Bellman Backup**.

[Experiment data on Hugging Face](https://huggingface.co/UoGLinWU/DistRL) · [Installation and reproduction](docs/REPRODUCING.md)

## Find an experiment

Data are organized as **algorithm → benchmark → task → experiment**. Each experiment includes its methods, seeds, configurations, logs and checkpoints.

| Experiment | Code | Data |
| --- | --- | --- |
| Main attribution and loss controls | `train.py` | [TD3 tasks](https://huggingface.co/UoGLinWU/DistRL/blob/main/td3/README.md) |
| Gradient routing | `src/return_decomp/gradient_paths.py` | TD3 task → `gradient_routing` |
| Optimizer and reward scaling | `experiments/appendix_g/` | TD3 task → `optimizer` / `reward_scaling` |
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
python scripts/build_mlj_assets.py
python scripts/build_mlj_remaining_results.py --from-cache
python scripts/build_appg_x_assets.py
python scripts/build_supermimic_assets.py
```

## Conventions

- TD3/SAC budgets count vector steps, with eight environments in the main runs.
- Main categorical critics use 51 atoms on `[-10, 40]`.
- Main final returns use 30 common reset seeds per model; training curves use 10 evaluation episodes per point.
- Run indexes identify training seed, configuration, experiment and paper membership.

## Repository

`src/return_decomp/` contains the agents and losses; `scripts/` contains training, evaluation and analysis tools; `tests/` contains the checks; `docs/` and `experiments/` contain protocols.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q
```

Code is licensed under [MIT](LICENSE). Dataset and environment licenses are included with their respective sources.
