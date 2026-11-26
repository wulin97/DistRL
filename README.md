# DistRL

Code for **What Makes Distributional RL Work? Disentangling Representation, Loss, and Bellman Backup**.

We separate the effect of categorical representation, critic loss, and distributional Bellman propagation in risk-neutral continuous control.

- **Code and execution instructions:** this GitHub repository.
- **Results, experiment descriptions, and original artifacts:** [Hugging Face: UoGLinWU/DistRL](https://huggingface.co/UoGLinWU/DistRL).
- **Finding the right data and script:** [reproduction guide](docs/REPRODUCING.md).

Browse HF by **algorithm → benchmark family → task**. Each task contains its methods and seeds. SAC offers complete task-specific raw archives; TD3 currently offers task-specific main numeric results/configurations. Historical aggregate archives remain separate.

## Study structure

| Study | Purpose | Code entry points |
| --- | --- | --- |
| TD3 attribution | MSE → Huber → MeanCE → C51 on 12 tasks | `train.py`, `scripts/build_mlj_assets.py` |
| Loss controls | Categorical regression, Brier, and HL-Gauss | `train.py`, `src/return_decomp/targets.py` |
| Gradient routing | CE-Trunk, matched controls, CE-Head, and split critics | `src/return_decomp/gradient_paths.py`, `scripts/build_appg_x_assets.py` |
| Optimization and fixed data | Loss geometry, optimizer effects, and controlled fitting | `scripts/run_fixed_data_correction.py`, `scripts/run_probe_ablations.py` |
| Action ranking | Critic ordering of candidate actions | `scripts/action_ranking_probe.py` |
| Robustness | Target smoothing, reward/support scaling, and longer training | `scripts/build_mlj_remaining_results.py`, `experiments/appendix_g/` |
| SAC transfer | Attribution with a stochastic actor and soft targets | `train_sac.py`, `experiments/sac_backbone/`, `scripts/analyze_sac_backbone.py` |
| SuperMimic transfer | Scalar-target CE in a model-based actor–critic | `scripts/build_supermimic_assets.py`; training provenance is linked from HF |

TD3 carries the detailed attribution and mechanism tests. SAC and SuperMimic supply transfer evidence; the full mechanism suite was not repeated in those agents.

## Installation

Use Python 3.10 for the shared entry points. The original DMC and HumanoidBench experiments used separate environments; the recorded package lists are in [`experiments/appendix_g/`](experiments/appendix_g/). Follow the [environment notes](docs/REPRODUCING.md#environments) before installing the project.

Once dependencies are installed:

```bash
python -m pip install --no-deps -e .
python train.py --help
python train_sac.py --help
```

A short CPU smoke run, rather than a paper experiment:

```bash
OMP_NUM_THREADS=1 python train.py --env-id Pendulum-v1 \
  --critic-variant mean_ce --v-min -10 --v-max 40 \
  --total-timesteps 400 --learning-starts 200 --batch-size 32 \
  --num-envs 2 --eval-frequency 0 --no-cuda
```

Run the tests in the configured environment:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q
```

## Experimental conventions

- Step budgets count **vector steps**; eight environments produce eight transitions per vector step.
- The main categorical support is **51 atoms on [-10, 40]**. Pass these endpoints explicitly: library defaults differ.
- The main 12-task final evaluation uses **30 common reset seeds per trained model**. Logged training evaluations use **10 episodes per checkpoint**. These are distinct protocols.
- Reused pilot trajectories count once, and incomplete or exploratory runs must not enter the primary analysis by accident.
- Checkpoint contents differ between experiments. Availability of weights alone does not imply exact training resumption.

Source implementation is in `src/return_decomp/`; launch, evaluation, and analysis programs are in `scripts/`. Historical protocols remain in `docs/` and `experiments/`; their dates and obsolete planned statuses are preserved. Use the current reproduction guide and HF catalog to select the completed experiment.

## Release scope

This repository contains training and analysis code, tests, and protocol records. Large data, logs, checkpoints, and manuscript files are hosted separately. Some legacy paper-generation tools require the original artifact layout described in the reproduction guide. The SuperMimic patched framework and its third-party licenses are retained in the HF code-provenance archive rather than relicensed as part of this source tree.

The source code is provided under the repository's [MIT license](LICENSE). Upstream environments, motion datasets, and separately archived third-party code retain their own licenses.
