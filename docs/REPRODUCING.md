# Reproducing the experiments

## Code and data

Use [GitHub](https://github.com/wulin97/DistRL) for code and [Hugging Face](https://huggingface.co/UoGLinWU/DistRL/tree/main) for results, raw archives, and experiment navigation. Record the Git commit used for a reproduction. Historical run source hashes identify the original training implementation; the public release additionally contains portable launcher and analysis-path improvements.

There are three different reproduction tasks:

1. **Recompute statistics:** download the relevant CSV/JSON summaries and run the analysis program.
2. **Reevaluate saved policies:** also download the corresponding checkpoints and install the task environment.
3. **Retrain:** use the original resolved configuration and matching environment. Exact replay of a historical trajectory is not guaranteed.

A historical run can support more than one analysis. Refer to its original run ID rather than counting every appearance as a new training seed.

## Environments

The implementation uses the Gymnasium **0.29.1** API. Installing the newest Gymnasium without checking compatibility changes the environment API.

Recorded dependency lists:

- DMC: `experiments/appendix_g/requirements-appg.txt` (original Python 3.9 environment).
- HumanoidBench: `experiments/appendix_g/requirements-h1.txt` (Python 3.10 environment).
- SAC setup and HumanoidBench source commit: `experiments/sac_backbone/README.md`.
- SuperMimic: use the lockfiles and dependency sources in its code-provenance archive.

The recorded DMC environment pairs Gymnasium 0.29.1 with Shimmy 2.0.0 using a `--no-deps` install; Shimmy's declared requirement conflicts with that historical pairing. Follow the recorded setup rather than asking pip to resolve the entire historical list at once. This is a description of the experiment environment, not a claim that its package metadata is conflict-free. Install a PyTorch build appropriate to your hardware. Visualization additionally uses matplotlib and scipy; some publication figure builders require a LaTeX installation.

The source was checked with the existing Python 3.10 HumanoidBench environment. With the original artifacts present, all 51 tests passed. In the independent code-only checkout, 50 tests passed and the historical-checkpoint integration check was skipped; short CPU SAC training for all four reported SAC variants is included. This does not substitute for rerunning the full DMC/H1 experiment matrices in a fresh environment.

## Main TD3 experiment

Start from the [TD3 task directory](https://huggingface.co/UoGLinWU/DistRL/blob/main/td3/README.md). Each of the 12 task folders exposes its 360 final-evaluation episode rows, 12 resolved configurations and run index. These are task-specific numeric/configuration exports; the main raw logs and checkpoints remain to be added. The historical all-task numeric source is also retained.

To regenerate those task indexes from the original `td3/main` numeric export, use `scripts/index_td3_main_by_task.py --main-dir <td3/main> --output-dir <release>`.

Resolved run configurations in the data archive are authoritative. For example, a single MeanCE run of the main recipe is:

```bash
python train.py --env-id dm_control/humanoid-walk-v0 \
  --critic-variant mean_ce --seed 0 \
  --v-min -10 --v-max 40 --num-atoms 51 \
  --total-timesteps 2000001 --num-envs 8 \
  --eval-frequency 100000 --eval-episodes 10 \
  --save-model --experiment-stage reproduction-main
```

Repeat with the intended tasks, variants, and seeds. The logged evaluations above are not the main 30-reset final endpoint. The evaluation tools are `scripts/evaluate_dmc_final.py`, `scripts/evaluate_final_policy_pair.py`, and `scripts/summarize_robust_final.py`; inspect their `--help` and use the archive's common reset protocol.

`cat_huber`, `cat_brier`, `hl_gauss`, and the routing variants are separate controls, not additional nodes of the main four-method ladder. Original protocols remain in the dated documents in `docs/`. Machine-specific queue programs accept `PYTHON` and `H1_PYTHON` overrides in the public release; run H1 tools in a configured HumanoidBench environment.

## SAC

Choose one task in the [SAC task directory](https://huggingface.co/UoGLinWU/DistRL/blob/main/sac/README.md): `dmc/humanoid_walk`, `dmc/humanoid_run`, `humanoidbench/h1_walk`, or `humanoidbench/h1_slide`. Each task folder has all four methods × five seeds, directly browsable results/configurations, and a `runs.tar.gz` containing its 20 run logs and 60 checkpoint files.

Download the task's `runs.tar.gz` and `.sha256` file, then:

```bash
sha256sum -c runs.tar.gz.sha256
mkdir -p data/sac_task
tar -xzf runs.tar.gz -C data/sac_task
python scripts/analyze_sac_backbone.py \
  --data-root data/sac_task --output-dir outputs/sac_task
```

The same analysis program accepts a single task or the historical all-task archive. It audits the raw event logs and archived source hashes, and writes per-run CSV, bootstrap statistics, curves, and LaTeX tables. Protocol AUC uses DMC 50k–500k and H1 100k–1M; the common 500k window is a sensitivity analysis. Pilot seeds on two tasks are reused, not extra replications. Single-task protocol-AUC means, SDs and seed values were checked against the all-task results; Monte Carlo bootstrap draws may differ when the selected task set changes.

The historical aggregate export, including preflight/global records, is retained under [sac/archives/20261126](https://huggingface.co/UoGLinWU/DistRL/tree/main/sac/archives/20261126). It is not needed for downloading a single task. The task archives preserve `outputs/` and `appg_results/` paths internally.

To regenerate the task packages from that original archive and its audited analysis outputs:

```bash
python scripts/package_sac_by_task.py --archive original_sac_results.tar.gz \
  --analysis-dir outputs/sac_analysis --output-dir release
```

To retrain, use `train_sac.py`; the staged protocol is `experiments/sac_backbone/PROTOCOL.md`. The queue's continuation decision is specific to the original experiment; it is not required to launch an individual run directly. Its n-step target includes entropy at the bootstrap, without accumulated intermediate entropy terms.

## Mechanism and robustness results

The existing [5090 result archive](https://huggingface.co/UoGLinWU/DistRL/blob/main/td3/archives/5090_20261119/appg_results_icl-5090.ri.cmu.edu_20261119_001320.tar.gz) contains server-run mechanism and robustness extensions, not the full primary 12-task dataset. Use `experiments/appendix_g/PROTOCOL.md`, `README_SUPPLEMENT.md`, `scripts/build_appg_x_assets.py`, and the archive's run/configuration records to identify each contrast.

The HF catalog includes main-matrix numeric results and configurations, and marks which original logs, checkpoints and older local results still await publication. An available server archive must not be interpreted as an all-experiments release.

## SuperMimic

Use [the five-seed export](https://huggingface.co/UoGLinWU/DistRL/tree/main/supermimic/supermimic_5seed_20261123_091702). It separates results, checkpoints, and patched-framework provenance. Follow its README for source versions, motion inputs, extraction layout, and evaluation definitions.

For paper analysis, place the exported `summaries/` at `outputs/supermimic_5seed/summaries/` and run:

```bash
mkdir -p aaa_latex/mlj_latex/figures aaa_latex/mlj_latex/tables
python scripts/build_supermimic_assets.py
```

The summaries cover H=16/32 × MSE/MeanCE × seeds 0–4. Training return, fixed-motion evaluation, and randomized-state evaluation are separate endpoints. Historical three-seed and 10k exploratory results are retained in the original archive but are not the final five-seed comparison. Original LAFAN1 motion data are not redistributed.

## Original layout for figure scripts

Older figure builders expect artifact paths under `outputs/` and write to `aaa_latex/mlj_latex/figures/` and `tables/`. Create these output directories first. `scripts/build_mlj_assets.py` additionally reads frozen manuscript-analysis inputs such as `learning_curve_data.json` and `remaining_results.json` from that manuscript directory. Source availability alone does not imply those data have already been published; follow HF's release status and extraction instructions. Manuscript export/archive tools need the original manuscript tree, which is outside this code-only release.
