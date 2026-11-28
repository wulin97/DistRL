# SAC experiments

| Benchmark | Tasks | Vector steps | Methods | Seeds |
| --- | --- | ---: | --- | --- |
| DMC | Humanoid-Walk, Humanoid-Run | 500,001 | Huber, Brier, MeanCE, C51 | 0–4 |
| HumanoidBench | H1-Walk, H1-Slide | 1,000,001 | Huber, Brier, MeanCE, C51 | 0–4 |

[Data](https://huggingface.co/UoGLinWU/DistRL/blob/main/sac/README.md)

## Environments

Use Python 3.10, Gymnasium 0.29.1 and PyTorch 2.8.0. DMC dependencies are in `../online_tests/requirements-online-tests.txt`; HumanoidBench dependencies are in `../online_tests/requirements-h1.txt`.

Install Shimmy separately after the environment packages:

```bash
python -m pip install --no-deps 'Shimmy[dm-control]==2.0.0'
python -m pip install --no-deps -e .
```

HumanoidBench source:

```bash
git clone https://github.com/carlosferrazza/humanoid-bench.git
git -C humanoid-bench checkout cb1189039151c8aadaaa987b442da54383c87fab
python -m pip install --no-deps -e humanoid-bench
```

## Train

From the code repository root:

```bash
python train_sac.py --env-id dm_control/humanoid-walk-v0 \
  --critic-variant mean_ce --seed 0 --v-min -10 --v-max 40 \
  --total-timesteps 500001 --num-envs 8 \
  --eval-frequency 50000 --eval-episodes 10 --save-model
```

Use `jobs.py` and `decide_stage.py` to run the staged experiment matrix.
