# Experiment matrices

Run definitions and queue tools for the experiments that were run as batches.
The main TD3 study is launched directly with `train.py` (see the repository README).

| Folder | Experiments | Entry points |
| --- | --- | --- |
| [`online_tests/`](online_tests/) | TD3 on Humanoid-Walk and further tasks: SGD critics, reward and support scaling, split critics, trunk-only supervision | `jobs.py`, `run_queue.py` |
| [`branch/`](branch/) | TD3 checkpoint branching on Humanoid-Walk: loss switches from common checkpoints, actor-readout diagnostic | `jobs.py`, `mediators.py` |
| [`sac_backbone/`](sac_backbone/) | SAC attribution on Humanoid-Walk, Humanoid-Run, H1-Walk and H1-Slide | `jobs.py`, `decide_stage.py` |

Results of all runs are on [Hugging Face](https://huggingface.co/UoGLinWU/DistRL).
