# TD3 online tests

`jobs.py` defines every run (environment, critic variant, optimizer, step size, scale and seed).
`run_queue.py` executes the matrix, skips completed runs and writes a ledger, logs and completion records to `results/`.

```bash
python experiments/online_tests/run_queue.py            # run or resume the matrix
python experiments/online_tests/select_pilot_lr.py      # choose SGD step sizes from the pilot seed
python experiments/online_tests/curves.py               # collect evaluation curves into results/curves.json
python experiments/online_tests/analyze_online_tests.py results   # summary tables
```

`preflight.sh` checks the environment before a batch, `env_snapshot.sh` records package versions and code hashes, and `pack_results.sh` bundles `results/` with a checksum.
Environment versions: `requirements-online-tests.txt` (DMC) and `requirements-h1.txt` (HumanoidBench).
