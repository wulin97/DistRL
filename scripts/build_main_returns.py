#!/usr/bin/env python3
"""Final returns of the five critics on the twelve tasks (mean and standard deviation over three seeds)."""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper/tables/main_returns.tex"
MS = (("mse", "MSE"), ("huber", "Huber"), ("cat_huber", "Cat-Huber"), ("mean_ce", "MeanCE"), ("c51", "C51"))
DMC = [(f"dm_control/{t}-v0", n) for t, n in (("dog-run", "Dog-Run"), ("dog-stand", "Dog-Stand"), ("dog-trot", "Dog-Trot"),
       ("dog-walk", "Dog-Walk"), ("humanoid-run", "Humanoid-Run"), ("humanoid-walk", "Humanoid-Walk"))]
H1 = [(f"h1hand-{t}-v0", n) for t, n in (("run", "Run"), ("pole", "Pole"), ("sit_simple", "Sit-Simple"),
      ("slide", "Slide"), ("stand", "Stand"), ("walk", "Walk"))]


def seeds(env, m):
    d = (ROOT / "outputs/robust_final_eval/dmc" / env.replace("/", "_") if env.startswith("dm_control")
         else ROOT / "outputs/mechanism_followup/final_policy_pair" / env)
    fs = [d / f"{m}__seed{s}/summary.json" for s in range(3)]
    return [json.loads(f.read_text())["deterministic_return_mean"] for f in fs]


L = [r"\begin{tabular}{@{}lccccc@{}}", r"\toprule", "Task & " + " & ".join(n for _, n in MS) + r" \\", r"\midrule"]
for k, (title, tasks) in enumerate(((r"DeepMind Control Suite", DMC), ("HumanoidBench H1", H1))):
    if k:
        L.append(r"\addlinespace[2pt]")
    L.append(rf"\multicolumn{{6}}{{@{{}}l}}{{\textit{{{title}}}}} \\")
    for env, name in tasks:
        v = [seeds(env, m) for m, _ in MS]
        best = max(np.mean(x) for x in v)
        cells = [(rf"$\mathbf{{{np.mean(x):.1f}}}$" if np.mean(x) == best else f"${np.mean(x):.1f}$")
                 + rf"\,{{\scriptsize$\pm{np.std(x, ddof=1):.1f}$}}" for x in v]
        L.append(f"{name} & " + " & ".join(cells) + r" \\")
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text("\n".join(L + [r"\bottomrule", r"\end{tabular}"]) + "\n")
print(OUT.read_text())
