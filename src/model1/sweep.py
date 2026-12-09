# CPSC 371 Deadlock Item Recommendation Project - Team Clanker Spankers

"""Train every setting below (seed 0), then train the 2 best again with
seed 1, so a lucky run can't win. The winner is
the one with the best average macro F1 over both seeds.

Prints a table and saves it to results/sweep.csv. Finished runs are skipped,
so the sweep can be stopped (Ctrl+C) and started again.

Example:
    uv run python src/model1/sweep.py
"""
import csv
import json
import subprocess
import sys
from pathlib import Path

from data_retrieval.common import ROOT_DIR

# (hidden layer sizes, learning rate)
SETTINGS = [
    ([256], 0.001),
    ([256], 0.0003),
    ([512, 256], 0.001),
    ([512, 256], 0.0003),
    ([1024, 512], 0.001),
    ([1024, 512], 0.0003),
    # Round 2: bigger networks, with the better learning rate from round 1
    ([2048, 1024], 0.0003),
    ([1024, 1024, 512], 0.0003),
]

RESULTS_DIR = ROOT_DIR / "results"
TRAIN_SCRIPT = Path(__file__).parent / "train.py"


def run_name(hidden, lr, seed):
    return f"mlp_{'-'.join(map(str, hidden))}_lr{lr}_seed{seed}"


def train(hidden, lr, seed):
    """Run train.py (unless that run already finished). Returns its best pass."""
    name = run_name(hidden, lr, seed)
    params_path = RESULTS_DIR / name / "params.json"
    if not params_path.exists():
        print(f"\n=== {name} ===", flush=True)
        subprocess.run([sys.executable, TRAIN_SCRIPT, "--name", name,
                        "--hidden", *map(str, hidden), "--lr", str(lr),
                        "--seed", str(seed)], check=True)
    return json.loads(params_path.read_text())["best"]


def average(runs, key):
    return sum(run[key] for run in runs) / len(runs)


def main():
    # 1. Every setting once
    rows = [{"hidden": hidden, "lr": lr, "runs": [train(hidden, lr, seed=0)]}
            for hidden, lr in SETTINGS]

    # 2. The 2 best again with another seed
    rows.sort(key=lambda row: row["runs"][0]["macro_f1"], reverse=True)
    for row in rows[:2]:
        row["runs"].append(train(row["hidden"], row["lr"], seed=1))

    # 3. Rank by the average over the seeds each setting has
    table = []
    for row in rows:
        runs = row["runs"]
        table.append({
            "layers": "-".join(map(str, row["hidden"])),
            "lr": row["lr"],
            "seeds": len(runs),
            "macro_f1": round(average(runs, "macro_f1"), 4),
            "macro_f1_per_seed": " / ".join(f"{run['macro_f1']:.4f}" for run in runs),
            "top1": round(average(runs, "top1"), 4),
            "top5": round(average(runs, "top5"), 4),
            "best_pass": round(average(runs, "epoch")),
        })
    table.sort(key=lambda row: (row["seeds"], row["macro_f1"]), reverse=True)

    print(f"\n{'layers':<10}{'lr':<8}{'macro F1':<10}{'per seed':<18}"
          f"{'top-1':<8}{'top-5':<8}best pass")
    for row in table:
        print(f"{row['layers']:<10}{row['lr']:<8}{row['macro_f1']:<10.4f}"
              f"{row['macro_f1_per_seed']:<18}{row['top1']:<8.1%}{row['top5']:<8.1%}"
              f"{row['best_pass']}")

    with open(RESULTS_DIR / "sweep.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=table[0].keys())
        writer.writeheader()
        writer.writerows(table)

    winner = table[0]
    print(f"\nWinner: {winner['layers']} with lr {winner['lr']}. Train the final model with:")
    print(f"    uv run python src/model1/train.py --hidden {winner['layers'].replace('-', ' ')}"
          f" --lr {winner['lr']} --epochs {winner['best_pass']} --all-data --name final")


if __name__ == "__main__":
    main()
