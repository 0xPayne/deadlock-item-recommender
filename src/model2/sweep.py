# CPSC 371 Deadlock Item Recommendation Project - Team Clanker Spankers

"""Train every setting below (seed 0), then train the 2 best again with
seed 1, so a lucky run can't win. The winner has the lowest average test
error (RMSE) over both seeds.

Prints a table and saves it to results/model2/sweep.csv. Finished runs are
skipped, so the sweep can be stopped (Ctrl+C) and started again.

Example:
    uv run python src/model2/sweep.py
"""
import csv
import json
import subprocess
import sys
from pathlib import Path

from data_retrieval.common import ROOT_DIR

# (max leaves per tree, learning rate)
SETTINGS = [
    (63, 0.1),
    (63, 0.05),
    (255, 0.1),
    (255, 0.05),
    (1023, 0.1),
    (1023, 0.05),
]

RESULTS_DIR = ROOT_DIR / "results" / "model2"
TRAIN_SCRIPT = Path(__file__).parent / "train.py"


def run_name(leaves, lr, seed):
    return f"gbt_{leaves}leaves_lr{lr}_seed{seed}"


def train(leaves, lr, seed):
    """Run train.py (unless that run already finished). Returns its best result."""
    name = run_name(leaves, lr, seed)
    params_path = RESULTS_DIR / name / "params.json"
    if not params_path.exists():
        print(f"\n=== {name} ===", flush=True)
        subprocess.run([sys.executable, TRAIN_SCRIPT, "--name", name, "--leaves", str(leaves),
                        "--lr", str(lr), "--seed", str(seed)], check=True)
    return json.loads(params_path.read_text())["best"]


def average(runs, key):
    return sum(run[key] for run in runs) / len(runs)


def main():
    # 1. Every setting once
    rows = [{"leaves": leaves, "lr": lr, "runs": [train(leaves, lr, seed=0)]}
            for leaves, lr in SETTINGS]

    # 2. The 2 best (lowest error) again with another seed
    rows.sort(key=lambda row: row["runs"][0]["rmse"])
    for row in rows[:2]:
        row["runs"].append(train(row["leaves"], row["lr"], seed=1))

    # 3. Rank by the average over the seeds each setting has
    table = []
    for row in rows:
        runs = row["runs"]
        table.append({
            "leaves": row["leaves"],
            "lr": row["lr"],
            "seeds": len(runs),
            "rmse": round(average(runs, "rmse"), 4),
            "rmse_per_seed": " / ".join(f"{run['rmse']:.4f}" for run in runs),
            "mae": round(average(runs, "mae"), 4),
            "r2": round(average(runs, "r2"), 4),
            "trees": round(average(runs, "trees")),
        })
    table.sort(key=lambda row: (-row["seeds"], row["rmse"]))

    print(f"\n{'leaves':<8}{'lr':<7}{'RMSE':<9}{'per seed':<18}{'MAE':<8}{'R²':<8}trees")
    for row in table:
        print(f"{row['leaves']:<8}{row['lr']:<7}{row['rmse']:<9.4f}{row['rmse_per_seed']:<18}"
              f"{row['mae']:<8.4f}{row['r2']:<8.4f}{row['trees']}")

    with open(RESULTS_DIR / "sweep.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=table[0].keys())
        writer.writeheader()
        writer.writerows(table)

    winner = table[0]
    print(f"\nWinner: {winner['leaves']} leaves with lr {winner['lr']}. "
          "Train the final model with:")
    print(f"    uv run python src/model2/train.py --leaves {winner['leaves']} --lr {winner['lr']}"
          f" --trees {winner['trees']} --all-data --name final")


if __name__ == "__main__":
    main()
