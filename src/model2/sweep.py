# CPSC 371 Deadlock Item Recommendation Project - Team Clanker Spankers

"""Train every setting below of the item model (seed 0), then train the 2
best again with seed 1, so a lucky run can't win. The winner has the lowest
average test error (RMSE) over both seeds. Run train_baseline.py first.

Prints a table and saves it to results/model2/v2/sweep.csv. Finished runs
are skipped, so the sweep can be stopped (Ctrl+C) and started again.

Example:
    uv run python src/model2/sweep.py
"""
import csv
import json
import subprocess
import sys
from pathlib import Path

from model2.train import RESULTS_DIR

# (max leaves per tree, learning rate, fewest purchases per leaf, grouped: item +
# one situation group per tree). The item's signal is small, so a bigger leaf
# minimum (each split must hold on more purchases) guards against fitting noise.
SETTINGS = [
    (63, 0.05, 200, False),
    (63, 0.05, 200, True),
    (63, 0.05, 1000, False),
    (63, 0.05, 1000, True),
]

TRAIN_SCRIPT = Path(__file__).parent / "train.py"


def run_name(leaves, lr, min_leaf, grouped, seed):
    return f"gbt_{leaves}leaves_lr{lr}_min{min_leaf}{'_grouped' if grouped else ''}_seed{seed}"


def train(leaves, lr, min_leaf, grouped, seed):
    """Run train.py (unless that run already finished). Returns its best result."""
    name = run_name(leaves, lr, min_leaf, grouped, seed)
    params_path = RESULTS_DIR / name / "params.json"
    if not params_path.exists():
        print(f"\n=== {name} ===", flush=True)
        subprocess.run([sys.executable, TRAIN_SCRIPT, "--name", name, "--leaves", str(leaves),
                        "--lr", str(lr), "--min-leaf-rows", str(min_leaf), "--seed", str(seed)]
                       + ["--grouped"] * grouped,
                       check=True)
    return json.loads(params_path.read_text())["best"]


def average(runs, key):
    return sum(run[key] for run in runs) / len(runs)


def main():
    # 1. Every setting once
    rows = [{"leaves": leaves, "lr": lr, "min_leaf": min_leaf, "grouped": grouped,
             "runs": [train(leaves, lr, min_leaf, grouped, seed=0)]}
            for leaves, lr, min_leaf, grouped in SETTINGS]

    # 2. The 2 best (lowest error) again with another seed
    rows.sort(key=lambda row: row["runs"][0]["rmse"])
    for row in rows[:2]:
        row["runs"].append(train(row["leaves"], row["lr"], row["min_leaf"], row["grouped"],
                                 seed=1))

    # 3. Rank by the average over the seeds each setting has
    table = []
    for row in rows:
        runs = row["runs"]
        table.append({
            "leaves": row["leaves"],
            "lr": row["lr"],
            "min_leaf": row["min_leaf"],
            "grouped": row["grouped"],
            "seeds": len(runs),
            "rmse": round(average(runs, "rmse"), 4),
            "rmse_per_seed": " / ".join(f"{run['rmse']:.4f}" for run in runs),
            "mae": round(average(runs, "mae"), 4),
            "r2": round(average(runs, "r2"), 4),
            "impact_r2": round(average(runs, "impact_r2"), 4),
            "trees": round(average(runs, "trees")),
        })
    table.sort(key=lambda row: (-row["seeds"], row["rmse"]))

    print(f"\n{'leaves':<8}{'lr':<7}{'min leaf':<10}{'grouped':<9}{'RMSE':<9}{'per seed':<18}"
          f"{'MAE':<8}{'R²':<8}{'impact R²':<11}trees")
    for row in table:
        print(f"{row['leaves']:<8}{row['lr']:<7}{row['min_leaf']:<10}{str(row['grouped']):<9}"
              f"{row['rmse']:<9.4f}"
              f"{row['rmse_per_seed']:<18}{row['mae']:<8.4f}{row['r2']:<8.4f}"
              f"{row['impact_r2']:<11.4f}{row['trees']}")

    with open(RESULTS_DIR / "sweep.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=table[0].keys())
        writer.writeheader()
        writer.writerows(table)

    winner = table[0]
    grouped = " --grouped" if winner["grouped"] else ""
    print(f"\nWinner: {winner['leaves']} leaves with lr {winner['lr']}, at least "
          f"{winner['min_leaf']} purchases per leaf{' (grouped)' if winner['grouped'] else ''}. "
          "Train the final model with:")
    print(f"    uv run python src/model2/train.py --leaves {winner['leaves']} --lr {winner['lr']}"
          f" --min-leaf-rows {winner['min_leaf']}{grouped} --trees {winner['trees']}"
          " --all-data --name final")


if __name__ == "__main__":
    main()
