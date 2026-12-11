# CPSC 371 Deadlock Item Recommendation Project - Team Clanker Spankers

"""Find the best settings for Model 1. Trains every setting once, then the
best 2 again with another seed, so a lucky run can't win.

Finished runs are skipped, so you can stop it (Ctrl+C) and start again.
Saves results/model1/sweep.csv.

Example:
    uv run python src/model1/sweep.py
"""
import json

from data_retrieval.common import write_csv
from model1.train import RESULTS_DIR, train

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


def run(hidden, lr, seed):
    """The best pass of one training run. Only trains it if it isn't done yet."""
    name = f"mlp_{'-'.join(map(str, hidden))}_lr{lr}_seed{seed}"
    params = RESULTS_DIR / name / "params.json"
    if params.exists():
        return json.loads(params.read_text())["best"]
    return train(name, hidden, lr, seed)


def summarize(hidden, lr, runs):
    """One row of the table: the average over the runs."""
    def average(key):
        return sum(run[key] for run in runs) / len(runs)

    return {"layers": "-".join(map(str, hidden)), "lr": lr, "seeds": len(runs),
            "macro_f1": round(average("macro_f1"), 4),
            "macro_f1_per_seed": " / ".join(f"{run['macro_f1']:.4f}" for run in runs),
            "top1": round(average("top1"), 4), "top5": round(average("top5"), 4),
            "best_pass": round(average("epoch"))}


def main():
    results = [(hidden, lr, [run(hidden, lr, seed=0)]) for hidden, lr in SETTINGS]
    results.sort(key=lambda result: result[2][0]["macro_f1"], reverse=True)
    for hidden, lr, runs in results[:2]:
        runs.append(run(hidden, lr, seed=1))

    table = [summarize(*result) for result in results]
    table.sort(key=lambda row: (row["seeds"], row["macro_f1"]), reverse=True)
    write_csv(RESULTS_DIR / "sweep.csv", table)
    for row in table:
        print("  ".join(f"{key} {value}" for key, value in row.items()))

    best = table[0]
    print("\nTrain the final model with:\n    uv run python src/model1/train.py --name final "
          f"--hidden {best['layers'].replace('-', ' ')} --lr {best['lr']} --epochs {best['best_pass']}")


if __name__ == "__main__":
    main()
