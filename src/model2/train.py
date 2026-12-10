# CPSC 371 Deadlock Item Recommendation Project - Team Clanker Spankers

"""Train Model 2: LightGBM (gradient-boosted trees) predicting a purchase's
2-minute impact. Each new tree corrects the mistakes of the trees so far.
The test error (RMSE) is measured after every tree, and training stops once
it hasn't improved for --patience trees; the best number of trees is kept.

With --all-data it trains the final model on train + test with exactly
--trees trees (there is no test set left to measure on).

Saves results/model2/<name>/model.txt (the trees) and params.json.

Examples:
    uv run python src/model2/train.py --leaves 63 --lr 0.1 --name try_1
    uv run python src/model2/train.py --leaves 63 --lr 0.1 --trees 800 --all-data --name final
"""
import argparse
import json
import time

import lightgbm as lgb
import numpy as np
from scipy import sparse

from data_retrieval.common import DATA_DIR, ROOT_DIR

TRAINING_DIR = DATA_DIR / "training"
RESULTS_DIR = ROOT_DIR / "results" / "model2"


def parse_args():
    parser = argparse.ArgumentParser(description="Train Model 2.")
    parser.add_argument("--name", required=True, help="folder name in results/model2/")
    parser.add_argument("--leaves", type=int, default=63, help="max leaves per tree")
    parser.add_argument("--lr", type=float, default=0.1,
                        help="learning rate: how much each tree's correction counts")
    parser.add_argument("--min-leaf-rows", type=int, default=200,
                        help="fewest purchases in a leaf (bigger = less noise)")
    parser.add_argument("--max-trees", type=int, default=3000)
    parser.add_argument("--patience", type=int, default=50,
                        help="trees without a lower test error before stopping")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--all-data", action="store_true",
                        help="final model: train on train + test")
    parser.add_argument("--trees", type=int, help="number of trees with --all-data")
    args = parser.parse_args()
    if args.all_data and args.trees is None:
        parser.error("--all-data needs --trees (the best number from the experiments)")
    return args


def load_records(splits):
    """Inputs (sparse matrix) and impact labels of one or more splits."""
    inputs, labels = [], []
    for split in splits:
        file = np.load(TRAINING_DIR / f"model_2_{split}.npz")
        inputs.append(sparse.csr_matrix((file["data"], file["indices"], file["indptr"]),
                                        shape=tuple(file["shape"])))
        labels.append(file["label"])
    if len(splits) == 1:
        return inputs[0], labels[0]
    return sparse.vstack(inputs, format="csr"), np.concatenate(labels)


def lightgbm_settings(args):
    return {
        "objective": "regression",  # predict a number (the impact score)
        "metric": ["rmse", "l1"],  # root mean squared error (decides), mean absolute error
        "learning_rate": args.lr,
        "num_leaves": args.leaves,
        "min_data_in_leaf": args.min_leaf_rows,
        # Each tree sees a random 80% of the rows and of the columns: this
        # keeps trees from all copying each other, and the seed decides which
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "feature_fraction": 0.8,
        "seed": args.seed,
        "verbose": -1,
    }


def main():
    args = parse_args()
    columns = json.loads((TRAINING_DIR / "model_2_columns.json").read_text())

    print("Loading records...")
    inputs, labels = load_records(["train", "test"] if args.all_data else ["train"])
    train = lgb.Dataset(inputs, labels, feature_name=columns["columns"],
                        categorical_feature=columns["categorical"])
    print(f"Training {args.leaves} leaves with lr {args.lr} on {len(labels):,} purchases")

    history, valid_sets, callbacks = {}, [], [lgb.log_evaluation(50)]
    if not args.all_data:
        test_inputs, test_labels = load_records(["test"])
        valid_sets = [lgb.Dataset(test_inputs, test_labels, reference=train)]
        callbacks += [lgb.early_stopping(args.patience, first_metric_only=True),
                      lgb.record_evaluation(history)]

    start = time.time()
    booster = lgb.train(lightgbm_settings(args), train,
                        num_boost_round=args.trees if args.all_data else args.max_trees,
                        valid_sets=valid_sets, valid_names=["test"][:len(valid_sets)],
                        callbacks=callbacks)
    minutes = (time.time() - start) / 60

    if args.all_data:
        best = {"trees": args.trees}
    else:
        trees = booster.best_iteration
        rmse = history["test"]["rmse"][trees - 1]
        best = {"trees": trees, "rmse": rmse, "mae": history["test"]["l1"][trees - 1],
                # share of the impact's variation the model explains (0 = none, 1 = all)
                "r2": 1 - rmse ** 2 / float(np.var(test_labels))}
        print(f"Best: {trees} trees, test RMSE {rmse:.4f}, MAE {best['mae']:.4f}, "
              f"R² {best['r2']:.4f} ({minutes:.1f} min)")

    run_dir = RESULTS_DIR / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    booster.save_model(run_dir / "model.txt", num_iteration=best["trees"])
    # params.json last: sweep.py takes it as the sign the run finished
    params = {"settings": vars(args), "best": best, "minutes": round(minutes, 1),
              "history": history.get("test", {})}
    (run_dir / "params.json").write_text(json.dumps(params))
    print(f"Saved to {run_dir}")


if __name__ == "__main__":
    main()
