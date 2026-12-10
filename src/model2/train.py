# CPSC 371 Deadlock Item Recommendation Project - Team Clanker Spankers

"""Train Model 2's item model: LightGBM (gradient-boosted trees) predicting
how much better or worse a purchase went than the baseline expected, i.e.
impact - baseline (run train_baseline.py first). The baseline already
explains the situation, so these trees have to learn what the item adds.
Each new tree corrects the mistakes of the trees so far. The test error
(RMSE) is measured after every tree, and training stops once it hasn't
improved for --patience trees; the best number of trees is kept.

--grouped only lets a tree combine the item's columns with ONE situation
group (e.g. item x enemy_threat), see features.py for the groups.

With --all-data it trains the final model on train + test with exactly
--trees trees (there is no test set left to measure on).

Saves results/model2/v2/<name>/model.txt (the trees) and params.json.

Examples:
    uv run python src/model2/train.py --leaves 63 --lr 0.05 --name try_1
    uv run python src/model2/train.py --leaves 63 --lr 0.05 --trees 800 --all-data --name final
"""
import argparse
import json
import time

import lightgbm as lgb
import numpy as np
from scipy import sparse

from data_retrieval.common import DATA_DIR, ROOT_DIR

TRAINING_DIR = DATA_DIR / "training"
RESULTS_DIR = ROOT_DIR / "results" / "model2" / "v2"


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
    parser.add_argument("--grouped", action="store_true",
                        help="each tree: item columns + one situation group only")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--all-data", action="store_true",
                        help="final model: train on train + test")
    parser.add_argument("--trees", type=int, help="number of trees with --all-data")
    args = parser.parse_args()
    if args.all_data and args.trees is None:
        parser.error("--all-data needs --trees (the best number from the experiments)")
    return args


def load_split(split):
    """One split's inputs (sparse matrix), impact labels and match ids."""
    file = np.load(TRAINING_DIR / f"model_2_{split}.npz")
    inputs = sparse.csr_matrix((file["data"], file["indices"], file["indptr"]),
                               shape=tuple(file["shape"]))
    return inputs, file["label"], file["match_id"]


def load_records(splits):
    """Inputs, impact - baseline (the target) and the baseline, of one or
    more splits."""
    inputs, impact, baseline = [], [], []
    for split in splits:
        split_inputs, split_impact, _ = load_split(split)
        inputs.append(split_inputs)
        impact.append(split_impact)
        baseline.append(np.load(TRAINING_DIR / f"model_2_baseline_{split}.npy"))
    impact, baseline = np.concatenate(impact), np.concatenate(baseline)
    return sparse.vstack(inputs, format="csr"), impact - baseline, baseline


def grouped_constraints(groups):
    """Column indexes each tree may combine: the item's + one other group's."""
    item = [i for i, group in enumerate(groups) if group == "item"]
    return [item + [i for i, g in enumerate(groups) if g == group]
            for group in dict.fromkeys(groups) if group != "item"]


def lightgbm_settings(args, constraints=None):
    settings = {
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
    if constraints:
        settings["interaction_constraints"] = constraints
    return settings


def main():
    args = parse_args()
    columns = json.loads((TRAINING_DIR / "model_2_columns.json").read_text())

    print("Loading records...")
    inputs, labels, _ = load_records(["train", "test"] if args.all_data else ["train"])
    train = lgb.Dataset(inputs, labels, feature_name=columns["columns"],
                        categorical_feature=columns["categorical"])
    print(f"Training {args.leaves} leaves with lr {args.lr}"
          f"{' (grouped)' if args.grouped else ''} on {len(labels):,} purchases")
    constraints = grouped_constraints(columns["groups"]) if args.grouped else None

    history, valid_sets, callbacks = {}, [], [lgb.log_evaluation(50)]
    if not args.all_data:
        test_inputs, test_labels, test_baseline = load_records(["test"])
        valid_sets = [lgb.Dataset(test_inputs, test_labels, reference=train)]
        callbacks += [lgb.early_stopping(args.patience, first_metric_only=True),
                      lgb.record_evaluation(history)]

    start = time.time()
    booster = lgb.train(lightgbm_settings(args, constraints), train,
                        num_boost_round=args.trees if args.all_data else args.max_trees,
                        valid_sets=valid_sets, valid_names=["test"][:len(valid_sets)],
                        callbacks=callbacks)
    minutes = (time.time() - start) / 60

    if args.all_data:
        best = {"trees": args.trees}
    else:
        trees = booster.best_iteration
        rmse = history["test"]["rmse"][trees - 1]
        # Baseline + this model predicting the impact itself (v1 had R² 0.160)
        impact = test_labels + test_baseline
        predicted = test_baseline + booster.predict(test_inputs, num_iteration=trees)
        best = {"trees": trees, "rmse": rmse, "mae": history["test"]["l1"][trees - 1],
                # share of the leftover's variation the model explains (0 = none, 1 = all)
                "r2": 1 - rmse ** 2 / float(np.var(test_labels)),
                "impact_r2": 1 - float(np.mean((impact - predicted) ** 2) / np.var(impact))}
        print(f"Best: {trees} trees, test RMSE {rmse:.4f}, MAE {best['mae']:.4f}, "
              f"R² {best['r2']:.4f} (with the baseline: impact R² {best['impact_r2']:.4f}) "
              f"({minutes:.1f} min)")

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
