# CPSC 371 Deadlock Item Recommendation Project - Team Clanker Spankers

"""Train Model 2's baseline: LightGBM predicting a purchase's 2-minute impact
from the situation only (every column except the item's). The item model
(train.py) then learns impact - baseline: what the item adds.

1. Train on the training matches, stopping on the test error -> the best
   number of trees, the test rows' baseline, and the baseline the website
   uses (results/model2/v2/baseline/model.txt).
2. The training rows' baseline must come from models that never saw them,
   or it would already "know" each row's impact and leave nothing for the
   item model. So the training matches are split into 5 folds, and each
   fold is predicted by a model trained on the other 4.

Saves data/training/model_2_baseline_{train,test}.npy. Takes ~20 minutes.

Example:
    uv run python src/model2/train_baseline.py
"""
import argparse
import json
import time

import lightgbm as lgb
import numpy as np

from model2.train import RESULTS_DIR, TRAINING_DIR, lightgbm_settings, load_split


def parse_args():
    parser = argparse.ArgumentParser(description="Train Model 2's baseline.")
    parser.add_argument("--leaves", type=int, default=63)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--min-leaf-rows", type=int, default=200)
    parser.add_argument("--max-trees", type=int, default=3000)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def match_folds(match_ids, num_folds, seed):
    """Each row's fold (0 to num_folds - 1); all rows of a match share one."""
    matches = np.unique(match_ids)
    fold_of_match = np.random.default_rng(seed).permutation(len(matches)) % num_folds
    return fold_of_match[np.searchsorted(matches, match_ids)]


def main():
    args = parse_args()
    columns = json.loads((TRAINING_DIR / "model_2_columns.json").read_text())
    situation = [i for i, group in enumerate(columns["groups"]) if group != "item"]
    names = [columns["columns"][i] for i in situation]
    categorical = [name for name in columns["categorical"] if name in names]

    def dataset(inputs, labels, reference=None):
        return lgb.Dataset(inputs, labels, feature_name=names, categorical_feature=categorical,
                           reference=reference)

    print("Loading records...")
    train_inputs, train_impact, train_matches = load_split("train")
    test_inputs, test_impact, _ = load_split("test")
    train_inputs, test_inputs = train_inputs[:, situation], test_inputs[:, situation]
    start = time.time()

    # 1. All training matches, stopping on the test error
    print(f"Baseline on {len(train_impact):,} purchases, {len(names)} situation columns")
    train = dataset(train_inputs, train_impact)
    history = {}
    booster = lgb.train(lightgbm_settings(args), train, num_boost_round=args.max_trees,
                        valid_sets=[dataset(test_inputs, test_impact, train)],
                        valid_names=["test"],
                        callbacks=[lgb.log_evaluation(100), lgb.record_evaluation(history),
                                   lgb.early_stopping(args.patience, first_metric_only=True)])
    trees = booster.best_iteration
    rmse = history["test"]["rmse"][trees - 1]
    r2 = 1 - rmse ** 2 / float(np.var(test_impact))
    print(f"Best: {trees} trees, test RMSE {rmse:.4f}, R² {r2:.4f}")
    np.save(TRAINING_DIR / "model_2_baseline_test.npy",
            booster.predict(test_inputs, num_iteration=trees).astype(np.float32))

    run_dir = RESULTS_DIR / "baseline"
    run_dir.mkdir(parents=True, exist_ok=True)
    booster.save_model(run_dir / "model.txt", num_iteration=trees)

    # 2. Out-of-fold baseline for the training rows, same number of trees
    folds = match_folds(train_matches, args.folds, args.seed)
    baseline = np.zeros(len(train_impact), np.float32)
    for fold in range(args.folds):
        held_out = folds == fold
        print(f"Fold {fold + 1}/{args.folds}: predicting {held_out.sum():,} purchases", flush=True)
        fold_booster = lgb.train(lightgbm_settings(args),
                                 dataset(train_inputs[~held_out], train_impact[~held_out]),
                                 num_boost_round=trees)
        baseline[held_out] = fold_booster.predict(train_inputs[held_out])
    np.save(TRAINING_DIR / "model_2_baseline_train.npy", baseline)

    oof_r2 = 1 - float(np.mean((train_impact - baseline) ** 2) / np.var(train_impact))
    minutes = (time.time() - start) / 60
    print(f"Out-of-fold R² on the training rows: {oof_r2:.4f} (test: {r2:.4f}), "
          f"{minutes:.0f} min")
    params = {"settings": vars(args), "best": {"trees": trees, "rmse": rmse, "r2": r2,
                                               "out_of_fold_r2": oof_r2},
              "minutes": round(minutes, 1), "history": history["test"]}
    (run_dir / "params.json").write_text(json.dumps(params))
    print(f"Saved to {run_dir} and {TRAINING_DIR}")


if __name__ == "__main__":
    main()
