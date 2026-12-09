# CPSC 371 Deadlock Item Recommendation Project - Team Clanker Spankers

"""Train Model 1 and measure it on the test set after every pass. Training
stops once macro F1 hasn't risen by at least --min-gain for --patience
passes in a row, and the weights of the best pass are kept.

With --all-data it trains the final model on train + test for exactly
--epochs passes (there is no test set left to measure on).

Saves results/<name>/model.pt and params.json (settings + every pass).

Examples:
    uv run python src/model1/train.py --hidden 512 256 --lr 0.001 --name try_1
    uv run python src/model1/train.py --hidden 512 256 --lr 0.001 --epochs 8 --all-data --name final
"""
import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from data_retrieval.common import DATA_DIR, ROOT_DIR
from model1.model import ItemMLP, masked_scores

TRAINING_DIR = DATA_DIR / "training"
RESULTS_DIR = ROOT_DIR / "results"


def parse_args():
    parser = argparse.ArgumentParser(description="Train Model 1.")
    parser.add_argument("--name", required=True, help="folder name in results/")
    parser.add_argument("--hidden", type=int, nargs="+", default=[512, 256],
                        help="hidden layer sizes, e.g. 512 256")
    parser.add_argument("--lr", type=float, default=0.001, help="learning rate")
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--max-epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=3,
                        help="passes without a real F1 rise before stopping")
    parser.add_argument("--min-gain", type=float, default=0.001,
                        help="smallest F1 rise that counts as better")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--all-data", action="store_true",
                        help="final model: train on train + test")
    parser.add_argument("--epochs", type=int, help="passes to train with --all-data")
    args = parser.parse_args()
    if args.all_data and args.epochs is None:
        parser.error("--all-data needs --epochs (the best pass from the experiments)")
    return args


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")  # NVIDIA GPU
    if torch.backends.mps.is_available():
        return torch.device("mps")  # Mac GPU
    return torch.device("cpu")


def load_records(splits, device):
    """Put the arrays of one or more splits ("train", "test") on the device."""
    files = [np.load(TRAINING_DIR / f"model_1_{split}.npz") for split in splits]
    data = {}
    for key in ["flags", "numbers", "label", "blocked"]:
        arrays = [file[key] for file in files]
        array = arrays[0] if len(arrays) == 1 else np.concatenate(arrays)
        data[key] = torch.from_numpy(array).to(device)
    data["label"] = data["label"].long()  # cross_entropy wants int64 labels
    data["blocked"] = data["blocked"].bool()  # masked_fill wants True/False
    return data


def train_one_pass(model, optimizer, data, batch_size, generator):
    """Go through every training row once, in a random order, a batch at a
    time. Returns the average loss."""
    model.train()  # dropout on
    num_rows = len(data["label"])
    order = torch.randperm(num_rows, generator=generator).to(data["label"].device)
    total_loss = 0
    for start in range(0, num_rows, batch_size):
        rows = order[start:start + batch_size]
        scores = masked_scores(model, data["flags"][rows], data["numbers"][rows],
                               data["blocked"][rows])
        # softmax, then -log(probability of the item actually bought)
        loss = F.cross_entropy(scores, data["label"][rows])
        optimizer.zero_grad()
        loss.backward()  # work out which way to nudge each weight
        optimizer.step()  # nudge them
        total_loss += loss.detach() * len(rows)
    return total_loss.item() / num_rows


@torch.no_grad()
def evaluate(model, data, batch_size=65536):
    """Macro F1, top-1 and top-5 accuracy of the #1 / top 5 picks."""
    model.eval()  # dropout off
    top1, top5_hits = [], 0
    for start in range(0, len(data["label"]), batch_size):
        rows = slice(start, start + batch_size)
        scores = masked_scores(model, data["flags"][rows], data["numbers"][rows],
                               data["blocked"][rows])
        top5 = scores.topk(5, dim=1).indices
        top5_hits += (top5 == data["label"][rows, None]).any(dim=1).sum().item()
        top1.append(top5[:, 0].cpu())
    predicted, actual = torch.cat(top1), data["label"].cpu()
    return {"macro_f1": macro_f1(predicted, actual, data["blocked"].shape[1]),
            "top1": (predicted == actual).float().mean().item(),
            "top5": top5_hits / len(actual)}


def macro_f1(predicted, actual, num_items):
    """Average F1 over every item bought at least once, where an item's
    F1 = 2 * times right / (times predicted + times bought)."""
    right = torch.bincount(actual[predicted == actual], minlength=num_items)
    times_predicted = torch.bincount(predicted, minlength=num_items)
    times_bought = torch.bincount(actual, minlength=num_items)
    f1 = 2 * right / (times_predicted + times_bought).clamp(min=1)
    return f1[times_bought > 0].mean().item()


def describe(result):
    text = f"pass {result['epoch']:>2}: loss {result['train_loss']:.4f}"
    if "macro_f1" in result:
        text += (f" | test macro F1 {result['macro_f1']:.4f}, top-1 {result['top1']:.1%},"
                 f" top-5 {result['top5']:.1%}")
    return text + f" | {result['seconds']:.0f} s"


def copy_weights(model):
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


def save_run(args, num_inputs, weights, lookups, best, history):
    run_dir = RESULTS_DIR / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"weights": weights, "num_inputs": num_inputs, "hidden": args.hidden,
                "dropout": args.dropout, "lookups": lookups}, run_dir / "model.pt")
    # params.json last: sweep.py takes it as the sign the run finished
    params = {"settings": vars(args), "best": best, "history": history}
    (run_dir / "params.json").write_text(json.dumps(params, indent=1))
    print(f"Saved to {run_dir}")


def main():
    args = parse_args()
    torch.manual_seed(args.seed)  # same starting weights for the same seed
    generator = torch.Generator().manual_seed(args.seed)  # same shuffles
    device = pick_device()
    lookups = json.loads((TRAINING_DIR / "lookups.json").read_text())

    print(f"Loading records onto {device}...")
    train = load_records(["train", "test"] if args.all_data else ["train"], device)
    test = None if args.all_data else load_records(["test"], device)

    num_inputs = train["flags"].shape[1] + train["numbers"].shape[1]
    model = ItemMLP(num_inputs, len(lookups["item_ids"]), args.hidden, args.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    print(f"Training {args.hidden} with lr {args.lr} on {len(train['label']):,} rows")

    history, best, best_weights, passes_without_gain = [], None, None, 0
    for epoch in range(1, (args.epochs if args.all_data else args.max_epochs) + 1):
        start = time.time()
        result = {"epoch": epoch,
                  "train_loss": train_one_pass(model, optimizer, train, args.batch_size, generator)}
        if test is not None:
            result.update(evaluate(model, test))
        result["seconds"] = round(time.time() - start, 1)
        history.append(result)
        print(describe(result), flush=True)
        if test is None:
            continue

        # Only a real rise counts, so a lucky wiggle can't keep training going
        if best is None or result["macro_f1"] >= best["macro_f1"] + args.min_gain:
            best, best_weights, passes_without_gain = result, copy_weights(model), 0
        else:
            passes_without_gain += 1
            if passes_without_gain == args.patience:
                print(f"Stopping: no F1 rise of {args.min_gain} in {args.patience} passes")
                break

    if test is None:  # --all-data: keep the last pass
        best, best_weights = history[-1], copy_weights(model)
    print(f"Best: {describe(best)}")
    save_run(args, num_inputs, best_weights, lookups, best, history)


if __name__ == "__main__":
    main()
