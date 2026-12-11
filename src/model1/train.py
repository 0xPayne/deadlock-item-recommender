# CPSC 371 Deadlock Item Recommendation Project - Team Clanker Spankers

"""Train Model 1. After every pass over the data it's tested on the test
matches, and training stops once it no longer gets better.

With --epochs it trains the final model instead: on all matches, for exactly
that many passes.

Saves results/model1/<name>/model.pt and params.json.

Examples:
    uv run python src/model1/train.py --name try_1 --hidden 512 256 --lr 0.001
    uv run python src/model1/train.py --name final --hidden 1024 1024 512 --lr 0.0003 --epochs 26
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
RESULTS_DIR = ROOT_DIR / "results" / "model1"

DROPOUT = 0.2
BATCH_SIZE = 4096
MAX_EPOCHS = 50
PATIENCE = 3  # stop after this many passes without getting better
MIN_GAIN = 0.001  # the smallest F1 rise that counts as better


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")  # NVIDIA GPU
    if torch.backends.mps.is_available():
        return torch.device("mps")  # Mac GPU
    return torch.device("cpu")


def load_records(splits, device):
    """Load "train", "test" or both onto the device."""
    files = [np.load(TRAINING_DIR / f"model_1_{split}.npz") for split in splits]
    data = {key: torch.from_numpy(np.concatenate([file[key] for file in files])).to(device)
            for key in ["flags", "numbers", "label", "blocked"]}
    data["label"] = data["label"].long()
    data["blocked"] = data["blocked"].bool()
    return data


def train_one_pass(model, optimizer, data, generator):
    """Go through every purchase once, in random order. Returns the average loss."""
    model.train()  # dropout on
    num_rows = len(data["label"])
    order = torch.randperm(num_rows, generator=generator).to(data["label"].device)
    total_loss = 0
    for rows in order.split(BATCH_SIZE):
        scores = masked_scores(model, data["flags"][rows], data["numbers"][rows],
                               data["blocked"][rows])
        loss = F.cross_entropy(scores, data["label"][rows])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.detach() * len(rows)
    return total_loss.item() / num_rows


@torch.no_grad()
def evaluate(model, data):
    """How often the item bought is the model's #1 or in its top 5, and macro F1."""
    model.eval()  # dropout off
    top5 = []
    for start in range(0, len(data["label"]), 65536):
        rows = slice(start, start + 65536)
        scores = masked_scores(model, data["flags"][rows], data["numbers"][rows],
                               data["blocked"][rows])
        top5.append(scores.topk(5, dim=1).indices.cpu())
    top5, bought = torch.cat(top5), data["label"].cpu()
    return {"macro_f1": macro_f1(top5[:, 0], bought, data["blocked"].shape[1]),
            "top1": (top5[:, 0] == bought).float().mean().item(),
            "top5": (top5 == bought[:, None]).any(dim=1).sum().item() / len(bought)}


def macro_f1(predicted, bought, num_items):
    """The average F1 of all items, so rare items count as much as popular ones.
    An item's F1 = 2 * times right / (times predicted + times bought)."""
    right = torch.bincount(bought[predicted == bought], minlength=num_items)
    times_predicted = torch.bincount(predicted, minlength=num_items)
    times_bought = torch.bincount(bought, minlength=num_items)
    f1 = 2 * right / (times_predicted + times_bought).clamp(min=1)
    return f1[times_bought > 0].mean().item()


def train(name, hidden, lr, seed=0, epochs=None):
    """Train one model and save it. Returns the results of its best pass."""
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    device = pick_device()
    lookups = json.loads((TRAINING_DIR / "lookups.json").read_text())
    data = load_records(["train", "test"] if epochs else ["train"], device)
    test = None if epochs else load_records(["test"], device)

    num_inputs = data["flags"].shape[1] + data["numbers"].shape[1]
    model = ItemMLP(num_inputs, len(lookups["item_ids"]), hidden, DROPOUT).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    print(f"\nTraining {name} on {len(data['label']):,} purchases")

    history, best = [], None
    for epoch in range(1, (epochs or MAX_EPOCHS) + 1):
        start = time.time()
        result = {"epoch": epoch, "train_loss": train_one_pass(model, optimizer, data, generator)}
        if test:
            result |= evaluate(model, test)
        result["seconds"] = round(time.time() - start, 1)
        history.append(result)
        print("  ".join(f"{key} {value:.4g}" for key, value in result.items()), flush=True)

        # The final model has nothing to be tested on, so it keeps the last pass
        if not test or not best or result["macro_f1"] >= best["macro_f1"] + MIN_GAIN:
            best = result
            weights = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        elif epoch - best["epoch"] == PATIENCE:
            break

    run_dir = RESULTS_DIR / name
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"weights": weights, "num_inputs": num_inputs, "hidden": hidden,
                "dropout": DROPOUT, "lookups": lookups}, run_dir / "model.pt")
    settings = {"name": name, "hidden": hidden, "lr": lr, "seed": seed, "epochs": epochs}
    (run_dir / "params.json").write_text(
        json.dumps({"settings": settings, "best": best, "history": history}, indent=1))
    print(f"Best pass: {best['epoch']}. Saved to {run_dir}")
    return best


def main():
    parser = argparse.ArgumentParser(description="Train Model 1.")
    parser.add_argument("--name", required=True, help="folder name in results/model1/")
    parser.add_argument("--hidden", type=int, nargs="+", required=True, help="hidden layer sizes")
    parser.add_argument("--lr", type=float, required=True, help="learning rate")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, help="final model: passes over all matches")
    train(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
