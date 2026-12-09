# CPSC 371 Deadlock Item Recommendation Project - Team Clanker Spankers

"""Model 1: a neural network (MLP) that scores all 156 items for one
purchase moment. 619 inputs (600 flags + 19 numbers) -> hidden layers ->
one score per item.
"""
import torch
from torch import nn


class ItemMLP(nn.Module):
    def __init__(self, num_inputs, num_items, hidden_sizes=(512, 256), dropout=0.2):
        super().__init__()
        layers = []
        size = num_inputs
        for hidden in hidden_sizes:
            layers += [nn.Linear(size, hidden), nn.ReLU(), nn.Dropout(dropout)]
            size = hidden
        layers.append(nn.Linear(size, num_items))  # one score per item
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)


def masked_scores(model, flags, numbers, blocked):
    """Item scores, with blocked items (owned, or a component of something
    owned) set to -inf so they can never be picked."""
    x = torch.cat([flags.float(), numbers], dim=1)  # the 619 inputs
    return model(x).masked_fill(blocked, float("-inf"))


def recommend(model, flags, numbers, blocked, k=5):
    """The k best items for each row: (probabilities, item indexes)."""
    probabilities = masked_scores(model, flags, numbers, blocked).softmax(dim=1)
    return probabilities.topk(k, dim=1)


def load_model(path, device="cpu"):
    """Load a model saved by train.py. Returns (model, lookups)."""
    saved = torch.load(path, map_location=device)
    model = ItemMLP(saved["num_inputs"], len(saved["lookups"]["item_ids"]),
                    saved["hidden"], saved["dropout"])
    model.load_state_dict(saved["weights"])
    model.eval()  # turns dropout off
    return model.to(device), saved["lookups"]
