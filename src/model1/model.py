# CPSC 371 Deadlock Item Recommendation Project - Team Clanker Spankers

"""Model 1: a neural network that looks at a game situation and gives each of
the 156 items a score for how likely a player is to buy it next.

Example:
    model, lookups = load_model("results/model1/final/model.pt")
    probabilities, items = recommend(model, flags, numbers, blocked, k=5)
"""
import torch
from torch import nn


class ItemMLP(nn.Module):
    def __init__(self, num_inputs, num_items, hidden_sizes, dropout):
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
    """Every item's score. Blocked items get -infinity, so they're never picked."""
    x = torch.cat([flags.float(), numbers], dim=1)
    return model(x).masked_fill(blocked, float("-inf"))


def recommend(model, flags, numbers, blocked, k=5):
    """The k best items for each row: (probabilities, item indexes)."""
    probabilities = masked_scores(model, flags, numbers, blocked).softmax(dim=1)
    return probabilities.topk(k, dim=1)


def load_model(path):
    """Load a model saved by train.py. Returns (model, lookups)."""
    saved = torch.load(path, map_location="cpu")
    model = ItemMLP(saved["num_inputs"], len(saved["lookups"]["item_ids"]),
                    saved["hidden"], saved["dropout"])
    model.load_state_dict(saved["weights"])
    model.eval()  # turns dropout off
    return model, saved["lookups"]
