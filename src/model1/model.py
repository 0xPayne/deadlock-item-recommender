# CPSC 371 Deadlock Item Recommendation Project - Team Clanker Spankers
"""Model 1: a neural network that scores how likely a player is to buy each item next."""
import torch
from torch import nn

from data_retrieval.common import ROOT_DIR

RESULTS_DIR = ROOT_DIR / "results" / "model1"
FINAL_MODEL = RESULTS_DIR / "final" / "model.pt"
# The best settings, trained on the training matches only
TEST_MODEL = RESULTS_DIR / "mlp_1024-1024-512_lr0.0003_seed0" / "model.pt"


class ItemMLP(nn.Module):
    def __init__(self, num_inputs, num_items, hidden_sizes, dropout):
        super().__init__()
        layers = []
        size = num_inputs
        for hidden in hidden_sizes:
            layers += [nn.Linear(size, hidden), nn.ReLU(), nn.Dropout(dropout)]
            size = hidden
        layers.append(nn.Linear(size, num_items))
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
    model.eval()
    return model, saved["lookups"]
