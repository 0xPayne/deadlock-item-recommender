# CPSC 371 Deadlock Item Recommendation Project - Team Clanker Spankers

"""Re-rank Model 1's items for the website. Most lists stay the same, because
an item only moves up for a clear reason (see moves.py).

The situation is the same as Model 1's, plus the damage taken and dealt in
the last 2 minutes.

Example:
    ranked, warnings = rerank(situation, model1_item_ids)
"""
import os

# On Macs, PyTorch and LightGBM each bring their own threading library and
# crash together. Running LightGBM on a single thread avoids it.
os.environ["OMP_NUM_THREADS"] = "1"

import lightgbm as lgb
import polars as pl

from data_retrieval.common import ROOT_DIR
from model1.features import situation_row
from model1.model import load_model
from model2.features import RECENT_COLUMNS, column_names, to_inputs
from model2.moves import decide_order
from model2.threats import counter_tip, find_threats

MODEL = lgb.Booster(model_file=ROOT_DIR / "results" / "model2" / "v3" / "model.txt")
_, LOOKUPS = load_model(ROOT_DIR / "results" / "model1" / "final" / "model.pt")
COLUMNS = MODEL.feature_name()
USED = [column_names(LOOKUPS).index(name) for name in COLUMNS]


def rerank(situation, item_ids, num_to_rerank=10):
    """Re-rank Model 1's first items (best first). Returns them, and warnings
    about this game that an item in the list helps against."""
    item_ids = list(item_ids)[:num_to_rerank]

    # One row per item: the same situation, a different item
    row = situation_row(situation).with_columns(
        pl.lit(situation[column], dtype=pl.Float64).alias(column) for column in RECENT_COLUMNS)
    rows = pl.concat([row.with_columns(item_id=pl.lit(item_id, dtype=pl.UInt32))
                      for item_id in item_ids])
    inputs = to_inputs(rows, LOOKUPS).toarray()[:, USED]
    # SHAP values: how much each input added to each score (the last column is
    # the average score, the same for every item)
    shap = MODEL.predict(inputs, pred_contrib=True)[:, :-1]
    scores = shap.sum(axis=1).tolist()

    values = [dict(zip(COLUMNS, row)) for row in inputs.tolist()]
    shap = [dict(zip(COLUMNS, row)) for row in shap.tolist()]
    order, moved = decide_order(item_ids, scores, shap, values)
    threats = {tag: text for tag, text in find_threats(values[0]).items()
               if any(item[f"item_{tag}"] for item in values)}

    ranked = []
    for rank, i in enumerate(order, 1):
        explanation, lead = moved.get(i, ("", None))
        ranked.append({"item_id": item_ids[i], "rank": rank, "model1_rank": i + 1,
                       "lead": lead and round(lead, 2), "explanation": explanation,
                       "tip": counter_tip(threats, values[i])})
    return ranked, list(threats.values())
