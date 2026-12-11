# CPSC 371 Deadlock Item Recommendation Project - Team Clanker Spankers
"""Re-rank Model 1's items for the website."""
import os

# PyTorch and LightGBM crash together on Macs unless LightGBM uses one thread
os.environ["OMP_NUM_THREADS"] = "1"

import lightgbm as lgb
import polars as pl

from model1.features import situation_row
from model1.model import FINAL_MODEL, load_model
from model2.features import RECENT_COLUMNS, column_names, to_dicts, to_inputs
from model2.moves import decide_order
from model2.threats import counter_tip, find_threats
from model2.train import MODEL_PATH

MODEL = lgb.Booster(model_file=MODEL_PATH)
_, LOOKUPS = load_model(FINAL_MODEL)
COLUMNS = MODEL.feature_name()
USED = [column_names(LOOKUPS).index(name) for name in COLUMNS]


def rerank(situation, item_ids, num_to_rerank=10):
    """Re-rank Model 1's first items. Returns them, and warnings about this game."""
    item_ids = list(item_ids)[:num_to_rerank]

    # One row per item, all in the same situation
    row = situation_row(situation).with_columns(
        pl.lit(situation[column], dtype=pl.Float64).alias(column) for column in RECENT_COLUMNS)
    rows = pl.concat([row.with_columns(item_id=pl.lit(item_id, dtype=pl.UInt32))
                      for item_id in item_ids])
    inputs = to_inputs(rows, LOOKUPS).toarray()[:, USED]
    # The last SHAP column is the average score, the same for every item
    shap = MODEL.predict(inputs, pred_contrib=True)[:, :-1]
    scores = shap.sum(axis=1).tolist()

    values = to_dicts(COLUMNS, inputs)
    order, moved = decide_order(item_ids, scores, to_dicts(COLUMNS, shap), values)
    threats = {tag: text for tag, text in find_threats(values[0]).items()
               if any(item[f"item_{tag}"] for item in values)}

    ranked = []
    for rank, i in enumerate(order, 1):
        item = {"item_id": item_ids[i], "rank": rank, "model1_rank": i + 1,
                "lead": None, "explanation": "", "tip": counter_tip(threats, values[i])}
        if i in moved:
            item["explanation"], lead = moved[i]
            item["lead"] = round(lead, 2)
        ranked.append(item)
    return ranked, list(threats.values())
