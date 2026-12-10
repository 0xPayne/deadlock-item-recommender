# CPSC 371 Deadlock Item Recommendation Project - Team Clanker Spankers

"""Model 2 for the website: keep Model 1's order unless an item clearly does
better in the next 2 minutes of fighting AND something about this game is why.
Every item that moves up comes with that reason.

The item model scores how much better or worse each item does than expected
in this situation. Its SHAP values say which inputs pushed the score, and
explain.py turns the strongest one into a sentence.

The situation is the same dict Model 1 uses (see model1.features.situation_row)
plus the damage the player took / dealt in the last 2 minutes:
recent_gun_taken, recent_spirit_taken, recent_melee_taken, recent_damage_dealt.

    from model2.rerank import rerank
    ranked, threats = rerank(situation, model1_item_ids)
    # ranked: [{"item_id": ..., "rank": 1, "model1_rank": 3, "lead": 0.31,
    #   "explanation": "You're building gun, and this adds to it.", "tip": ""}, ...]
    # explanation is "" if the item didn't move up, tip is "" if it counters no threat
    # threats: what is unusual about this game, e.g. ["They have a lot of healing (14 items)."]
"""
import os

# On Macs, PyTorch and LightGBM each bring their own OpenMP (threading)
# library, and LightGBM crashes if torch's was loaded first. Running
# LightGBM single-threaded avoids it (10 predictions are fast anyway).
os.environ["OMP_NUM_THREADS"] = "1"

import lightgbm as lgb
import polars as pl

from data_retrieval.common import ROOT_DIR
from model1.features import situation_row
from model1.model import load_model
from model2.common import decide_order
from model2.explain import counter_tip, find_threats
from model2.features import RECENT_COLUMNS, column_names, to_inputs

NUM_TO_RERANK = 10  # how many of Model 1's items get re-ranked

ITEM_MODEL = lgb.Booster(model_file=ROOT_DIR / "results" / "model2" / "v3" / "model.txt")
_, LOOKUPS = load_model(ROOT_DIR / "results" / "final" / "model.pt")  # Model 1's id orders
COLUMNS = ITEM_MODEL.feature_name()
USED = [column_names(LOOKUPS).index(name) for name in COLUMNS]


def rerank(situation, candidates, num_to_rerank=NUM_TO_RERANK):
    """Re-rank the first num_to_rerank candidate item ids (Model 1's, best
    first). Returns them and the game's unusual threats."""
    missing = [column for column in RECENT_COLUMNS if column not in situation]
    if missing:
        raise ValueError(f"situation is missing {missing}")
    candidates = list(candidates)[:num_to_rerank]

    # One row per candidate: the same situation, a different item
    row = situation_row(situation).with_columns(
        pl.lit(situation[column], dtype=pl.Float64).alias(column) for column in RECENT_COLUMNS)
    rows = pl.concat([row.with_columns(item_id=pl.lit(item_id, dtype=pl.UInt32))
                      for item_id in candidates])
    inputs = to_inputs(rows, LOOKUPS).toarray()[:, USED]
    # SHAP values: what every input added to each score (last column: base value)
    shap = ITEM_MODEL.predict(inputs, pred_contrib=True)[:, :-1]

    values = [dict(zip(COLUMNS, line)) for line in inputs.tolist()]
    support = [dict(zip(COLUMNS, line)) for line in shap.tolist()]
    order, reasons = decide_order(candidates, shap.sum(axis=1).tolist(), support, values)
    # Only the threats that an item in the list helps against
    threats = {tag: text for tag, text in find_threats(values[0]).items()
               if any(line[f"item_{tag}"] for line in values)}

    ranked = []
    for position, i in enumerate(order):
        explanation, lead = reasons.get(i, ("", None))
        ranked.append({"item_id": candidates[i], "rank": position + 1, "model1_rank": i + 1,
                       "lead": lead and round(lead, 2), "explanation": explanation,
                       "tip": counter_tip(threats, values[i])})
    return ranked, list(threats.values())
