# CPSC 371 Deadlock Item Recommendation Project - Team Clanker Spankers

"""Model 2 for the website: keep Model 1's order unless an item has a clearly
higher predicted 2-minute impact, and explain every move. Small differences
are mostly noise, so about 7 in 8 lists stay exactly as Model 1 ranked them.

Two models add up to the predicted impact:
    baseline    what to expect from the situation, the same for every item
    item model  how much better or worse this item does; decides the moves

"impact" is the sum, so it is negative for every item when the situation is
bad (e.g. far behind). Only compare it between items of the same list.

The situation is the same dict Model 1 uses (see model1.features.situation_row)
plus the damage the player took / dealt in the last 2 minutes:
recent_gun_taken, recent_spirit_taken, recent_melee_taken, recent_damage_dealt.

    from model2.rerank import rerank
    ranked, threats = rerank(situation, model1_item_ids)
    # ranked: [{"item_id": ..., "rank": 1, "model1_rank": 3, "impact": 1.84,
    #   "lead": 0.47, "explanation": "Moved above ...", "tip": ""}, ...]
    # explanation is "" if the item didn't move up, tip is "" if it counters no threat
    # threats: what is unusual about this game, e.g. ["The enemies have a lot of healing ..."]
"""
import os

# On Macs, PyTorch and LightGBM each bring their own OpenMP (threading)
# library, and LightGBM crashes if torch's was loaded first. Running
# LightGBM single-threaded avoids it (10 predictions are fast anyway).
os.environ["OMP_NUM_THREADS"] = "1"

import lightgbm as lgb
import numpy as np
import polars as pl

from data_retrieval.common import ROOT_DIR
from model1.features import situation_row
from model1.model import load_model
from model2.explain import ITEM_NAMES, counter_tip, find_threats, why_up
from model2.features import RECENT_COLUMNS, column_group, column_names, to_inputs

NUM_TO_RERANK = 10  # how many of Model 1's items get re-ranked
# How much higher an item must score to pass the one above it. Lower = more
# changes; evaluate.py shows how often lists change.
STRONG_SIGNAL = 0.4

V2_DIR = ROOT_DIR / "results" / "model2" / "v2"
BASELINE = lgb.Booster(model_file=V2_DIR / "baseline" / "model.txt")
ITEM_MODEL = lgb.Booster(model_file=V2_DIR / "final" / "model.txt")
_, LOOKUPS = load_model(ROOT_DIR / "results" / "final" / "model.pt")  # Model 1's id orders
COLUMNS = column_names(LOOKUPS)
COLUMN_GROUPS = np.array([column_group(name) for name in COLUMNS])


def rerank(situation, candidates, num_to_rerank=NUM_TO_RERANK):
    """Re-rank the first num_to_rerank candidate item ids (Model 1's, best
    first), moving only the ones with a strong signal. Returns them and the
    game's unusual threats."""
    missing = [column for column in RECENT_COLUMNS if column not in situation]
    if missing:
        raise ValueError(f"situation is missing {missing}")
    candidates = list(candidates)[:num_to_rerank]

    # One row per candidate: the same situation, a different item
    row = situation_row(situation).with_columns(
        pl.lit(situation[column], dtype=pl.Float64).alias(column) for column in RECENT_COLUMNS)
    rows = pl.concat([row.with_columns(item_id=pl.lit(item_id, dtype=pl.UInt32))
                      for item_id in candidates])
    inputs = to_inputs(rows, LOOKUPS).toarray()

    expected = BASELINE.predict(inputs[:1, COLUMN_GROUPS != "item"])[0]
    scores = ITEM_MODEL.predict(inputs)
    # SHAP values: what every input added to each score (last column: base value)
    shap = ITEM_MODEL.predict(inputs, pred_contrib=True)[:, :-1]
    names = [ITEM_NAMES[item_id] for item_id in candidates]

    threats = find_threats(dict(zip(COLUMNS, inputs[0])))
    order = reorder(scores)
    ranked = []
    for position, i in enumerate(order):
        values = dict(zip(COLUMNS, inputs[i]), hero=situation["hero_id"])
        passed = [j for j in order[position + 1:] if j < i]  # items it climbed past
        explanation, lead = "", None  # only climbs are explained
        if passed:
            lead = scores[i] - scores[passed].mean()
            explanation = why_up([names[j] for j in passed], lead, COLUMNS,
                                 shap[i] - shap[passed].mean(axis=0), values)
        ranked.append({"item_id": candidates[i], "rank": position + 1, "model1_rank": i + 1,
                       "impact": round(float(expected + scores[i]), 2),
                       "lead": None if lead is None else round(float(lead), 2),
                       "explanation": explanation, "tip": counter_tip(threats, values)})
    return ranked, list(threats.values())


def reorder(scores, cutoff=STRONG_SIGNAL):
    """Model 1's order, except that an item climbs past the one above it for
    as long as it scores at least cutoff higher.

    Example: reorder([0.0, 0.1, 0.5]) -> [2, 0, 1] with a cutoff of 0.4"""
    order = []
    for i in range(len(scores)):
        position = len(order)
        while position > 0 and scores[i] - scores[order[position - 1]] >= cutoff:
            position -= 1
        order.insert(position, i)
    return order
