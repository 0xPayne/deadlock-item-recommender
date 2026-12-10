# CPSC 371 Deadlock Item Recommendation Project - Team Clanker Spankers

"""Model 2 for the website: re-rank Model 1's candidate items by their
predicted 2-minute impact, with a sentence explaining each one.

The situation is the same dict Model 1 uses (see model1.features.situation_row)
plus the damage the player took / dealt in the last 2 minutes:
recent_gun_taken, recent_spirit_taken, recent_melee_taken, recent_damage_dealt.

    from model2.rerank import rerank
    ranked = rerank(situation, model1_item_ids)
    # [{"item_id": ..., "rank": 1, "model1_rank": 3, "impact": 1.8,
    #   "explanation": "Higher expected impact than the other options because ..."}, ...]
"""
import math
import os

# On Macs, PyTorch and LightGBM each bring their own OpenMP (threading)
# library, and LightGBM crashes if torch's was loaded first. Running
# LightGBM single-threaded avoids it (10 predictions take ~0.1 s anyway).
os.environ["OMP_NUM_THREADS"] = "1"

import lightgbm as lgb
import numpy as np
import polars as pl

from data_retrieval.common import ASSETS_DIR, ROOT_DIR
from model1.features import situation_row
from model1.model import load_model
from model2.build_records import RECENT_COLUMNS, column_names, to_inputs

NUM_TO_RERANK = 10  # how many of Model 1's items get re-ranked
REASONS_PER_ITEM = 2
SAME_IMPACT = 0.05  # closer than this to the average counts as "about the same"
MIN_REASON = 0.02  # a reason must move the prediction at least this much

BOOSTER = lgb.Booster(model_file=ROOT_DIR / "results" / "model2" / "final" / "model.txt")
_, LOOKUPS = load_model(ROOT_DIR / "results" / "final" / "model.pt")  # Model 1's id orders
COLUMNS = column_names(LOOKUPS)
ITEM_NAMES = dict(pl.read_csv(ASSETS_DIR / "items.csv").select("item_id", "name").iter_rows())
HERO_NAMES = dict(pl.read_csv(ASSETS_DIR / "heroes.csv").select("hero_id", "name").iter_rows())


def rerank(situation, candidates, num_to_rerank=NUM_TO_RERANK):
    """Sort the first num_to_rerank candidate item ids by predicted impact,
    best first, each with an explanation."""
    missing = [column for column in RECENT_COLUMNS if column not in situation]
    if missing:
        raise ValueError(f"situation is missing {missing}")
    candidates = list(candidates)[:num_to_rerank]

    # One row per candidate: the same situation, a different item
    row = situation_row(situation).with_columns(
        pl.lit(situation[column], dtype=pl.Float64).alias(column) for column in RECENT_COLUMNS)
    rows = pl.concat([row.with_columns(item_id=pl.lit(item_id, dtype=pl.UInt32))
                      for item_id in candidates])
    inputs = to_inputs(rows, LOOKUPS)

    impact = BOOSTER.predict(inputs)
    # SHAP values: how much each input added to each prediction (last column: the base value)
    contributions = BOOSTER.predict(inputs, pred_contrib=True)
    contributions = np.asarray(contributions.todense() if hasattr(contributions, "todense")
                               else contributions)[:, :-1]
    values = inputs.toarray()

    order = np.argsort(-impact)
    return [{"item_id": candidates[i],
             "rank": rank + 1,
             "model1_rank": int(i) + 1,
             "impact": round(float(impact[i]), 2),
             "explanation": explain(i, impact, contributions, values)}
            for rank, i in enumerate(order)]


def explain(i, impact, contributions, values):
    """Why candidate i's predicted impact is above or below the others': the
    parts of the situation that raise (or lower) its prediction the most
    compared with the other candidates. (SHAP values of the situation inputs
    differ between candidates because the trees combine them with the item.)"""
    gap = impact[i] - impact.mean()
    if abs(gap) < SAME_IMPACT:
        return "About the same expected impact as the other options."
    direction = 1 if gap > 0 else -1
    support = (contributions[i] - contributions.mean(axis=0)) * direction
    reasons = [describe(COLUMNS[c], values[i, c]) for c in np.argsort(-support)
               if COLUMNS[c] != "item" and support[c] >= MIN_REASON][:REASONS_PER_ITEM]

    start = f"{'Higher' if gap > 0 else 'Lower'} expected impact than the other options ({gap:+.1f})"
    if not reasons:
        return f"{start}, mostly because of the item itself rather than this situation."
    return f"{start} because {' and '.join(reasons)}."


def describe(column, value):
    """One situation input as a readable reason, e.g. "the enemy has Haze"."""
    if column == "hero":
        return f"you're playing {HERO_NAMES.get(LOOKUPS['hero_ids'][int(value)], 'this hero')}"
    if column in NUMBER_REASONS:
        return NUMBER_REASONS[column](value)

    # The rest are one column per hero / item id, e.g. "enemy_hero_ids_17"
    group, _, id_text = column.rpartition("_")
    name = HERO_NAMES.get(int(id_text)) if "hero" in group else ITEM_NAMES.get(int(id_text))
    has = value > 0
    count = int(value) if has else "no"
    if group == "items":
        return f"you {'own' if has else 'do not own'} {name}"
    if group == "ally_hero_ids":
        return f"{name} is {'on' if has else 'not on'} your team"
    if group == "enemy_hero_ids":
        return f"the enemy {'has' if has else 'does not have'} {name}"
    side = "ally" if group == "ally_items" else "enemy"
    plural = "allies" if side == "ally" else "enemies"
    return f"{count} {side + ' has' if value == 1 else plural + ' have'} {name}"


def ahead_or_behind(value, unit):
    return f"your team is {'ahead' if value >= 0 else 'behind'} by {abs(value):,.0f} {unit}"


# Number column -> its reason, as a function of the (unscaled) value
NUMBER_REASONS = {
    "game_minutes": lambda v: f"it's minute {v:.0f}",
    "log_souls": lambda v: f"you have {math.expm1(v):,.0f} unspent souls",
    "log_net_worth": lambda v: f"your net worth is {math.expm1(v):,.0f}",
    "level": lambda v: f"you're level {v:.0f}",
    "kills": lambda v: f"you have {v:.0f} kills",
    "deaths": lambda v: f"you have {v:.0f} deaths",
    "assists": lambda v: f"you have {v:.0f} assists",
    "last_hits": lambda v: f"you have {v:.0f} last hits",
    "denies": lambda v: f"you have {v:.0f} denies",
    "health_share": lambda v: f"you're at {v:.0%} health",
    "alive": lambda v: "you're alive" if v else "you're dead",
    "ability_1": lambda v: f"ability 1 is level {v:.0f}",
    "ability_2": lambda v: f"ability 2 is level {v:.0f}",
    "ability_3": lambda v: f"ability 3 is level {v:.0f}",
    "ability_4": lambda v: f"ability 4 is level {v:.0f}",
    "net_worth_lead": lambda v: ahead_or_behind(v, "souls"),
    "kill_lead": lambda v: ahead_or_behind(v, "kills"),
    "team_objectives_alive": lambda v: f"your team has {v:.0f} objectives left",
    "enemy_objectives_alive": lambda v: f"the enemy has {v:.0f} objectives left",
    "recent_gun_taken": lambda v: f"you've taken {v:,.0f} gun damage in the last 2 minutes",
    "recent_spirit_taken": lambda v: f"you've taken {v:,.0f} spirit damage in the last 2 minutes",
    "recent_melee_taken": lambda v: f"you've taken {v:,.0f} melee damage in the last 2 minutes",
    "recent_damage_dealt": lambda v: f"you've dealt {v:,.0f} hero damage in the last 2 minutes",
}
