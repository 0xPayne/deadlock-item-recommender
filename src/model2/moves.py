# CPSC 371 Deadlock Item Recommendation Project - Team Clanker Spankers

"""Decide which items move up the list, and say why.

An item only moves up if it scores clearly higher than the one above it and
there is a real reason for it in this game, like "You're building gun, and
this adds to it." SHAP values tell us what raised the score.

Example:
    order, moved = decide_order(item_ids, scores, shap, values)
"""
import polars as pl

from data_retrieval.common import ASSETS_DIR
from model2.features import TAGS

STRONG_SIGNAL = 0.24  # how much higher an item must score to pass another
MIN_SUPPORT = 0.03  # how much of that a reason must explain

LANE_ENDS = 10  # minutes
MIN_BUILD = 1600  # souls in gun / spirit items before it's "your build"
MANY_RESISTS = 3  # enemy resist items
BIG_LEAD = 5000  # team souls

ITEM_NAMES = dict(pl.read_csv(ASSETS_DIR / "items.csv").select("item_id", "name").iter_rows())
ITEM_TAGS = {row["item_id"]: {tag for tag in TAGS if row[tag]}
             for row in pl.read_csv(ASSETS_DIR / "item_tags.csv").iter_rows(named=True)}

# Bought for souls, not for the next fight, so Model 2 can't judge them
FARMING_ITEMS = {"Golden Goose Egg", "Trophy Collector", "Cultist Sacrifice", "Monster Rounds"}


def decide_order(item_ids, scores, shap, values):
    """Returns the new order, and {item: (reason, lead)} for items that moved up."""
    order, moved = [], {}
    for i in range(len(item_ids)):
        position = len(order)
        reasons, leads = [], []
        while position > 0:
            above = order[position - 1]
            lead = scores[i] - scores[above]
            names = {ITEM_NAMES[item_ids[i]], ITEM_NAMES[item_ids[above]]}
            if names & FARMING_ITEMS or lead < STRONG_SIGNAL:
                break
            support = {column: shap[i][column] - shap[above][column] for column in shap[i]}
            reason = best_reason(item_ids[i], support, values[i])
            if not reason:
                break
            reasons.append(reason)
            leads.append(lead)
            position -= 1
        order.insert(position, i)
        if reasons:
            moved[i] = (max(reasons)[1], min(leads))
    return order, moved


def best_reason(item_id, support, values):
    """The true sentence that explains the most of an item's lead, as (how
    much, sentence), or None. support: how much each input adds to the lead.

    Example: (0.08, "You're building gun, and this adds to it.")"""
    tags = ITEM_TAGS[item_id]
    gun, spirit = values["my_souls_weapon"], values["my_souls_spirit"]
    build = sum(amount for column, amount in support.items()
                if column.startswith(("items_", "my_")))
    reasons = []

    if gun >= MIN_BUILD and gun > spirit and tags & {"gun_damage", "fire_rate_ammo"}:
        reasons.append((build, "You're building gun, and this adds to it."))
    if spirit >= MIN_BUILD and spirit > gun and tags & {"spirit_damage", "cooldown_duration"}:
        reasons.append((build, "You're building spirit, and this adds to it."))

    for owned, owned_tags in ITEM_TAGS.items():
        if values[f"items_{owned}"] and tags & owned_tags:
            reasons.append((support[f"items_{owned}"],
                            f"It goes well with your {ITEM_NAMES[owned]}."))

    if values["game_minutes"] < LANE_ENDS:
        reasons.append((support["game_minutes"] + support["log_net_worth"],
                        "It's strongest in lane, so get it now."))

    resists = ["enemy_bullet_resist", "enemy_spirit_resist"]
    if sum(values[column] for column in resists) >= MANY_RESISTS and "resist_shred" in tags:
        reasons.append((sum(support[column] for column in resists),
                        "They're buying resists, and this cuts through them."))

    if values["net_worth_lead"] >= BIG_LEAD:
        reasons.append((support["net_worth_lead"],
                        "Your team is ahead, and this helps you press the lead."))

    return max((reason for reason in reasons if reason[0] >= MIN_SUPPORT), default=None)
