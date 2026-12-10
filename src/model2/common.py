# CPSC 371 Deadlock Item Recommendation Project - Team Clanker Spankers

"""Helpers shared by the website's re-ranking and the evaluations, so both
move items by exactly the same rule."""
import numpy as np

from model2.explain import ITEM_NAMES, best_reason

# How much higher an item must score to pass the one above it
STRONG_SIGNAL = 0.24

# Bought for souls, not for the next fight, so Model 2 can't judge them: it
# never moves them, or anything past them
FARMING_ITEMS = {item_id for item_id, name in ITEM_NAMES.items() if name in
                 ["Golden Goose Egg", "Trophy Collector", "Cultist Sacrifice", "Monster Rounds"]}


def reorder(count, passes):
    """Model 1's order, except that an item climbs past the one above it for
    as long as passes(item, the one above) is true.

    Example: scores = [0.0, 0.1, 0.5]
             reorder(3, lambda i, j: scores[i] - scores[j] >= 0.4) -> [2, 0, 1]"""
    order = []
    for i in range(count):
        position = len(order)
        while position > 0 and passes(i, order[position - 1]):
            position -= 1
        order.insert(position, i)
    return order


def decide_order(item_ids, scores, shap, values, cutoff=STRONG_SIGNAL):
    """The new order, and {item: (reason, lead)} for the ones that moved up.

    An item passes the one above it only if it scores at least cutoff higher
    AND something true about this game is part of why (explain.best_reason).

    shap and values: one {column: number} dict per item."""
    reasons = {}

    def passes(i, j):
        farming = item_ids[i] in FARMING_ITEMS or item_ids[j] in FARMING_ITEMS
        if farming or scores[i] - scores[j] < cutoff:
            return False
        support = {column: shap[i][column] - shap[j][column] for column in shap[i]}
        reason = best_reason(support, values[i])
        if reason:
            # Keep the strongest reason of all the items it passes
            strongest = max(reason, reasons.get(i, ((0, ""), 0))[0])
            lead = min(scores[i] - scores[j], reasons.get(i, (None, np.inf))[1])
            reasons[i] = (strongest, lead)
        return reason is not None

    order = reorder(len(item_ids), passes)
    return order, {i: (text, lead) for i, ((_, text), lead) in reasons.items()}


def compare(values, groups, matches):
    """The groups' averages added up with their signs, and the +- margin
    (2 standard errors, counted per match).
    groups: (which rows, +1 or -1), e.g. [(bought_ours, 1), (bought_other, -1)]"""
    total, influence = 0, np.zeros(len(values))
    for rows, sign in groups:
        mean = values[rows].mean()
        total += sign * mean
        influence[rows] += sign * (values[rows] - mean) / rows.sum()
    return total, 2 * np.sqrt((np.bincount(matches, influence) ** 2).sum())
