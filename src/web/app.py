# CPSC 371 Deadlock Item Recommendation Project - Team Clanker Spankers

"""Website for the item recommender: a draft board where you pick the twelve
heroes, each player's items and the match state, and an API that returns the
next items to buy (Model 1), and re-rank them by expected impact (Model 2).

Example:
    uv run flask --app web.app run --debug
"""
import csv
import json

import torch
from flask import Flask, jsonify, render_template, request

from data_retrieval.common import ASSETS_DIR, ROOT_DIR
from model1.features import SITUATION_SCHEMA, encode, situation_row
from model1.model import load_model, recommend
from model2.rerank import rerank

app = Flask(__name__)

SLOTS = [("weapon", "Weapon"), ("vitality", "Vitality"), ("spirit", "Spirit")]
TIERS = [(1, "I"), (2, "II"), (3, "III"), (4, "IV")]
TEAM_SIZE = 6
MAX_ITEMS = 16  # 4 per slot type + 4 flex
SHORT_LIST = 5
MIN_SCORE = 0.01

model, lookups = load_model(ROOT_DIR / "results" / "model1" / "final" / "model.pt")
KNOWN_HEROES = set(lookups["hero_ids"])
KNOWN_ITEMS = set(lookups["item_ids"])

# The situation's id fields; every other SITUATION_SCHEMA key is a number
HERO_LIST_KEYS = ["ally_hero_ids", "enemy_hero_ids"]
ITEM_LIST_KEYS = ["items", "ally_items", "enemy_items"]
NUMBER_KEYS = [key for key in SITUATION_SCHEMA
               if key not in ["hero_id", *HERO_LIST_KEYS, *ITEM_LIST_KEYS]]
# Damage in the last 2 minutes vs enemy heroes: required, read by Model 2 (not Model 1)
RECENT_DAMAGE_KEYS = ["recent_gun_taken", "recent_spirit_taken", "recent_melee_taken",
                      "recent_damage_dealt"]


def read_csv(name):
    with open(ASSETS_DIR / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_abilities():
    """hero_id -> ability names in ability bar order (slots 1-4)."""
    abilities = {}
    for row in read_csv("abilities.csv"):
        if row["hero_id"] and row["slot"]:
            abilities.setdefault(int(row["hero_id"]), {})[int(row["slot"])] = row["name"]
    return {hero_id: [slots.get(slot, f"Ability {slot}") for slot in range(1, 5)]
            for hero_id, slots in abilities.items()}


def load_heroes():
    """Playable heroes, sorted by name for the hero grid."""
    abilities = load_abilities()
    rows = [{"hero_id": int(row["hero_id"]),
             "name": row["name"],
             "hero_type": row["hero_type"],
             "abilities": abilities.get(int(row["hero_id"]), [])}
            for row in read_csv("heroes.csv")
            if row["playable"] == "True"]
    return sorted(rows, key=lambda row: row["name"])


def load_items():
    """Items in the shop, each with the shop items it's built from."""
    rows = [row for row in read_csv("items.csv") if row["shopable"] == "True"]
    ids = {int(row["item_id"]) for row in rows}
    components = {}
    for row in read_csv("components.csv"):
        if int(row["component_id"]) in ids:
            components.setdefault(int(row["item_id"]), []).append(int(row["component_id"]))
    items = [{"item_id": int(row["item_id"]),
              "name": row["name"],
              "slot": row["slot"],
              "tier": int(row["tier"]),
              "cost": int(row["cost"]),
              "is_active": row["is_active"] == "True",
              "components": components.get(int(row["item_id"]), [])}
             for row in rows]
    return sorted(items, key=lambda item: item["name"])


def shop_layout(items):
    """The shop's columns: slot -> tier -> items, like the in-game shop."""
    return [{"slot": slot, "title": title,
             "tiers": [{"tier": tier, "numeral": numeral,
                        "cost": next((i["cost"] for i in items
                                      if i["slot"] == slot and i["tier"] == tier), None),
                        "items": [i for i in items if i["slot"] == slot and i["tier"] == tier]}
                       for tier, numeral in TIERS]}
            for slot, title in SLOTS]


# Every item the model might name, including ones no longer in the shop
ITEM_INFO = {int(row["item_id"]): {"name": row["name"], "slot": row["slot"],
                                   "cost": int(row["cost"])}
             for row in read_csv("items.csv")}

PHASE_TITLES = {"early": "Early game", "mid": "Mid game", "late": "Late game"}


def load_scenarios():
    """Real purchase moments for the scenario menu, made by
    build_scenarios.py. Empty if that hasn't been run."""
    path = ASSETS_DIR / "scenarios.json"
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def scenario_menu(scenarios):
    """The menu's groups: one per game phase, in order."""
    return [{"title": title, "scenarios": [s for s in scenarios if s["phase"] == phase]}
            for phase, title in PHASE_TITLES.items()
            if any(s["phase"] == phase for s in scenarios)]


def missing_inputs(state):
    """What the checklist still needs; recommendations wait until it's empty."""
    missing = []
    if not state.get("hero_id"):
        missing.append("your hero")
    if len(state.get("ally_hero_ids") or []) != TEAM_SIZE - 1:
        missing.append(f"all {TEAM_SIZE - 1} ally heroes")
    if len(state.get("enemy_hero_ids") or []) != TEAM_SIZE:
        missing.append(f"all {TEAM_SIZE} enemy heroes")
    for key in ITEM_LIST_KEYS:
        if not isinstance(state.get(key), list):
            missing.append(key)
    for key in NUMBER_KEYS + RECENT_DAMAGE_KEYS:
        if not isinstance(state.get(key), (int, float)) or isinstance(state.get(key), bool):
            missing.append(key)
    return missing


def make_situation(state):
    """The website's state as a situation_row() dict. Ids the model never saw
    in training (heroes or items newer than the data) are left out, since
    encode() can't place them."""
    situation = {"hero_id": state["hero_id"]}
    for key in HERO_LIST_KEYS:
        situation[key] = [hero for hero in state[key] if hero in KNOWN_HEROES]
    for key in ITEM_LIST_KEYS:
        situation[key] = [item for item in state[key] if item in KNOWN_ITEMS]
    for key in NUMBER_KEYS:
        situation[key] = float(state[key]) if key == "game_time" else int(round(state[key]))
    situation["alive"] = bool(state["alive"])
    return situation


def model_recommendations(situation):
    """Model 1's top items for one situation, best first: always the top
    SHORT_LIST, then every other item scoring at least MIN_SCORE."""
    arrays = encode(situation_row(situation), lookups)
    with torch.no_grad():
        probabilities, indexes = recommend(model,
                                           torch.from_numpy(arrays["flags"]),
                                           torch.from_numpy(arrays["numbers"]),
                                           torch.from_numpy(arrays["blocked"]).bool(),
                                           k=len(lookups["item_ids"]))
    rows = []
    for rank, (probability, index) in enumerate(zip(probabilities[0].tolist(), indexes[0].tolist())):
        if rank >= SHORT_LIST and probability < MIN_SCORE:
            break
        item_id = lookups["item_ids"][index]
        item = ITEM_INFO.get(item_id, {})
        rows.append({"item_id": item_id,
                     "name": item.get("name", f"Item {item_id}"),
                     "slot": item.get("slot"),
                     "cost": item.get("cost"),
                     "score": probability})
    return rows


@app.get("/")
def index():
    heroes = load_heroes()
    items = load_items()
    scenarios = load_scenarios()
    return render_template("index.html", heroes=heroes, items=items,
                           shop=shop_layout(items), team_size=TEAM_SIZE,
                           max_items=MAX_ITEMS, scenarios=scenarios,
                           scenario_menu=scenario_menu(scenarios))


@app.post("/api/recommend")
def recommend_api():
    state = request.get_json(silent=True) or {}
    missing = missing_inputs(state)
    if missing:
        return jsonify(error="Fill in the whole checklist first: " + ", ".join(missing)), 400
    if state["hero_id"] not in KNOWN_HEROES:
        return jsonify(error="Model 1 wasn't trained on games with this hero"), 400
    return jsonify(recommendations=model_recommendations(make_situation(state)))


@app.post("/api/rerank")
def rerank_api():
    """Model 1's items (state["candidates"], best first) re-ranked by Model 2's
    expected 2-minute impact, each with its old rank and an explanation, plus
    what is unusual about this game."""
    state = request.get_json(silent=True) or {}
    missing = missing_inputs(state)
    if missing:
        return jsonify(error="Fill in the whole checklist first: " + ", ".join(missing)), 400
    candidates = state.get("candidates")
    if not candidates or not all(item in KNOWN_ITEMS for item in candidates):
        return jsonify(error="Get Model 1's recommendations first"), 400
    if state["hero_id"] not in KNOWN_HEROES:
        return jsonify(error="Model 2 wasn't trained on games with this hero"), 400
    situation = make_situation(state) | {key: float(state[key]) for key in RECENT_DAMAGE_KEYS}
    ranked, threats = rerank(situation, candidates)
    return jsonify(recommendations=ranked, threats=threats)
