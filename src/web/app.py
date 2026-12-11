# CPSC 371 Deadlock Item Recommendation Project - Team Clanker Spankers

"""The website. You pick the 12 heroes, everyone's items and the match state,
and it recommends your next item (Model 1), then re-ranks the list (Model 2).

Example:
    uv run flask --app web.app run --debug
"""
import csv
import json

import torch
from flask import Flask, abort, jsonify, render_template, request

from data_retrieval.common import ASSETS_DIR, ROOT_DIR
from model1.features import SITUATION_SCHEMA, encode, situation_row
from model1.model import load_model, recommend
from model2.features import RECENT_COLUMNS
from model2.rerank import rerank

app = Flask(__name__)

SLOTS = [("weapon", "Weapon"), ("vitality", "Vitality"), ("spirit", "Spirit")]
TIERS = [(1, "I"), (2, "II"), (3, "III"), (4, "IV")]
PHASES = [("early", "Early game"), ("mid", "Mid game"), ("late", "Late game")]
TEAM_SIZE = 6
MAX_ITEMS = 16  # 4 per slot type + 4 flex
SHORT_LIST = 5
MIN_SCORE = 0.01

model, lookups = load_model(ROOT_DIR / "results" / "model1" / "final" / "model.pt")
KNOWN_HEROES = set(lookups["hero_ids"])
KNOWN_ITEMS = set(lookups["item_ids"])

# What the page sends: lists of ids, and numbers
HERO_LISTS = ["ally_hero_ids", "enemy_hero_ids"]
ITEM_LISTS = ["items", "ally_items", "enemy_items"]
NUMBERS = [key for key in SITUATION_SCHEMA if key not in ["hero_id", *HERO_LISTS, *ITEM_LISTS]]


# ---------- Heroes, items and scenarios for the page ----------

def read_csv(name):
    with open(ASSETS_DIR / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


ITEM_INFO = {int(row["item_id"]): {"name": row["name"], "slot": row["slot"], "cost": int(row["cost"])}
             for row in read_csv("items.csv")}


def load_heroes():
    """Playable heroes by name, each with its 4 abilities in order."""
    abilities = {(row["hero_id"], row["slot"]): row["name"] for row in read_csv("abilities.csv")}
    heroes = [{"hero_id": int(row["hero_id"]), "name": row["name"], "hero_type": row["hero_type"],
               "abilities": [abilities[row["hero_id"], slot] for slot in "1234"]}
              for row in read_csv("heroes.csv") if row["playable"] == "True"]
    return sorted(heroes, key=lambda hero: hero["name"])


def load_items():
    """Shop items by name, each with the shop items it's built from."""
    items = {int(row["item_id"]): {"item_id": int(row["item_id"]), "name": row["name"],
                                   "slot": row["slot"], "tier": int(row["tier"]),
                                   "cost": int(row["cost"]), "is_active": row["is_active"] == "True",
                                   "components": []}
             for row in read_csv("items.csv") if row["shopable"] == "True"}
    for row in read_csv("components.csv"):
        item_id, component_id = int(row["item_id"]), int(row["component_id"])
        if item_id in items and component_id in items:
            items[item_id]["components"].append(component_id)
    return sorted(items.values(), key=lambda item: item["name"])


def shop_layout(items):
    """The shop's columns, each split into tiers, like in the game."""
    columns = []
    for slot, title in SLOTS:
        tiers = []
        for tier, numeral in TIERS:
            in_tier = [item for item in items if item["slot"] == slot and item["tier"] == tier]
            if in_tier:
                tiers.append({"numeral": numeral, "cost": in_tier[0]["cost"], "items": in_tier})
        columns.append({"slot": slot, "title": title, "tiers": tiers})
    return columns


@app.get("/")
def index():
    items = load_items()
    scenarios = json.loads((ASSETS_DIR / "scenarios.json").read_text(encoding="utf-8"))
    return render_template("index.html", heroes=load_heroes(), items=items, shop=shop_layout(items),
                           scenarios=scenarios, phases=PHASES, team_size=TEAM_SIZE, max_items=MAX_ITEMS)


# ---------- Recommendations ----------

def missing_inputs(state):
    """What still has to be filled in."""
    missing = []
    if not state.get("hero_id"):
        missing.append("your hero")
    if len(state.get("ally_hero_ids") or []) != TEAM_SIZE - 1:
        missing.append(f"all {TEAM_SIZE - 1} ally heroes")
    if len(state.get("enemy_hero_ids") or []) != TEAM_SIZE:
        missing.append(f"all {TEAM_SIZE} enemy heroes")
    missing += [key for key in ITEM_LISTS if not isinstance(state.get(key), list)]
    missing += [key for key in NUMBERS + RECENT_COLUMNS if type(state.get(key)) not in (int, float)]
    return missing


def read_situation():
    """The game situation the page sent, checked and ready for the models."""
    state = request.get_json(silent=True) or {}
    missing = missing_inputs(state)
    if missing:
        abort(400, "Fill in the whole checklist first: " + ", ".join(missing))
    if state["hero_id"] not in KNOWN_HEROES:
        abort(400, "The models weren't trained on games with this hero")

    # Heroes and items newer than our data are left out
    situation = {"hero_id": state["hero_id"]}
    situation |= {key: [hero for hero in state[key] if hero in KNOWN_HEROES] for key in HERO_LISTS}
    situation |= {key: [item for item in state[key] if item in KNOWN_ITEMS] for key in ITEM_LISTS}
    situation |= {key: round(state[key]) for key in NUMBERS}
    situation |= {key: float(state[key]) for key in ["game_time", *RECENT_COLUMNS]}
    situation["alive"] = bool(state["alive"])
    return situation


def model_recommendations(situation):
    """Model 1's items, best first: the top 5, and any others scoring at
    least 1%."""
    arrays = encode(situation_row(situation), lookups)
    flags, numbers, blocked = (torch.from_numpy(arrays[key]) for key in ["flags", "numbers", "blocked"])
    with torch.no_grad():
        scores, indexes = recommend(model, flags, numbers, blocked.bool(), k=len(KNOWN_ITEMS))

    items = []
    for score, i in zip(scores[0].tolist(), indexes[0].tolist()):
        if len(items) >= SHORT_LIST and score < MIN_SCORE:
            break
        item_id = lookups["item_ids"][i]
        items.append({"item_id": item_id, **ITEM_INFO[item_id], "score": score})
    return items


@app.post("/api/recommend")
def recommend_api():
    return jsonify(recommendations=model_recommendations(read_situation()))


@app.post("/api/rerank")
def rerank_api():
    """Re-rank Model 1's items, sent as "candidates", with Model 2."""
    situation = read_situation()
    candidates = request.json.get("candidates")
    if not candidates or not set(candidates) <= KNOWN_ITEMS:
        abort(400, "Get Model 1's recommendations first")
    ranked, threats = rerank(situation, candidates)
    return jsonify(recommendations=ranked, threats=threats)


@app.errorhandler(400)
def show_error(error):
    return jsonify(error=error.description), 400
