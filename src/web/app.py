# CPSC 371 Deadlock Item Recommendation Project - Team Clanker Spankers

"""Website for the item recommender: a page to select between model 1 or 2 and then enter the match state and an
API that returns the next items to buy."""
import csv

from flask import Flask, jsonify, render_template, request

from data_retrieval.common import ASSETS_DIR

app = Flask(__name__)


def load_heroes():
    """Playable heroes, sorted by name for the dropdown."""
    with open(ASSETS_DIR / "heroes.csv", newline="", encoding="utf-8") as f:
        rows = [{"hero_id": int(row["hero_id"]), "name": row["name"]}
                for row in csv.DictReader(f)
                if row["playable"] == "True"] 
    return sorted(rows, key=lambda row: row["name"])


def fake_recommendations(state):
    """Same shape the real recommender will return. TODO: replace with
    recommend(state) once Model 1 is trained."""
    return [{"name": "Extra Spirit", "slot": "spirit", "score": 0.9},
            {"name": "Extra Health", "slot": "vitality", "score": 0.7},
            {"name": "Close Quarters", "slot": "weapon", "score": 0.5}]


@app.get("/")
def index():
    return render_template("index.html", heroes=load_heroes())


@app.post("/api/recommend")
def recommend():
    state = request.get_json(silent=True) or {} 
    if not state.get("hero_id"):
        return jsonify(error="Pick a hero first"), 400
    return jsonify(recommendations=fake_recommendations(state))
