# Deadlock Item Recommender

Recommends the next item a Deadlock player should buy, based on
their hero, current items and the match state, using item purchases taken from
historical match replays.

## Requirements

- [uv](https://docs.astral.sh/uv/getting-started/installation/) (Python package manager; installs Python 3.12 for you)
- [Node.js](https://nodejs.org/) 24 (see `.nvmrc`; any version ≥ 23 runs `.ts` files directly)

## Setup

```bash
git clone https://github.com/0xPayne/deadlock-item-recommender.git
cd deadlock-item-recommender
uv sync      # creates .venv with the exact Python packages from uv.lock
npm ci       # installs the replay parser from package-lock.json
```

### Adding dependencies

- Python: `uv add <package>` (updates `pyproject.toml` and `uv.lock`; commit both)
- JS: `npm install <package>` (commit `package.json` and `package-lock.json`)

After pulling changes that touch the lock files, rerun `uv sync` / `npm ci`.

## Running the Website

The site is built in Python using Flask. After completing [Setup](#setup), start it from the  project root:

```bash
uv run flask --app web.app run --debug
```
Then open http://127.0.0.1:5000 in your browser.
## Using the Models

The site uses two different AI models:
- **Model 1** (neural network) suggests items based on what players usually buy in this situation.
- **Model 2** (LightGBM) re-ranks Model 1's top 10 by how much each item should help in this game.

1. **Set up the game**: pick heroes for you, your allies and the enemies, add everyone's items,
   and fill in the Match state form. Or choose a game from the scenario menu to fill it all in.
   The Inputs checklist on the left shows what is still missing.
2. **Recommend next item** (Model 1): shows the top 5 items. Show More lists every other item
   above 1%.
3. **Rerank by expected impact** (Model 2): the same button, pressed again. Arrows show how far each
   item moved, with the reason it moved, and a note under the list warns about anything unusual
   about the enemies (e.g. a lot of healing). An item only moves up for a clear reason, so most
   lists stay the same, and the button then reads "No strong reason to rerank".

Changing anything about the game sets the button back to Recommend.
## Collecting data

0. **Pre-Setup**:
    - Mac: Run the process_matches script using ```caffeinate -i <rest of command>```.
    - Windows: Settings → System → Power -> Screen, sleep & hibernate timeouts -> Change all to Never.

1. **Get up to date**: pull the most recent commit and do the [Setup](#setup) above.

   ```bash
   git pull
   uv sync
   npm ci
   ```

2. **Find matches** (Already done: data/match_ids.csv is in repo. Skip to step 3.):

   ```bash
   uv run python src/data_retrieval/find_matches.py --start 2026-11-06 --end 2026-12-03 \
       --max-matches 1000000 --min-badge 91 --out data/match_ids.csv
   ```

3. **Import your shard** into `data/matches.db` (Josh is shard 0, Evan is shard 1):

   ```bash
   uv run python src/data_retrieval/import_matches.py --file data/match_ids.csv --shard 1
   ```

4. **Process matches**: download each replay, parse it, save the Parquet files, delete the replay. You can experiment with the number of workers.

   ```bash
   uv run python src/data_retrieval/process_matches.py --workers 6
   ```

   Ctrl+C stops it; run it again to continue where it left off.

5. **Combine your shard**: join your per-match files into one file per table in `data/parquet/`
   (e.g. `purchases_shard1.parquet`). The per-match files are kept. (Josh is shard 0, Evan is shard 1)

   ```bash
   uv run python src/data_retrieval/combine_parquet.py --shard 1
   ```

   Once both shards are in `data/parquet/`, merge them:

   ```bash
   uv run python src/data_retrieval/combine_parquet.py --merge
   ```


## Training the Models

Both models are already trained and saved in `results/`, so this is only needed to train them again.
It needs the combined match data from [Collecting data](#collecting-data).

### Model 1

Remove purchases that weren't a real choice, then build the training and test data:

```bash
uv run python src/model1/clean_purchases.py
uv run python src/model1/build_records.py
```

Find the best settings (trains many models), then train the final model on all matches:

```bash
uv run python src/model1/sweep.py
uv run python src/model1/train.py --name final --hidden 1024 1024 512 --lr 0.0003 --epochs 26
```

Compare the best model with recommending popular items:

```bash
uv run python src/model1/evaluate.py
```

### Model 2

Tag the items, score how the 2 minutes after each purchase went, and build the training and test data:

```bash
uv run python src/model2/build_item_tags.py
uv run python src/model2/build_outcomes.py
uv run python src/model2/build_records.py
```

Train it, then check if it helps:

```bash
uv run python src/model2/train.py
uv run python src/model2/evaluate.py
```

### Website scenarios

Pick the real games in the scenario menu:

```bash
uv run python src/web/build_scenarios.py
```

## Assets

Id to name lookups, so we don't need the API:

- `assets/heroes.csv`: `hero_id` → name
- `assets/items.csv`: shop items, `item_id` → name, slot, tier, cost
- `assets/abilities.csv`: hero abilities, `ability_id` → name, hero
- `assets/weapons.csv`: hero guns, `ability_id` → name, hero

`ability_id` in damage and events can be an item, an ability or a weapon. Refresh after a game patch:

```bash
uv run python src/data_retrieval/download_assets.py
uv run python src/data_retrieval/download_images.py   # hero and item images for the website
```

## Output

Each match gets one file in each of `data/parquet/{purchases,damage,events,snapshots}/<match_id>.parquet`.
All tables have `match_id`, `game_time` (seconds since the game started, pauses not counted)
and `player_slot` (0-11). Teams are 0 and 1. Column types are in `src/data_retrieval/tables.py`.

### purchases

One row per item bought, with the game state just before it. `ability_1` to `ability_4` are the
points in each ability (0 locked, 1 unlocked, 2-4 upgrades), in the order of `slot` in `assets/abilities.csv`.

```python
{'match_id': 131980792, 'game_time': 612.6, 'player_slot': 6, 'purchase_index': 7,
 'item_id': 1342610602, 'hero_id': 6, 'team': 0, 'won': False, 'game_version': 6858,
 'alive': True, 'souls': 838, 'net_worth': 10438, 'level': 16,
 'kills': 2, 'deaths': 2, 'assists': 0, 'last_hits': 55, 'denies': 11,
 'health': 1997, 'max_health': 2043,
 'items': [3862866912, 98582110, 1437614329, 2481177645, 26002154, 2971868509],
 'ability_1': 1, 'ability_2': 4, 'ability_3': 2, 'ability_4': 3,
 'ally_hero_ids': [14, 64, 60, 4, 1], 'enemy_hero_ids': [13, 27, 18, 20, 63, 77],
 'ally_items': [2010028405, 7409189, ...], 'enemy_items': [4104549924, 968099481, ...],
 'team_net_worth': 65115, 'enemy_net_worth': 58191, 'team_kills': 20, 'enemy_kills': 11,
 'team_objectives_alive': 13, 'enemy_objectives_alive': 12}
```

### damage

Damage from one attacker to one victim in one second, from one ability/item and one
damage type (`gun`, `spirit`, `melee`, `pure` or `other`). At least one side is a hero.

```python
{'match_id': 131980792, 'game_time': 604, 'attacker_slot': 0, 'attacker_type': 'hero',
 'victim_slot': 3, 'victim_type': 'hero', 'damage_type': 'gun', 'ability_id': 1080948381,
 'damage': 24, 'damage_before_resist': 25, 'hits': 8, 'headshot_hits': 1}

{'match_id': 131980792, 'game_time': 601, 'attacker_slot': 7, 'attacker_type': 'hero',
 'victim_slot': None, 'victim_type': 'Trooper', 'damage_type': 'gun', 'ability_id': 556186193,
 'damage': 146, 'damage_before_resist': 117, 'hits': 7, 'headshot_hits': 7}
```

### events

Kills, objectives destroyed, mid boss kills, rejuvenator pickups and items sold.
`team` is the team that gets credit for the event.

```python
{'match_id': 131980792, 'game_time': 325.7, 'event_type': 'hero_kill', 'team': 0,
 'player_slot': 4, 'target_slot': 2, 'assister_slots': [3], 'ability_id': 3156905386,
 'souls': 625, 'objective': None}

{'match_id': 131980792, 'game_time': 414.8, 'event_type': 'objective_destroyed', 'team': 1,
 'player_slot': 11, 'target_slot': None, 'assister_slots': [], 'ability_id': None,
 'souls': 1375, 'objective': 'guardian'}

{'match_id': 131980792, 'game_time': 301.5, 'event_type': 'item_sold', 'team': 0,
 'player_slot': 4, 'target_slot': None, 'assister_slots': [], 'ability_id': 968099481,
 'souls': None, 'objective': None}
```

### snapshots

Every player's stats every 10 seconds.

```python
{'match_id': 131980792, 'game_time': 600.0, 'player_slot': 0, 'team': 1, 'hero_id': 13,
 'alive': True, 'souls': 185, 'net_worth': 8985, 'level': 14,
 'kills': 1, 'deaths': 4, 'assists': 1, 'last_hits': 58, 'denies': 0,
 'hero_damage': 2091, 'objective_damage': 97, 'healing': 0,
 'health': 1264, 'max_health': 1264}
```
