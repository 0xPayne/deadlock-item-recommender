# Deadlock Item Recommender

A website that recommends the next item a [Deadlock](https://store.steampowered.com/app/1422450/Deadlock/)
player should buy, based on their hero, their items and the state of the match. It learned from
6.1 million item purchases in 31,929 high-ranked matches.

It uses two models:

- **Model 1** (a neural network) suggests the items that players usually buy in this situation.
- **Model 2** (LightGBM) reranks Model 1's top 10 by how much each item should help in this game,
  and explains why an item moved up.

CPSC 371 course project by **Team Clanker Spankers**: Joshua Payne and Evan Johnson.

## Contents

- [Quick Start](#quick-start)
- [Requirements](#requirements)
- [Using the Website](#using-the-website)
- [Project Structure](#project-structure)
- [Downloading the Data](#downloading-the-data)
- [Collecting the Data](#collecting-the-data)
- [Training the Models](#training-the-models)
- [Data Format](#data-format)

## Quick Start

The trained models are included, so the website runs without any match data.

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/). It also installs Python for you.
2. **Mac only:** install the OpenMP library that LightGBM needs, using [Homebrew](https://brew.sh/):

   ```bash
   brew install libomp
   ```

3. Unzip the project, open a terminal in its folder and install the Python libraries:

   ```bash
   uv sync
   ```

4. Start the website:

   ```bash
   uv run flask --app web.app run
   ```

5. Open http://127.0.0.1:5000 in your browser. Press Ctrl+C in the terminal to stop it.

## Requirements

| Needed for | Requirement |
|---|---|
| Everything | uv and Python 3.12 |
| Everything, on a Mac | `libomp` |
| Collecting data only | [Node.js](https://nodejs.org/) 24 |

`uv sync` installs the exact versions of the Python libraries from `uv.lock`:

| Library | Used for |
|---|---|
| PyTorch | Model 1 |
| LightGBM | Model 2 |
| SHAP | Not used directly, but the website crashes on Macs without the packages it installs |
| Polars, NumPy, SciPy | Processing the data |
| Flask | The website |
| Requests, Zstandard | Downloading and decompressing replays |

`npm ci` installs [`@deademx/deadlock`](https://www.npmjs.com/package/@deademx/deadlock), which reads the
replay files.

## Using the Website

The quickest way to try it is to choose a real game from the scenario menu, which fills everything in.

1. **Set up the game.** Pick the 12 heroes, add everyone's items and fill in the match state. The
   checklist shows what is still missing.
2. **Press "Recommend next item"** (Model 1). It shows the top 5 items. "Show More" lists every other
   item above 1%.
3. **Press "Rerank by expected impact"** (Model 2). Arrows show how far each item moved, with the reason
   under each item that moved up. A note also warns about anything unusual, such as a lot of enemy healing.

An item only moves up for a clear reason, so many lists stay the same. The button then reads "No strong
reason to rerank". Changing anything about the game starts over from step 2.

## Project Structure

```
src/
  data_retrieval/   finds matches, downloads their replays and saves them as tables
  parser/           reads a replay file (Node.js)
  model1/           cleans the purchases, then trains and tests Model 1
  model2/           scores each purchase, then trains and tests Model 2, and reranks items
  web/              the website
assets/             hero, item and ability names, item tags and the website's scenarios
data/               the match ids; the downloaded or collected data goes here
results/            the trained models and the results of every experiment
```

## Downloading the Data

The website doesn't need this. It is only for testing or training the models again.

The data is too large for the zip (about 13 GB), so it is on OneDrive:
**[Download the data](https://gounbc-my.sharepoint.com/:f:/g/personal/paynej0_unbc_ca/IgDIdMN2flH3Trjh9gmERmIGATwtP1pXOyLMD1lFaAQ63S0?e=R6C4kr)**

Its folders match this project, so put each one in the same place here. Copy the folders below one at a time,
because replacing all of `results/` would delete the included models:

| Folder | Contents |
|---|---|
| `data/parquet/` | Every purchase, damage, event and snapshot from the 31,929 matches |
| `data/processed/` | The cleaned purchases, and how the 2 minutes after each one went |
| `data/training/` | The training and test data for both models |
| `results/model1/mlp_1024-1024-512_lr0.0003_seed0/` | The Model 1 we tested |

Then test the models without training anything:

```bash
uv run python src/model1/evaluate.py
uv run python src/model2/evaluate.py
```

## Collecting the Data

This is how we collected the data, and is only needed to collect it again. It means downloading and parsing
tens of thousands of replays. Valve deletes old replays, so some of the matches in `data/match_ids.csv` can no
longer be downloaded.

Run everything from the project folder.

1. **Install the replay parser:**

   ```bash
   npm ci
   ```

2. **Find matches.** This is already done, and the ids are in `data/match_ids.csv`. They came from:

   ```bash
   uv run python src/data_retrieval/find_matches.py --start 2026-11-06 --end 2026-12-03 --max-matches 1000000 --min-badge 91
   ```

3. **Import the match ids** into `data/matches.db`, which tracks each match's progress:

   ```bash
   uv run python src/data_retrieval/import_matches.py --file data/match_ids.csv --shard 0 --num-shards 1
   ```

4. **Process the matches.** This downloads each replay, parses it, saves its tables and deletes the replay.
   `--workers` is how many run at the same time, and `--limit 10` processes only 10 matches. Press Ctrl+C to
   stop, and run it again to continue. Keep the computer from going to sleep while it runs.

   ```bash
   uv run python src/data_retrieval/process_matches.py --workers 6
   ```

5. **Combine the matches** into one file per table in `data/parquet/`:

   ```bash
   uv run python src/data_retrieval/combine_parquet.py --shard 0 --num-shards 1
   uv run python src/data_retrieval/combine_parquet.py --merge --num-shards 1
   ```

**Sharing the work between two computers:** leave out `--num-shards 1`, and use `--shard 0` on one computer
and `--shard 1` on the other. Put both computers' `*_shard0.parquet` and `*_shard1.parquet` files in
`data/parquet/` before merging.

**After a game patch**, update the names and images from the [Deadlock API](https://deadlock-api.com/):

```bash
uv run python src/data_retrieval/download_assets.py
uv run python src/data_retrieval/download_images.py
```

## Training the Models

This needs `data/parquet/` from [Downloading the Data](#downloading-the-data). Run the steps in order, because
Model 2 uses Model 1's files. Training replaces the saved models in `results/`.

### Model 1

1. Remove purchases that weren't a real choice, then build the training and test data:

   ```bash
   uv run python src/model1/clean_purchases.py
   uv run python src/model1/build_records.py
   ```

2. Train the best settings on the training matches, then compare the model with recommending popular items:

   ```bash
   uv run python src/model1/train.py --name mlp_1024-1024-512_lr0.0003_seed0 --hidden 1024 1024 512 --lr 0.0003
   uv run python src/model1/evaluate.py
   ```

3. Train the website's model on all matches:

   ```bash
   uv run python src/model1/train.py --name final --hidden 1024 1024 512 --lr 0.0003 --epochs 26
   ```

`src/model1/sweep.py` is how we found the best settings. It skips any settings that already have results, so
delete the `mlp_*` folders in `results/model1/` first to run it again.

### Model 2

1. Tag the items, score the 2 minutes after each purchase, then build the training and test data:

   ```bash
   uv run python src/model2/build_item_tags.py
   uv run python src/model2/build_outcomes.py
   uv run python src/model2/build_records.py
   ```

2. Train it, then check if it helps on matches it never trained on:

   ```bash
   uv run python src/model2/train.py
   uv run python src/model2/evaluate.py
   ```

### Website Scenarios

Pick the real games in the website's scenario menu again:

```bash
uv run python src/web/build_scenarios.py
```

## Data Format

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
