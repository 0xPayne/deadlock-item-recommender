# Deadlock Item Recommender

Recommends the next item a [Deadlock](https://store.steampowered.com/app/1422450/Deadlock/) player should buy,
based on their hero, every player's items and the state of the match. It learned from 6.1 million purchases in
31,929 high-ranked matches.

**[Report (PDF)](report/build/report.pdf)** · **[Dataset](https://huggingface.co/datasets/0xPayne/deadlock-purchase-context)** · **[Quick Start](#quick-start)**

![The website, with a moment from a real match loaded](docs/images/website.png)

## How It Works

![Collect, prepare, Model 1, Model 2](docs/images/pipeline.png)

| Model 1: what would a skilled player buy? | Model 2: will it help in this match? |
|---|---|
| ![Model 1](docs/images/model1.png) | ![Model 2](docs/images/model2.png) |
| A neural network scores all 156 items from 619 inputs: every player's hero and items, and the match state. Items the player can't buy are masked out. | Gradient boosted trees estimate how much each of Model 1's top 10 items helps the player's fights over the next 2 minutes. An item only moves up for a clear reason, which is shown to the player. |

## Example

In this real moment, Model 1 recommends Lifestrike. Model 2 moves Spirit Snatch to the top, which is the item the
player really bought, and explains why.

| Model 1 | After Model 2 |
|---|---|
| ![Model 1's recommendations](docs/images/before.png) | ![After Model 2 reranks them](docs/images/after.png) |

## Results

Tested on 6,386 matches that neither model was trained on.

| Method | Top 1 | Top 5 | Top 10 | Macro F1 |
|---|---|---|---|---|
| Most popular for the hero | 16.6% | 47.5% | 65.3% | 0.079 |
| Most popular for the hero and game time | 26.1% | 61.6% | 78.0% | 0.168 |
| **Model 1** | **57.8%** | **88.4%** | **95.1%** | **0.508** |

Top 5 is how often the item the player bought was among the 5 recommended. For Model 2, items it ranked 1–3 were
followed by better fights than items it ranked 8–10 (+0.154 ± 0.019 fight score) and a slightly higher win rate
(+0.89 ± 0.51 percentage points). It changes 3.9% of lists. The [report](report/build/report.pdf) explains both
models and their results in full.

## Quick Start

The trained models are included, so the website runs without the dataset.

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/), which also installs Python 3.12.
   On a Mac, also install LightGBM's OpenMP library with [Homebrew](https://brew.sh/): `brew install libomp`.
2. Clone the repository and install the Python libraries:

   ```bash
   git clone https://github.com/0xPayne/deadlock-item-recommender.git
   cd deadlock-item-recommender
   uv sync
   ```

3. Start the website, then open http://127.0.0.1:5000:

   ```bash
   uv run flask --app web.app run
   ```

The quickest way to try it is to pick a real game from the scenario menu, then press **Recommend next item**
(Model 1) and **Rerank by expected impact** (Model 2).

## Repository

```
src/
  data_retrieval/   finds matches, downloads their replays and saves them as tables
  parser/           reads a replay file (Node.js)
  model1/           cleans the purchases, then trains and tests Model 1
  model2/           scores each purchase, then trains and tests Model 2, and reranks items
  web/              the website
assets/             hero, item and ability names, item tags and the website's scenarios
data/               the match ids; the dataset goes here
results/            the trained models and the results of every experiment
report/             the report and its figures
docs/images/        the pictures in this README
```

| Library | Used for |
|---|---|
| PyTorch | Model 1 |
| LightGBM | Model 2 |
| Polars, NumPy, SciPy | Processing the data |
| Flask | The website |
| Requests, Zstandard | Downloading and decompressing replays |
| SHAP | Not used directly, but the website crashes on Macs without the packages it installs |
| [`@deademx/deadlock`](https://www.npmjs.com/package/@deademx/deadlock) | Reading replays (Node.js 24, data collection only) |

## Reproducing the Results

Run every command from the project folder. Training replaces the saved models in `results/`.

**1. Download the dataset** (about 4.8 GB) from [Hugging Face](https://huggingface.co/datasets/0xPayne/deadlock-purchase-context).
Its card describes every table and column.

```bash
uvx --from huggingface_hub hf download 0xPayne/deadlock-purchase-context --repo-type dataset \
    --include "parquet/*" --include "processed/*" --local-dir data
```

**2. Model 1.** Build the training and test data, train the tested model (about 10 minutes for us), compare it
with recommending popular items, then train the website's model on all matches:

```bash
uv run python src/model1/build_records.py
uv run python src/model1/train.py --name mlp_1024-1024-512_lr0.0003_seed0 --hidden 1024 1024 512 --lr 0.0003
uv run python src/model1/evaluate.py
uv run python src/model1/train.py --name final --hidden 1024 1024 512 --lr 0.0003 --epochs 26
```

**3. Model 2.** Build its training and test data, train it, then check if it helps:

```bash
uv run python src/model2/build_records.py
uv run python src/model2/train.py
uv run python src/model2/evaluate.py
```

**4. The website's scenarios:** `uv run python src/web/build_scenarios.py`

<details>
<summary><b>Rebuilding the processed data</b></summary>

The dataset's `processed/` folder is built from `parquet/` by these steps:

```bash
uv run python src/model1/clean_purchases.py   # removes purchases that weren't a real choice
uv run python src/model2/build_item_tags.py   # tags each item with what it does
uv run python src/model2/build_outcomes.py    # scores the 2 minutes after each purchase
```

`src/model1/sweep.py` is how we chose Model 1's settings. It skips settings that already have results, so delete
the `mlp_*` folders in `results/model1/` to run it again.
</details>

<details>
<summary><b>Collecting the data from scratch</b></summary>

This downloads and parses tens of thousands of replays. Valve deletes old replays, so some of the matches in
`data/match_ids.csv` can no longer be downloaded. It also needs [Node.js](https://nodejs.org/) 24.

```bash
npm ci   # installs the replay parser

# Already done: the match ids are in data/match_ids.csv
uv run python src/data_retrieval/find_matches.py --start 2026-11-06 --end 2026-12-03 --max-matches 1000000 --min-badge 91

uv run python src/data_retrieval/import_matches.py --file data/match_ids.csv --shard 0 --num-shards 1
uv run python src/data_retrieval/process_matches.py --workers 6   # Ctrl+C stops it; run again to continue
uv run python src/data_retrieval/combine_parquet.py --shard 0 --num-shards 1
uv run python src/data_retrieval/combine_parquet.py --merge --num-shards 1
```

To share the work between two computers, leave out `--num-shards 1` and use `--shard 0` on one computer and
`--shard 1` on the other. Put both computers' `*_shard0.parquet` and `*_shard1.parquet` files in `data/parquet/`
before merging.

After a game patch, update the names and images from the [Deadlock API](https://deadlock-api.com/):

```bash
uv run python src/data_retrieval/download_assets.py
uv run python src/data_retrieval/download_images.py
```
</details>

## Report

*Deadlock Item Recommendation Using Neural Networks and Gradient Boosted Trees* covers the related work, how the
dataset was built, both models and how they were tested, and what the results mean.

<a href="report/build/report.pdf"><img src="docs/images/report.png" width="300" alt="The report's first page"></a>

## License

The code is under the [MIT License](LICENSE). The [dataset](https://huggingface.co/datasets/0xPayne/deadlock-purchase-context)
is under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).

Deadlock and its game data, names and images belong to Valve Corporation. This project is not affiliated with or
endorsed by Valve. Matches were found with the [Deadlock API](https://deadlock-api.com/).
