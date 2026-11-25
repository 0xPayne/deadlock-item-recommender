# Deadlock Item Recommender

CPSC 371 project. Recommends the next item a Deadlock player should buy, based on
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

## Data pipeline

1. **Find matches** – query the [Deadlock API](https://api.deadlock-api.com/docs) for
   matches in a date range above a minimum rank that have a processed demo, and
   store their ids in `data/matches.db` with status `pending`.
2. **Download** – get each match's replay URL and download the replay.
3. **Parse** – run the replay through
   [`@deademx/deadlock`](https://www.npmjs.com/package/@deademx/deadlock) and write
   each item purchase plus any other information to Parquets.
4. **Clean up** – delete the replay and mark the match `done`.

Each match has one of these statuses:

| Status        | Meaning                                    |
|---------------|--------------------------------------------|
| `pending`     | Found, not processed yet                   |
| `in_progress` | Claimed by a worker                        |
| `no_replay`   | No replay available (not retried)          |
| `failed`      | Download/parse error (retried up to 3×)    |
| `done`        | Parquet written, replay deleted            |

## Project layout

```
├── data/                  # generated/shared outside of git, gitignored (see below)
│   ├── matches.db         # SQLite: match ids + processing status
│   ├── replays/           # temporary replay downloads, deleted after parsing
│   └── parquet/           # parsed purchase records
├── proposal/              # project proposal (LaTeX)
└── src/
    └── data_retrieval/    # match id collection, replay download, parsing
```

## Data and sharing

`data/` is **not** committed: replays are huge, and `matches.db` changes
constantly and would cause merge conflicts. I'll figure this out once we actually start getting data. 
