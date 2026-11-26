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
