# AGENTS.md

## Setup

Requires **Python 3.8.13**, **Java**, and a **conda** environment. `pip install -r requirements.txt` alone is not sufficient — the setup script also installs `faiss-cpu` and `openjdk=11` via conda and builds the search index.

```sh
conda create -n webshop python=3.8.13
conda activate webshop
./setup.sh -d small   # or -d all for full 1.18M product dataset
```

**ARM Mac (Apple Silicon):** use `./setup_arm.sh` instead. See `README_INSTALL_ARM-MAC.md` for required package version overrides (`Werkzeug==2.2.2`, `numpy-1.24.4`, `transformers==4.23.1`, `PyYAML==6.0.1`). Do NOT use `pip install -U 'spacy[apple]'`; install spaCy via conda first and remove `spacy==3.3.0` from `requirements.txt`.

## Running the App

```sh
./run_dev.sh    # Flask dev server with --log --attrs flags; visit http://localhost:3000/ABC
./run_prod.sh   # Production mode (--log only, no FLASK_ENV=development)
```

The app is launched as a module: `python -m web_agent_site.app`. Do not run `app.py` directly.

## Product Data

By default the app loads only **1,000 products** (`data/items_shuffle_1000.json`). To switch to the full dataset, edit `web_agent_site/utils.py`:

```python
# Comment out the _1000 lines and uncomment:
DEFAULT_ATTR_PATH = join(BASE_DIR, '../data/items_ins_v2.json')
DEFAULT_FILE_PATH = join(BASE_DIR, '../data/items_shuffle.json')
```

Data files live in `data/` (not committed; downloaded by `setup.sh` via `gdown`).

## Search Engine

The Lucene-based search index must be built before the app or gym env will work:

```sh
cd search_engine
python convert_product_file_format.py   # converts items.json → required doc format
./run_indexing.sh                        # builds indexes/
```

This is done automatically by `setup.sh` but must be re-run if product data changes.

## Gym Environments

Two OpenAI gym environments are registered:

- `WebAgentTextEnv-v0` — text/simple mode, no browser needed
- `WebAgentSiteEnv-v0` — HTML mode, requires ChromeDriver

For the site env, place a `chromedriver` binary (matching your Chrome version) at `web_agent_site/envs/chromedriver`.

```sh
./run_web_agent_text_env.sh   # python -m run_envs.run_web_agent_text_env
./run_web_agent_site_env.sh   # python -m run_envs.run_web_agent_site_env
```

## Tests

```sh
pytest -v
```

Tests are under `tests/web-agent-site/` and `tests/transfer/`. CI runs `pytest -v` on push/PR to `master` (see `.github/workflows/pytest.yml`). The `conftest.py` at root is empty — no shared fixtures.

## Key Directories

| Path | Purpose |
|---|---|
| `web_agent_site/app.py` | Flask app entrypoint |
| `web_agent_site/engine/` | Product loading, search, reward, goal logic |
| `web_agent_site/envs/` | Gym env definitions (`WebAgentTextEnv`, `WebAgentSiteEnv`) |
| `web_agent_site/utils.py` | Data file paths (edit here to switch dataset size) |
| `search_engine/` | Lucene index builder; must be run after data download |
| `baseline_models/` | IL/RL agent training code (see its own README) |
| `transfer/` | Sim-to-real transfer code (see its own README) |
| `data/` | Downloaded data files (not in git) |
| `user_session_logs/` | Per-session trajectory `.jsonl` files written at runtime |
