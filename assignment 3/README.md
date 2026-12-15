# Personalized Anime Recommendations from Reviews

The [report](report/main.pdf) explains the ranking equations and public test results. The [executed notebook](anime-recommender.ipynb) runs the experiment and shows how the model ranked anime from a personal MyAnimeList (MAL) history.

## Run the notebook

From this folder, use Python 3.13 and run all cells.

```bash
python -m pip install -r requirements.txt jupyterlab
python -m jupyter lab anime-recommender.ipynb
```

The notebook downloads the Kaggle archive to a cache on the first run. Set `DATASET_PATH` to use a local ZIP or a directory containing `animes.csv`, `profiles.csv`, and `reviews.csv`. Set `MAL_USERNAME` to fetch another public list, or use `IMPORTED_LIST` for an XML, XML.GZ, or CSV watchlist. A CSV takes `mal_id` and optional `score`, `status`, and `progress` fields. Set `FETCH_PERSONAL_LIST = False` to use the account's Kaggle reviews when available. Changes to a live watchlist can change the demo recommendations.

The synopsis encoder comparison downloads a pinned MiniLM model and caches the embeddings for subsequent runs.

## Code map

| File | What it does |
| --- | --- |
| [data.py](recommender/data.py) | Reads the snapshot and watchlists, parses scores, and joins records |
| [features.py](recommender/features.py) | Cleans text and builds aligned score and text features |
| [ranking.py](recommender/ranking.py) | Fits viewer preferences, matches peers, and blends the signals |
| [evaluation.py](recommender/evaluation.py) | Builds the splits, tunes settings, and measures NDCG@10 |
| [comparisons.py](recommender/comparisons.py) | Runs the metadata baseline, peer and prose comparisons, and synopsis encoder comparison |
| [demo.py](recommender/demo.py) | Applies stated preferences and explains each recommendation |

## Build the report

The last notebook cell writes [results.json](report/results.json). After rerunning it, rebuild the figures and LaTeX values.

```bash
python make_figures.py
cd report
tectonic main.tex
```

For Overleaf, upload the contents of `report/` with `main.tex` at the project root and choose pdfLaTeX.
