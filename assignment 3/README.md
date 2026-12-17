# Personalized Anime Recommendations from Reviews

The [report](report/main.pdf) explains the ranking equations and public test results. [run_experiment.py](run_experiment.py) runs the benchmark, walks through one viewer's ranking, and recommends anime from a personal MyAnimeList (MAL) history.

## Run the experiment

From this folder, use Python 3.13.

```bash
python -m pip install -r requirements.txt
python run_experiment.py
```

The script downloads the Kaggle archive to a cache on the first run. Use `--dataset` with a local ZIP or a directory containing `animes.csv`, `profiles.csv`, and `reviews.csv`. Use `--username` to select a public MAL account and identify the demo viewer to exclude from the benchmark. Supply `--watchlist` with an XML, XML.GZ, or CSV export to use local ratings. A CSV takes `mal_id` and optional `score`, `status`, and `progress` fields. Use `--no-fetch` to fall back to the account's Kaggle reviews when running without a local watchlist.

The public encoder benchmark compares TF-IDF/SVD, LDA, and a frozen, pinned MiniLM on complete cleaned synopses and pooled training-review prose. All three use the same covered titles, feature width, and held-out ranking cases. MiniLM embeds consecutive token windows and uses every window to form the title vector. Each available source gets equal weight. The first full run downloads the model and encodes the catalog. Each completed batch is cached for subsequent runs.

Catalog genre tags, airing years, and episode counts are inputs to the catalog-metadata ridge baseline. The personalized ranker uses synopsis and review text, reviewer scores, and similar reviewers' ratings. The published MAL score supplies a reference ranking and the community percentile scale in the taste analysis.

The script prints the evaluation tables, ranking walkthrough, and personal recommendations in the terminal. Edit `PREFERENCE_TEXT`, `ASPECT_WEIGHTS`, `RANK_WEIGHTS`, and `TOP_K` in [run_experiment.py](run_experiment.py) to change the recommendation demo.

## Compare your preferences with MAL

```bash
python run_experiment.py --taste-only
python run_experiment.py --taste-only --watchlist '../assignment 1/data/animelist.xml'
```

The taste analysis also runs at the end of the full experiment. It converts your ratings and the Kaggle MAL scores to separate percentile scales over the same rated titles with usable text. Each title's preference gap is your percentile minus the MAL percentile. This uses every paired rating and accounts for how you use the rating scale.

Latent Dirichlet Allocation (LDA) infers genre-like themes from complete cleaned synopses and training-review prose. The model balances the total word-count weight of the two sources when fitting topics, then averages the inferred topic shares for each title's available sources. The demo shows how each topic's fitted share changes per ten-point increase in the preference gap. Title examples include their nearest rated neighbor by MiniLM cosine similarity.

The watchlist comparison fits ridge models to predict the continuous gap from either LDA or MiniLM. Both use the same held-out titles and estimate percentile scales from the training fold. The table reports mean absolute error alongside a training-mean reference.

## Code map

| File | What it does |
| --- | --- |
| [run_experiment.py](run_experiment.py) | Runs the benchmark, prints diagnostics and recommendations, and exports report data |
| [data.py](recommender/data.py) | Reads the snapshot and watchlists, parses scores, and joins records |
| [features.py](recommender/features.py) | Cleans text and builds aligned score and text features |
| [ranking.py](recommender/ranking.py) | Fits viewer preferences, matches peers, and blends the signals |
| [evaluation.py](recommender/evaluation.py) | Builds the splits, tunes settings, and measures NDCG@10 |
| [comparisons.py](recommender/comparisons.py) | Runs the metadata baseline, peer and prose comparisons, and full-text encoder comparison |
| [encoders.py](recommender/encoders.py) | Encodes complete synopsis and review text with MiniLM and caches source vectors |
| [demo.py](recommender/demo.py) | Applies stated preferences and explains each recommendation |
| [interpretability.py](recommender/interpretability.py) | Fits LDA topics and compares a viewer's favorites with highly rated titles |

## Build the report

The experiment writes [results.json](report/results.json) with the public benchmark and the watchlist topic comparison. Rebuild the figures and LaTeX values from that file.

```bash
python make_figures.py
cd report
tectonic main.tex
```

For Overleaf, upload the contents of `report/` with `main.tex` at the project root and choose pdfLaTeX.
