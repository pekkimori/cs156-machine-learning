# Assignment 2 — Do anime reviews improve personalized recommendations?

This project tests whether review scores, review prose, and synopsis text can personalize anime rankings. The final ranker uses review-score fit, learned text features, and similar reviewers. The evaluation includes MAL's published score as a benchmark on a separate public test set.

## Files

| File | Contents |
| --- | --- |
| [anime-recommender.ipynb](anime-recommender.ipynb) | Executed notebook with data preparation, models, recommendations, and held-out comparisons |
| [pipeline.md](pipeline.md) | Data sources, methods, and evaluation protocol |
| [report/main.tex](report/main.tex) | Research report source for Overleaf |
| [report/results.json](report/results.json) | Aggregate values exported from the notebook |
| [comparison_features.py](comparison_features.py) | Public metadata features and cached MiniLM embeddings |
| [make_figures.py](make_figures.py) | Rebuilds the report figures and LaTeX result rows from those values |

## Relationship to Assignment 1

This assignment reuses a constant baseline, ridge regression, and grouped title holdouts. A public-catalog version of the Assignment 1 metadata model uses genre indicators, release year, and episode count. It is re-fit on the same public split as the other rankers. The raw-text comparison gives lexical TF-IDF/SVD and frozen MiniLM the same truncated synopses and feature count. The final review-based model combines reviewer profiles, review scores, and text.

## Evaluation splits

| Split | Assigned reviewers | Evaluated reviewers | Purpose |
| --- | ---: | ---: | --- |
| Training | 43,550 | — | Build shared features and the peer pool |
| Validation | 2,167 | 1,782 | Choose model settings and learn ranking weights |
| Public test | 2,167 | 1,765 | Score the fixed models on 5,306 held-out ratings |

The three public groups are disjoint by reviewer account. For each validation and test viewer, the model uses a visible portion of that viewer's history to form a profile. Other ratings for that viewer supply the benchmark labels. The personal MAL list is a separate demo.

## Run the experiment

From this directory, install the dependencies in a Python 3.13 environment and run all notebook cells. The saved outputs use the package versions in [requirements.txt](requirements.txt).

```bash
python -m pip install -r requirements.txt jupyterlab
python -m jupyter lab anime-recommender.ipynb
```

The notebook downloads the public Kaggle ZIP to a cache outside the repository. Set `DATASET_PATH` to the ZIP or to a directory with the three extracted CSVs to run from a local copy. The supplied personal run uses a public MAL anime list via Jikan Edge. Set `MAL_USERNAME` for a different public list, supply a local MAL export via `IMPORTED_LIST`, or turn off `FETCH_PERSONAL_LIST` to use the matching Kaggle reviewer history if available. The first MiniLM run downloads a pinned pretrained model and caches the synopsis embeddings locally. Live list changes can change the recommendation demo. Its MAL list ratings are outside the benchmark.

In **Recommendation demo with a personal MAL list**, `RANK_WEIGHTS` changes the relative influence of the three ranking signals. `ASPECT_WEIGHTS` and `PREFERENCE_TEXT` provide direct user preferences. The saved evaluation uses the learned weights with both stated preference inputs blank.

## Build the report

The notebook's final cell exports the performance scores, fitted weights, and paired bootstrap summaries to `report/results.json`. The repository includes the generated figures and LaTeX inputs. After a new run, regenerate them from this directory.

```bash
python make_figures.py
```

For Overleaf, upload `report/main.tex`, `report/result-values.tex`, `report/results-table.tex`, and the `report/figures/` directory, with `main.tex` at the project root. Compile with pdfLaTeX.
