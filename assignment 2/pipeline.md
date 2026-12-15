# Assignment 2 — Personalized anime recommendations

Anime reviews contribute reviewer histories, six separate measures of title quality, and prose for discovering shared text features. The notebook compares these signals on held-out reviewers and recommends anime for a viewer using a MAL list, stated preferences, or both.

```mermaid
flowchart TB
    snapshot["MAL anime, profiles, and reviews"] --> cleaned["Join records and clean scores and text"]
    cleaned --> split["Split by reviewer account"]
    split --> train["Training: build shared features and peer pool"]
    split --> validation["Validation: select settings and blend weights"]
    split --> publicTest["Public test: hold out title groups"]
    train --> validation
    train --> fixed["Fixed model settings and shared features"]
    validation --> fixed
    publicTest --> visible["Visible ratings"]
    publicTest --> hidden["Hidden ratings"]
    fixed --> ranking["Rank held-out titles with score, text, and peer fit"]
    visible --> ranking
    ranking --> metric["Measure NDCG@10"]
    hidden -.-> metric
    community["Community-score benchmark ranking"] -.-> metric
```

## Reused from Assignment 1

Keep a constant baseline, ridge regression with an L2 penalty, and grouped title holdouts. The Assignment 1-style public comparator uses binary genre labels, release year, and log episode count. Assignment 1 predicted absolute ratings for one viewer. This comparator is refit to predict relative preference on the same public splits as the other rankers.

## New in Assignment 2

Use review scores, review and synopsis text, and profiles of similar reviewers to rank titles. Compare frozen MiniLM against lexical TF-IDF/SVD on the same first 64 words of each cleaned synopsis, reduced to 32 features with identical coverage for the two encoders. Both fits use the same ridge procedure. The tied mean baseline quantifies performance without any title-specific ordering.

## 1. Prepare the data

Use Marlesson’s MyAnimeList snapshot. The notebook downloads the ZIP to a cache outside the project and accepts the ZIP or three extracted CSVs locally. [Kaggle dataset](https://www.kaggle.com/datasets/marlesson/myanimelist-dataset-animes-profiles-reviews) · [Crawler](https://github.com/marlesson/scrapy_myanimelist)

| File | Use |
| --- | --- |
| `animes.csv` | Keep unique titles with valid MAL IDs. Retain synopses and published community scores. Break recommendation ties by MAL ID. |
| `profiles.csv` | Merge favorite sets by case-insensitive username. Use training-side favorite counts in the benchmark and exclude the target viewer’s known favorites from recommendations. |
| `reviews.csv` | Join on anime ID. Deduplicate review IDs and keep one review per viewer and anime. Parse each score on the 1–10 scale. Use the standalone score when a review lacks a valid Overall value. Retain cleaned prose for text modeling. |

The personal source can be a public Jikan Edge anime list, a local MAL XML/XML.GZ export or CSV, or the selected reviewer’s Kaggle history. The personal list provides watch status and progress. [Jikan Edge route reference](https://github.com/LucasHenriqueDiniz/jikan-edge/blob/main/docs/routes.md)

## 2. Learn shared text features

Strip the scraped score header and footer, HTML markup, numerical rating strings, and synopsis source credits. Filter common stop words, site vocabulary, and generic release-format terms. Pool the remaining review text by anime, and compute TF-IDF for the review document and synopsis separately. Each source has unit length when present. Combine the sources with equal weight and use the available source when the other has no usable terms. Fit a truncated SVD to learn up to 32 shared components. All available titles use the same vocabulary and projection. The notebook shows the words with the highest loadings in each direction and reports coverage by source.

Fit a synopsis-only model for the ablation. Terms and components come from the catalog and the eligible reviews. Some components reflect writing style or common review language as well as story content.

## 3. Build viewer profiles and find similar reviewers

Convert Overall ratings to smoothed within-viewer percentiles and center them on the viewer’s mean. An anime rated above the viewer’s average pulls their taste profile toward its text coordinates. A below-average rating pulls it away. A user-supplied theme description can contribute to the profile through the same text projection, including before a user has rated any anime.

Compare viewers by positive cosine similarity between taste profiles and reduce the weight of short peer histories. Supplement those matches with positive rating agreement on shared titles, with overlap shrinkage. The peer score for a candidate uses the matched reviewers’ centered ratings for that title and shrinks the result when there is little support.

## 4. Personalize the review scores

Keep individual training-review means and evidence counts for **Overall, Story, Animation, Sound, Character, and Enjoyment**. Standardize each mean across titles with data in that dimension. Fit the personalized model on the viewer’s visible ratings using the six review dimensions and shared text features. The numeric benchmark also uses the number of profiles favoriting each title. Each viewer gets signed score coefficients. A positive coefficient means the title’s predicted fit increases as that review score rises with the other inputs held fixed.

Viewers can also set `ASPECT_WEIGHTS`, such as `{"Story": 3, "Character": 2, "Sound": 1}`. The notebook takes the weighted average over the dimensions available for each title and reports the share of requested weight backed by ratings. The score stays on the 1–10 scale. The effect on ranking decreases when a title lacks evidence for some requested dimensions.

## 5. Train the personalized ranking weights

Learn one coefficient per review dimension and text component by backpropagating squared prediction error and an L2 penalty through a linear model. Sum the contributions within each feature group. Tune the penalty and visible history requirement on the validation reviewers. Fit separate nonnegative weights for the **Review scores**, **Text features**, and **Similar reviewers** signals using pairwise logistic loss on the validation viewers' held-out preferences. Scale the signals using the validation predictions and bound each contribution by its assigned weight. The notebook shows the learned blend and each signal’s contribution by title.

Use `RANK_WEIGHTS` to override the learned blend. An omitted or zero-weight signal is disabled. When set, `ASPECT_WEIGHTS` replaces the learned score fit with a weighted review score and `PREFERENCE_TEXT` can replace the learned text fit with a direct theme match. The personalized ranking excludes the published community score and aggregate favorite count. It requires at least one enabled signal with evidence. The community score is tracked in the evaluation as a benchmark.

Exclude known favorites, previously reviewed or rated anime, started list entries, and titles with positive progress. Unstarted Plan to Watch entries remain eligible.

## 6. Compare the signals on held-out ratings

Assign reviewers to three disjoint groups by account. Use training for shared features and the peer pool, validation for model and weight selection, and the public test set for final evaluation. Group exact normalized titles and explicit season, part, or cour suffixes when holding out ratings within each evaluation history. Use the remaining visible ratings only for that viewer's profile. The MAL community score is a published snapshot and may include ratings used in the evaluation.

Tune on mean NDCG@10 with held-out smoothed percentiles as linear gains. Treat ties by averaging their possible orderings and give each eligible reviewer equal weight. Report results for the public test group. Use the selected MAL list only in the separate recommendation demo.

| Comparison | What it measures |
| --- | --- |
| MAL score and rating peers | Ranking using published scores or shared rating histories |
| Add numeric review features | Additional effect of review dimensions and favorites |
| Add synopsis features | Additional effect of text describing the anime |
| Use reviews and synopses | Effect of adding review prose to the synopsis-based representation |
| Add taste-profile peers | Effect of matching viewers using the learned text space with the same ridge settings and blend weights |
| Personalized only | Ranking from learned score and text features plus similar-reviewer ratings, with a gradient-fitted blend |

Report candidate coverage and paired NDCG changes alongside the aggregate metrics. The evaluation describes rankings within each reviewer’s held-out rated titles. A reviewer’s interest in other titles remains unknown.

## Equations for the personalized ranker

For viewer $u$, title $t$ has centered relative preference $a_{ut}$ from the viewer's smoothed rating percentile. Let $x_t$ contain the six standardized review-score means and 32 text coordinates, $b_u$ be the fitted offset, and $\beta_u$ contain the viewer's feature weights. For the $m$ visible titles in $U_u$ with usable features, the gradient fit minimizes squared error with regularization strength $\lambda$.

$$
L_u=\frac{1}{2m}\left[\sum_{t\in U_u}\left(b_u+x_t^\top\beta_u-a_{ut}\right)^2+\lambda\lVert\beta_u\rVert_2^2\right].
$$

For the final rank, $f_{utk}$ is the output of signal $k$ for viewer $u$ and title $t$. The three signals are review-score fit, text fit, and similar-reviewer ratings. The scale $\sigma_k$ is estimated on validation predictions, and $w_k$ is the nonnegative fitted blend share. The hyperbolic tangent bounds each signal's contribution.

$$
S_{ut}=\sum_{k=1}^{3}w_k\tanh(f_{utk}/\sigma_k),\qquad \sum_{k=1}^{3}w_k=1.
$$

The paired comparison keeps the viewer and held-out titles fixed. A positive difference means the proposed condition ordered that viewer's held-out titles better than the reference under NDCG@10.

$$
\Delta_u=\operatorname{NDCG@10}_u^{\mathrm{proposed}}-\operatorname{NDCG@10}_u^{\mathrm{reference}}.
$$
