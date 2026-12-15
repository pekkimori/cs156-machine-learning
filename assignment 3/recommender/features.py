"""Represent each catalog title with six review means and a joint text vector."""

import re
from dataclasses import dataclass
from html import unescape
from itertools import chain

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.preprocessing import normalize

from .data import REVIEW_DIMENSIONS, normalized

SEED = 156


CRAWLED_SCORE_TABLE = re.compile(
    r"\A\s*(?:more pics\s*)?" +
    r"\s*".join(fr"{label}\s+[-+]?\d+(?:\.\d+)?\b" for label in REVIEW_DIMENSIONS),
    flags=re.IGNORECASE,
)
CRAWLED_FOOTER = re.compile(r"\n[ \t]*Helpful\s*\Z", re.IGNORECASE)
SCORE_STRINGS = re.compile(
    r"(?i)\b(?:10|[0-9])(?:\.\d+)?\s*(?:/\s*|out\s+of\s+)10\b"
    r"|\b(?:100|[0-9]{1,2})\s*/\s*100\b"
    r"|\b(?:overall|story|animation|sound|character|enjoyment|score|rating)\s*[:=]\s*(?:10|[0-9])(?:\.\d+)?\b"
)
MARKUP = re.compile(r"<(?:/?[a-zA-Z][^<>\n]*|!--[^<>\n]*--)>")

SYNOPSIS_CREDIT = re.compile(
    r"(?i)(?:\[|\()(?:source\s*:|written by\b|edited by\b)[^\]\)\n]*(?:\]|\))"
)
SYNOPSIS_PLACEHOLDER = re.compile(
    r"(?i)^(?:no synopsis\b|synopsis (?:has not been|not yet) added\b)"
)
# Filter scraped site vocabulary and generic review or release-format words.
TEXT_STOP_WORDS = sorted(ENGLISH_STOP_WORDS | {
    "anime", "anidb", "ann", "mal", "rewrite", "synopsis", "click", "update",
    "review", "reviewer", "reviewers", "overall", "series", "episode", "episodes",
    "special", "specials", "dvd", "blu", "ray", "recap", "aired", "bundled",
    "film", "films", "movie", "movies", "season", "seasons", "story", "stories",
    "character", "characters", "animation", "art", "plot", "source",
})


def plain_text(text):
    return MARKUP.sub(" ", unescape(text)).strip()


def synopsis_prose(text):
    prose = SYNOPSIS_CREDIT.sub(" ", plain_text(text)).strip()
    if normalized(prose) in {"", "nan", "none", "n/a"} or SYNOPSIS_PLACEHOLDER.match(prose):
        return ""
    return prose


def review_prose(text):
    prose = CRAWLED_FOOTER.sub("", CRAWLED_SCORE_TABLE.sub("", plain_text(text)))
    return SCORE_STRINGS.sub(" ", prose).strip()


class TextSpace:
    """Fit one vocabulary and SVD for catalog synopses and training-review prose."""

    def __init__(self, synopses, reviews=None, *, max_components=32):
        self.vectorizer = TfidfVectorizer(
            stop_words=TEXT_STOP_WORDS, token_pattern=r"(?u)\b[^\W\d_]{3,}\b",
            strip_accents="unicode", min_df=2, max_features=20_000,
            sublinear_tf=True, dtype=np.float32,
        )
        n_titles = len(synopses)
        documents = synopses if reviews is None else chain(synopses, reviews)
        try:
            # The vectorizer computes tau_dw from document counts and L2-normalizes each row.
            sources = self.vectorizer.fit_transform(documents).tocsr()
        except ValueError as error:
            if "empty vocabulary" not in str(error) and "no terms remain" not in str(error).lower():
                raise
            sources = sparse.csr_matrix((n_titles if reviews is None else 2 * n_titles, 0))
        synopsis_matrix = sources[:n_titles]
        self.has_synopsis = synopsis_matrix.getnnz(axis=1) > 0
        self.has_review = np.zeros(n_titles, dtype=bool)
        if reviews is not None:
            review_matrix = sources[n_titles:]
            self.has_review = review_matrix.getnnz(axis=1) > 0
            # TF-IDF gives each nonempty source unit norm before sources are combined.
            titles = normalize(synopsis_matrix + review_matrix) if sources.shape[1] else synopsis_matrix
        else:
            titles = synopsis_matrix
        self.available = self.has_synopsis | self.has_review
        self.svd = None
        self.coordinates = np.zeros((n_titles, 0), dtype=np.float32)
        k = min(max_components, int(self.available.sum()) - 1, titles.shape[1] - 1)
        if k > 0:
            self.svd = TruncatedSVD(n_components=k, random_state=SEED)
            self.coordinates = normalize(self.svd.fit_transform(titles))  # One z_t per title.
            self.available &= np.linalg.norm(self.coordinates, axis=1) > 0

    def query(self, text):
        if not text.strip() or self.svd is None:
            return np.zeros(self.coordinates.shape[1], dtype=np.float32)
        return normalize(self.svd.transform(self.vectorizer.transform([text])))[0]

    def describe_components(self):
        columns = ["Positive terms", "Negative terms"]
        if self.svd is None:
            return pd.DataFrame(columns=columns)
        vocabulary = self.vectorizer.get_feature_names_out()
        labels = []
        for component in self.svd.components_:
            order = np.argsort(component)
            positive = [vocabulary[i] for i in order[::-1][:6] if component[i] > 0]
            negative = [vocabulary[i] for i in order[:6] if component[i] < 0]
            labels.append([", ".join(positive), ", ".join(negative)])
        return pd.DataFrame(labels, columns=columns,
                            index=pd.RangeIndex(1, len(labels) + 1, name="Component"))



def standardize(frame):
    mu_q = frame.mean()  # Mean of the observed title means for each score aspect.
    s_q = frame.std(ddof=0).replace(0, 1)  # Population scale, with divisor 1 for constant aspects.
    return frame.sub(mu_q).div(s_q).fillna(0).to_numpy(dtype=float)


def text_features(space):
    centered = np.zeros_like(space.coordinates)
    if space.available.any():
        observed = space.coordinates[space.available]
        centered[space.available] = observed - observed.mean(axis=0)
    return centered



@dataclass
class TitleFeatures:
    title_ids: np.ndarray
    column_for: dict
    score_means: pd.DataFrame
    score_counts: pd.DataFrame
    text: TextSpace
    matrix: np.ndarray
    has_scores: np.ndarray
    available: np.ndarray


def build_title_features(catalog, training_reviews, *, review_text=True):
    """Align feature rows with catalog rows and keep source availability separate."""
    title_ids = catalog["mal_id"].to_numpy()
    column_for = {mal_id: column for column, mal_id in enumerate(title_ids)}
    synopses = catalog["synopsis"].map(synopsis_prose)
    review_documents = None
    if review_text:
        review_documents = (
            training_reviews.assign(prose=training_reviews["text"].map(review_prose))
            .groupby("mal_id")["prose"].agg(" ".join).reindex(title_ids, fill_value="")
        )
    text = TextSpace(synopses, review_documents)

    # Missing standardized scores contribute zero. Counts retain what was observed.
    groups = training_reviews.groupby("mal_id")[list(REVIEW_DIMENSIONS)]
    score_means = groups.mean().reindex(title_ids)
    score_counts = groups.count().reindex(title_ids, fill_value=0)
    has_scores = score_counts.gt(0).any(axis=1).to_numpy()
    matrix = np.column_stack([standardize(score_means), text_features(text)])
    return TitleFeatures(
        title_ids, column_for, score_means, score_counts, text, matrix,
        has_scores, has_scores | text.available,
    )
