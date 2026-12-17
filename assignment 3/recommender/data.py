"""Load the public snapshot and normalize rating and watchlist records."""

import ast
import hashlib
import json
import re
import shutil
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
import pandas as pd

PRIVATE_ROOT = Path.home() / ".cache" / "mal-anime-recommender" / "kaggle"
DEFAULT_DATASET = PRIVATE_ROOT / "myanimelist.zip"
JIKAN_EDGE = "https://jikan.lucashdo.com"
REVIEW_DIMENSIONS = ("Overall", "Story", "Animation", "Sound", "Character", "Enjoyment")


CSV_SCHEMAS = {
    "animes.csv": {"uid", "title", "score", "popularity"},
    "profiles.csv": {"profile", "favorites_anime"},
    "reviews.csv": {"uid", "profile", "anime_uid", "text", "score", "scores"},
}


def download_dataset(path):
    """Publish the cache file only after checking the archive's CSV names."""
    url = "https://www.kaggle.com/api/v1/datasets/download/marlesson/myanimelist-dataset-animes-profiles-reviews"
    request = Request(url, headers={"User-Agent": "mal-anime-recommender/1.0"})
    path.parent.mkdir(parents=True, exist_ok=True)
    print("Downloading the Kaggle archive to", path)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        temporary_path = Path(temp.name)
        try:
            with urlopen(request, timeout=60) as response:
                shutil.copyfileobj(response, temp)
            temp.flush()
            with ZipFile(temporary_path) as archive:
                missing = CSV_SCHEMAS.keys() - set(archive.namelist())
                if missing:
                    raise ValueError(f"Missing files in the Kaggle download: {sorted(missing)}")
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)


def read_table(stream, filename, required):
    # Preserve literal IDs, user handles and strings such as "NaN".
    table = pd.read_csv(stream, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    if missing := required - set(table.columns):
        raise ValueError(f"{filename} is missing columns: {sorted(missing)}")
    return table


def read_kaggle(path):
    """Read the same CSV schemas from a ZIP or an extracted directory."""
    path = path.expanduser()
    if path == DEFAULT_DATASET and not path.exists():
        download_dataset(path)

    tables = {}
    for filename, required in CSV_SCHEMAS.items():
        if path.is_dir():
            tables[filename] = read_table(path / filename, filename, required)
        else:
            with ZipFile(path) as archive, archive.open(filename) as stream:
                tables[filename] = read_table(stream, filename, required)
    return tuple(tables[filename] for filename in CSV_SCHEMAS)


def normalized(text):
    """Canonicalize Unicode, case, and whitespace before comparing labels."""
    return " ".join(unicodedata.normalize("NFKC", str(text)).casefold().split())


def digest(text):
    """Return a stable hash for reproducible per-viewer holdouts."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def literal(value, kind):
    """Decode a Python literal stored in a CSV cell, or return an empty container."""
    try:
        parsed = ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return kind()
    return parsed if isinstance(parsed, kind) else kind()


def score_on_scale(value):
    """Keep valid rating values and treat zero and missing scores as unrated."""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if 1 <= value <= 10 else None


def numeric_ids(values):
    # Nullable integers preserve missing IDs while keeping valid join keys exact.
    numbers = pd.to_numeric(values, errors="coerce")
    return numbers.where(numbers.gt(0) & numbers.mod(1).eq(0)).astype("Int64")


def viewer_key(username):
    """Use the same canonical account key for reviews, profiles, and the demo."""
    return normalized(username)


def review_score_vector(raw_scores, fallback_overall):
    # Only Overall has a scalar fallback in the snapshot. Missing aspects stay missing.
    scores = {normalized(key): value for key, value in literal(raw_scores, dict).items()}
    result = [score_on_scale(scores.get(name.casefold())) for name in REVIEW_DIMENSIONS]
    if result[0] is None:
        result[0] = score_on_scale(fallback_overall)
    return result


SEQUEL_SUFFIX = re.compile(
    r"(?:\s*[:–-]\s*|\s+)(?:(?:season|part|cour)\s+[1-9]\d*|"
    r"[1-9]\d*(?:st|nd|rd|th)\s+season)$"
)


def franchise_ids(catalog):
    """Assign each title the smallest MAL ID in its inferred franchise."""
    # The snapshot has no relations graph. Group exact titles and explicit sequel suffixes.
    bases = catalog["title"].map(lambda title: SEQUEL_SUFFIX.sub("", normalized(title)))
    groups = catalog.assign(base=bases).groupby("base")["mal_id"].transform("min")
    return groups.astype(int)


def profile_favorites(profiles):
    """Combine favorites across rows that resolve to the same reviewer key."""
    favorites_by_viewer = {}
    for profile, raw in profiles[["profile", "favorites_anime"]].itertuples(index=False, name=None):
        key = viewer_key(profile)
        if not key:
            continue
        favorites = {int(value) for value in literal(raw, list)
                     if re.fullmatch(r"[1-9][0-9]*", str(value))}
        favorites_by_viewer.setdefault(key, set()).update(favorites)
    return favorites_by_viewer


def list_values(row):
    """Unify watch status across API, XML, and CSV records."""
    mal_id = int(row["malId"])
    score = score_on_scale(row.get("score"))
    if score is not None and not score.is_integer():
        score = None
    status = normalized(row.get("status") or "").replace("_", " ").replace("-", " ")
    status = {"1": "watching", "2": "completed", "3": "on hold", "4": "dropped",
              "6": "plan to watch", "plantowatch": "plan to watch", "onhold": "on hold"}.get(status, status)
    try:
        progressed = float(row.get("progress") or 0) > 0
    except (TypeError, ValueError):
        progressed = False
    # A score or positive progress also excludes a title from unstarted recommendations.
    started = status in {"watching", "completed", "on hold", "dropped"} or progressed or score is not None
    return mal_id, score, started


def fetch_personal_list(username):
    """Read every public list page, rejecting an inconsistent or incomplete result."""
    path = f"{JIKAN_EDGE}/v1/users/{quote(username, safe='')}/animelist"
    rows, seen = [], set()
    page, total = 1, None
    while True:
        params = urlencode({"page": page, "limit": 300})
        request = Request(f"{path}?{params}", headers={
            "Accept": "application/json", "User-Agent": "mal-anime-recommender/1.0",
        })
        try:
            with urlopen(request, timeout=45) as response:
                payload = json.load(response)
        except HTTPError as error:
            raise RuntimeError(f"Jikan Edge returned HTTP {error.code} for the personal anime list.") from error
        except URLError as error:
            raise RuntimeError(f"Jikan Edge could not fetch the personal anime list: {error.reason}") from error

        # The list can change between requests. Check the page, total, and ID uniqueness.
        entries = payload["data"]
        pagination = payload["meta"]["pagination"]
        if pagination["page"] != page or pagination["count"] != len(entries):
            raise ValueError(f"Jikan Edge returned inconsistent pagination for page {page}.")
        if not isinstance(pagination["total"], int) or (total is not None and pagination["total"] != total):
            raise ValueError("The Jikan Edge list total changed during pagination. Fetch it again.")
        total = pagination["total"]
        for entry in entries:
            mal_id = entry["malId"]
            if not isinstance(mal_id, int) or mal_id < 1 or mal_id in seen:
                raise ValueError(f"Jikan Edge returned an invalid or repeated anime ID on page {page}.")
            seen.add(mal_id)
            rows.append({field: entry.get(field) for field in ("malId", "score", "status", "progress")})
        if not pagination["hasNextPage"]:
            if len(rows) != total:
                raise ValueError(f"Jikan Edge returned {len(rows)} of {total} anime list entries.")
            return rows
        if not entries or len(rows) >= total:
            raise ValueError(f"Jikan Edge returned an invalid next page after page {page}.")
        page += 1


def watchlist_history(rows, catalog_ids):
    # Track pre-join ratings for coverage, and retain catalog IDs for fitting and filtering.
    ratings, started, all_rated = {}, set(), set()
    for row in rows:
        mal_id, score, watched = list_values(row)
        if watched and score is not None:
            all_rated.add(mal_id)
        if mal_id in catalog_ids and watched:
            started.add(mal_id)
            if score is not None:
                ratings[mal_id] = score
    return ratings, started, len(all_rated)


def import_watchlist(path, catalog_ids):
    """Map MAL exports and simple CSV files into the same fields as the API."""
    if path.name.lower().endswith((".xml", ".xml.gz")):
        if path.name.lower().endswith(".gz"):
            import gzip
            with gzip.open(path, "rb") as stream:
                tree = ElementTree.parse(stream)
        else:
            tree = ElementTree.parse(path)
        rows = [
            {"malId": node.findtext("series_animedb_id"),
             "score": node.findtext("my_score"), "status": node.findtext("my_status"),
             "progress": node.findtext("my_watched_episodes")}
            for node in tree.findall(".//anime")
        ]
    else:
        from csv import DictReader
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = DictReader(stream)
            if "mal_id" not in (reader.fieldnames or []):
                raise ValueError("The CSV must have a mal_id column.")
            rows = [{"malId": row["mal_id"], **row} for row in reader]
    return watchlist_history(rows, catalog_ids)


@dataclass
class Dataset:
    """Catalog and cleaned reviews plus disjoint public and personal histories."""

    catalog: pd.DataFrame
    reviews: pd.DataFrame
    favorites: dict
    public: dict
    personal: dict
    started: set
    personal_key: str
    personal_source: str
    summary: dict
    coverage: pd.DataFrame


def prepare_dataset(animes, profiles, raw_reviews, username, imported=None, *, personal_entries=None):
    """Join reviewed titles and reserve the demo account from the public histories."""
    # Resolve duplicate catalog IDs in popularity order and keep a stable row order
    # for the feature matrices and candidate indices built later.
    catalog = animes.rename(columns={"uid": "mal_id", "score": "community_score",
                                     "popularity": "popularity_rank"}).copy()
    catalog["mal_id"] = numeric_ids(catalog["mal_id"])
    catalog["community_score"] = catalog["community_score"].map(score_on_scale)
    catalog["popularity_rank"] = numeric_ids(catalog["popularity_rank"])
    catalog["title"] = catalog["title"].str.strip()
    catalog["synopsis"] = catalog.get("synopsis", "")
    catalog = (catalog.loc[catalog["mal_id"].notna() & catalog["title"].ne("")]
               .sort_values(["popularity_rank", "mal_id"], kind="stable")
               .drop_duplicates("mal_id").reset_index(drop=True))
    catalog["franchise"] = franchise_ids(catalog)
    catalog_ids = set(catalog["mal_id"])

    reviews = raw_reviews.rename(columns={"uid": "review_id", "anime_uid": "mal_id",
                                         "profile": "author"}).copy()
    reviews["review_id"] = numeric_ids(reviews["review_id"])
    reviews["mal_id"] = numeric_ids(reviews["mal_id"])
    reviews["author"] = reviews["author"].map(viewer_key)
    reviews = reviews.loc[reviews["author"].ne("") & reviews["mal_id"].notna()]
    valid_identity_rows = len(reviews)
    identified = reviews["review_id"].notna()
    duplicate_ids = identified & reviews["review_id"].duplicated()
    reviews = reviews.loc[~duplicate_ids].sort_values("review_id", kind="stable", na_position="first")
    # Keep the final row in review-ID order if somebody reviewed a title twice.
    reviews = reviews.drop_duplicates(["author", "mal_id"], keep="last").reset_index(drop=True)
    duplicate_pairs = valid_identity_rows - int(duplicate_ids.sum()) - len(reviews)
    vectors = [review_score_vector(scores, overall)
               for scores, overall in zip(reviews["scores"], reviews["score"])]
    reviews[list(REVIEW_DIMENSIONS)] = pd.DataFrame(vectors, columns=REVIEW_DIMENSIONS, dtype=float)
    reviews = reviews.drop(columns=["scores", "score"])

    personal_key = viewer_key(username)
    favorites = profile_favorites(profiles)
    # Count rated reviews before joining so coverage includes titles missing from the catalog.
    rated_reviews = reviews.loc[reviews["Overall"].notna()]
    available_counts = rated_reviews.groupby("author").size()
    matched = reviews["mal_id"].isin(catalog_ids)
    reviews = reviews.loc[matched].copy()
    history = {
        key: dict(zip(group["mal_id"], group["Overall"]))
        for key, group in reviews.loc[reviews["Overall"].notna()].groupby("author", sort=False)
    }
    personal = history.pop(personal_key, {})
    started = set(reviews.loc[reviews["author"].eq(personal_key), "mal_id"])
    started.update(favorites.get(personal_key, ()))
    personal_total = int(available_counts.get(personal_key, 0))
    personal_source = "Kaggle reviews" if personal else "No personal ratings"
    # A watchlist replaces the fitted ratings and adds to the existing exclusion set.
    if imported is not None:
        personal, imported_started, personal_total = import_watchlist(Path(imported).expanduser(), catalog_ids)
        started.update(imported_started)
        personal_source = "Imported MAL list"
    elif personal_entries is not None:
        personal, list_started, personal_total = watchlist_history(personal_entries, catalog_ids)
        started.update(list_started)
        personal_source = "Jikan Edge anime list"

    coverage = pd.DataFrame(
        [("Public reviewers", len(ratings), available_counts[key]) for key, ratings in history.items()]
        + [(personal_source, len(personal), personal_total)],
        columns=["source", "retained", "rated"],
    )
    coverage["coverage"] = coverage["retained"].div(coverage["rated"].replace(0, np.nan))
    summary = {
        "Anime CSV rows": len(animes),
        "Unique catalog titles": len(catalog),
        "Titles with a community score": int(catalog["community_score"].notna().sum()),
        "Profile CSV rows": len(profiles),
        "Unique profiles": len(favorites),
        "Profiles with favorite titles": sum(map(bool, favorites.values())),
        "Review CSV rows": len(raw_reviews),
        "Reviews missing author or anime ID": len(raw_reviews) - valid_identity_rows,
        "Duplicate review IDs removed": int(duplicate_ids.sum()),
        "Extra reviews for the same author and title removed": duplicate_pairs,
        "Unique reviews without a catalog title": int((~matched).sum()),
        "Unique reviews matched to the catalog": len(reviews),
        "Titles with a matched review": reviews["mal_id"].nunique(),
        "Public reviewer histories": len(history),
        "Public Overall ratings": sum(map(len, history.values())),
        "Personal rating source": personal_source,
        "Personal public list entries fetched": len(personal_entries) if personal_entries is not None else None,
        "Personal ratings before catalog join": personal_total,
        "Personal Overall or watchlist ratings in catalog": len(personal),
    }
    return Dataset(catalog, reviews, favorites, history, personal, started, personal_key,
                   personal_source, summary, coverage)



def load_dataset(path, username, *, imported=None, fetch_list=True):
    """Choose the demo list source, then load the three public CSVs."""
    # A local import takes precedence and bypasses the live endpoint.
    personal_entries = fetch_personal_list(username) if fetch_list and imported is None else None
    return prepare_dataset(
        *read_kaggle(path), username, imported, personal_entries=personal_entries,
    )
