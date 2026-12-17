"""Fit viewer preferences, score peer evidence, and blend the three signals."""

import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import expit, softmax

from .data import REVIEW_DIMENSIONS

PRIOR_STRENGTH = 5
RANKING_SIGNALS = ("Review scores", "Text features", "Similar reviewers")


def percentile(raw, visible):
    """Estimate a viewer-specific percentile with midranks and a fixed prior."""
    # r is the queried rating. visible contains the ratings of titles in H_u.
    visible = np.sort(np.asarray(list(visible), dtype=float))
    r = np.asarray(raw, dtype=float)
    B_u = np.searchsorted(visible, r, side="left")  # Visible ratings below r.
    E_u = np.searchsorted(visible, r, side="right") - B_u  # Ratings equal to r.
    # The prior pulls short histories toward a uniform 1–10 reference scale.
    alpha = PRIOR_STRENGTH  # Five ratings' worth of prior weight.
    return (B_u + 0.5 * E_u + alpha * (r - 0.5) / 10) / (len(visible) + alpha)


def centered_preferences(raw):
    p_u = percentile(raw, raw)
    # a_ut is the signed difference from the reference set's mean percentile.
    return p_u - p_u.mean() if len(p_u) else p_u


def fit_preference_weights(matrix, targets, penalty):
    """Fit every feature coefficient by backpropagating regularized squared error."""
    # matrix stacks x_t for the m_u usable visible titles in U_u. targets holds a_ut.
    m_u = len(targets)
    # Center the inputs and targets so the intercept stays outside the L2 penalty.
    mean_x = matrix.mean(axis=0)
    mean_y = targets.mean()
    x = matrix - mean_x
    y = targets - mean_y

    def loss_and_gradient(beta_u):
        # beta_u has one coefficient per column. The report writes penalty as lambda.
        residual = x @ beta_u - y
        L_u = (residual @ residual + penalty * (beta_u @ beta_u)) / (2 * m_u)
        gradient = (x.T @ residual + penalty * beta_u) / m_u
        return L_u, gradient

    fit = minimize(loss_and_gradient, np.zeros(matrix.shape[1]), jac=True, method="L-BFGS-B",
                   options={"ftol": 1e-12, "gtol": 1e-8})
    if not fit.success:
        raise RuntimeError(f"Feature-weight optimization failed: {fit.message}")
    beta_u = fit.x
    b_u = mean_y - mean_x @ beta_u  # Intercept, in centered percentile units.
    return beta_u, b_u


def normalize_profile(vector):
    """Return a unit vector, or zero when the history gives no direction."""
    norm = np.linalg.norm(vector)
    return vector / norm if norm > 1e-8 else np.zeros_like(vector)


def taste_profile(ratings, text, titles):
    """Represent above- and below-usual preferences in the title text space."""
    content_space = titles.text
    column_for = titles.column_for
    usable = [(column_for[mal_id], score) for mal_id, score in ratings.items()
              if content_space.available[column_for[mal_id]]]
    learned = np.zeros(content_space.coordinates.shape[1], dtype=np.float32)
    if len(usable) >= 2:
        columns, raw = zip(*usable)
        coordinates = content_space.coordinates[list(columns)]
        # Above-usual ratings pull the profile toward a title. Below-usual ratings push away.
        learned = normalize_profile(centered_preferences(raw).astype(np.float32) @ coordinates)
    stated = content_space.query(text)
    if stated.any():
        # Give a short history less influence when the viewer states a preference.
        strength = len(usable) / (len(usable) + 5)
        return normalize_profile(strength * learned + stated)
    return learned


def reviewer_profiles(pool, titles):
    """Precompute sparse preference-weighted text profiles for training reviewers."""
    content_space = titles.text
    column_for = titles.column_for
    rows, columns, values = [], [], []
    reliability = np.zeros(len(pool), dtype=np.float32)
    for row, ratings in enumerate(pool):
        usable = [(column_for[mal_id], score) for mal_id, score in ratings.items()
                  if content_space.available[column_for[mal_id]]]
        if len(usable) < 2:
            continue
        cols, raw = zip(*usable)
        centered = centered_preferences(raw)
        if not centered.any():
            continue
        rows.extend([row] * len(cols))
        columns.extend(cols)
        values.extend(centered)
        reliability[row] = len(cols) / (len(cols) + 5)
    # One matrix multiply pools all reviewer profiles. Keep the original peer row
    # IDs so retained text matches can index ratings in Neighbors.
    weights = sparse.csr_matrix((values, (rows, columns)),
                                shape=(len(pool), len(titles.title_ids)), dtype=np.float32)
    vectors = weights @ content_space.coordinates
    norms = np.linalg.norm(vectors, axis=1)
    np.divide(vectors, norms[:, None], out=vectors, where=norms[:, None] > 1e-8)
    vectors[norms <= 1e-8] = 0
    return np.flatnonzero(norms > 1e-8), vectors[norms > 1e-8], reliability[norms > 1e-8]


class Neighbors:
    """Sparse rating lookup and unit text profiles for the training reviewer pool."""

    def __init__(self, pool, titles):
        self.titles = titles
        column_for = titles.column_for
        row_ids, columns, values = [], [], []
        for row, ratings in enumerate(pool):
            row_ids.extend([row] * len(ratings))
            columns.extend(column_for[mal_id] for mal_id in ratings)
            values.extend(centered_preferences(list(ratings.values())))
        shape = (len(pool), len(titles.title_ids))
        self.values = sparse.csr_matrix((values, (row_ids, columns)), shape=shape)
        # An observed rating can have zero centered preference. Store presence separately
        # for Pearson overlap counts and the denominator of each peer prediction.
        self.present = sparse.csr_matrix(
            (np.ones(len(row_ids)), (row_ids, columns)), shape=shape
        )
        self.ratings_by_title = self.values.T.tocsr()
        self.presence_by_title = self.present.T.tocsr()
        self.profile_rows, self.profiles, self.profile_reliability = reviewer_profiles(pool, titles)

    def overlap(self, visible):
        """Find positive Pearson agreement over titles both viewers rated."""
        column_for = self.titles.column_for
        empty = (np.empty(0, dtype=int), np.empty(0), np.empty(0))
        if len(visible) < 2:
            return empty
        cols = [column_for[mal_id] for mal_id in visible]
        target = centered_preferences(list(visible.values()))
        start = self.presence_by_title.indptr
        shared_viewers = np.unique(np.concatenate([
            self.presence_by_title.indices[start[col]:start[col + 1]] for col in cols
        ]))
        if not len(shared_viewers):
            return empty
        # Compute shared-title means and variances without densifying the peer pool.
        rated = self.present[shared_viewers][:, cols]
        peer = self.values[shared_viewers][:, cols]
        n = np.asarray(rated.sum(axis=1)).ravel()
        safe_n = np.maximum(n, 1)
        sx, sy = rated @ target, np.asarray(peer.sum(axis=1)).ravel()
        vx = rated @ (target**2) - sx**2 / safe_n
        vy = np.asarray(peer.multiply(peer).sum(axis=1)).ravel() - sy**2 / safe_n
        cov = peer @ target - sx * sy / safe_n
        denominator = np.sqrt(np.maximum(vx, 0) * np.maximum(vy, 0))
        corr = np.divide(cov, denominator, out=np.zeros_like(cov),
                         where=(n >= 2) & (vx > 1e-14) & (vy > 1e-14))
        positive = corr > 0
        return shared_viewers[positive], n[positive], np.minimum(corr[positive], 1)

    def profile_matches(self, profile):
        """Find up to 100 positive cosine matches, discounted for short peer histories."""
        if not profile.any() or not self.profile_rows.size:
            return np.empty(0, dtype=int), np.empty(0)
        similarities = (self.profiles @ profile).clip(0, 1) * self.profile_reliability
        count = min(100, len(similarities))
        # Use the cutoff in place of a full sort and resolve cutoff ties by row order.
        cutoff = np.partition(similarities, -count)[-count]
        stronger = np.flatnonzero(similarities > cutoff)
        tied = np.flatnonzero(similarities == cutoff)[:count - len(stronger)]
        best = np.concatenate([stronger, tied])
        best = best[similarities[best] > 0]
        return self.profile_rows[best], similarities[best]

    def predict(self, overlap, matches, config, candidates):
        """Combine overlap and text matches into a shrunken preference per candidate."""
        viewers, n_uv, rho_uv = overlap  # Shared-title counts and positive Pearson correlations.
        min_overlap, s, gamma = config  # Overlap floor, overlap shrinkage, and prediction prior.
        eligible = n_uv >= min_overlap
        rows = viewers[eligible]
        counts = n_uv[eligible]
        o_uv = rho_uv[eligible] * counts / (counts + s)
        profile_rows, c_uv = matches  # Retained cosine matches weighted by history support.
        selected = np.union1d(rows, profile_rows)
        h_uv = np.zeros(len(selected))  # Combined weight o_uv + 0.5 * c_uv per matched peer.
        h_uv[np.searchsorted(selected, rows)] = o_uv
        h_uv[np.searchsorted(selected, profile_rows)] += 0.5 * c_uv
        # The presence matrix restricts the weight sum to V_ut for each title.
        evidence = self.presence_by_title[candidates][:, selected] @ h_uv
        # Stored ratings are a_vt, centered on each peer's full training history.
        weighted_preference = self.ratings_by_title[candidates][:, selected] @ h_uv
        # gamma pulls weakly supported predictions toward the neutral preference of zero.
        P_ut = weighted_preference / (gamma + evidence)
        return P_ut, evidence > 0


def review_fit(titles, visible, candidates, config):
    """Fit ridge on usable visible titles and predict only for supported candidates."""
    return fit_title_preferences(titles.matrix, titles.available, titles.column_for,
                                 visible, candidates, config)


def fit_title_preferences(matrix, available, column_for, visible, candidates, config):
    """Fit one viewer's relative preferences from an aligned title feature matrix."""
    penalty, min_history = config
    predictions = np.zeros(len(candidates))
    availability = np.zeros(len(candidates), dtype=bool)
    visible_columns = ((column_for[mal_id], score) for mal_id, score in visible.items())
    usable = [(column, score) for column, score in visible_columns if available[column]]
    if len(usable) < min_history:
        return predictions, availability, None
    cols, values = zip(*usable)
    # A flat usable history cannot identify which title features the viewer prefers.
    if len(set(values)) < 2:
        return predictions, availability, None
    # Fit rows in U_u. Compute a_ut against all visible ratings in H_u.
    reference = list(visible.values())
    a_ut = percentile(values, reference) - percentile(reference, reference).mean()
    beta_u, b_u = fit_preference_weights(matrix[list(cols)], a_ut, penalty)
    availability = available[candidates]
    predictions[availability] = matrix[candidates[availability]] @ beta_u + b_u
    return predictions, availability, beta_u


class Ranker:
    """Reusable shared title features and peer pool, with a separate fit per viewer."""

    def __init__(self, titles, training_histories):
        self.titles = titles
        self.neighbors = Neighbors(training_histories, titles)

    def terms(self, visible, candidates, review_config, peer_config, preference_text="",
              *, taste_matches=True):
        """Return raw signal values and support masks before scaling and blending."""
        titles = self.titles
        _, _, coefficients = review_fit(titles, visible, candidates, review_config)
        if coefficients is None:
            empty = (np.zeros(len(candidates)), np.zeros(len(candidates), dtype=bool))
            score, text = empty, empty
        else:
            # The intercept is shared across titles. Rank with feature contributions.
            width = len(REVIEW_DIMENSIONS)
            matrix = titles.matrix[candidates]
            score = (matrix[:, :width] @ coefficients[:width], titles.has_scores[candidates])
            text = (matrix[:, width:] @ coefficients[width:], titles.text.available[candidates])

        matches = np.empty(0, dtype=int), np.empty(0)
        if taste_matches:
            profile = taste_profile(visible, preference_text, titles)
            matches = self.neighbors.profile_matches(profile)
        peers = self.neighbors.predict(
            self.neighbors.overlap(visible), matches, peer_config, candidates,
        )
        return (score, text, peers), coefficients, len(matches[0])


def tuning_scales(terms_by_viewer):
    """Estimate the scale of each raw signal from supported validation pairs."""
    scales = []
    for entries in zip(*terms_by_viewer):
        values = np.concatenate([values[available] for values, available in entries])
        std = values.std() if len(values) else 0
        scales.append(float(std) if std > 1e-12 else 0.0)
    return tuple(scales)


def scaled_terms(terms, scales):
    # Unsupported values and degenerate scales contribute zero to the blend.
    return np.column_stack([
        np.where(available, values / scale, 0) if scale else np.zeros_like(values)
        for (values, available), scale in zip(terms, scales)
    ])


def validate_weights(weights, names):
    """Validate named inputs and normalize their relative magnitudes into shares."""
    if unknown := weights.keys() - set(names):
        raise ValueError(f"Unknown weight names: {', '.join(sorted(unknown))}")
    values = np.asarray([weights.get(name, 0) for name in names], dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Weights must be finite and nonnegative.")
    if values.any():
        # Divide by the largest value first so large finite weights can sum safely.
        values /= values.max()
        values /= values.sum()
    return values


def bounded_signals(terms, scales):
    """Saturate standardized signals to keep each contribution within its share."""
    return np.tanh(scaled_terms(terms, scales))


def weighted_signals(terms, scales, weights):
    """Bound each signal and redistribute weights if a whole candidate set lacks it."""
    active = np.asarray([scale > 0 and available.any()
                         for (_, available), scale in zip(terms, scales)])
    # weights contains w_k. w_tilde_uk redistributes those shares for this candidate list.
    w_tilde_uk = weights * active
    if w_tilde_uk.any():
        w_tilde_uk /= w_tilde_uk.sum()
    phi_utk = bounded_signals(terms, scales)  # Bounded title-by-signal values.
    contributions = phi_utk * w_tilde_uk
    # A title is supported when at least one positively weighted signal covers it.
    supported = np.column_stack([available for _, available in terms]) @ (w_tilde_uk > 0)
    return contributions, supported, w_tilde_uk


def learn_signal_weights(terms_by_viewer, cases, scales):
    """Fit softmax shares to validation pairs, giving each viewer equal total weight."""
    differences, example_weights = [], []
    for terms, case in zip(terms_by_viewer, cases):
        # Use strictly ordered relevance pairs. A viewer with many pairs still gets one vote.
        preferred, other = np.nonzero(case.relevance[:, None] > case.relevance[None, :])
        phi_utk = bounded_signals(terms, scales)
        differences.append(phi_utk[preferred] - phi_utk[other])
        Q_u = len(preferred)  # Number of ordered higher/lower relevance pairs for u.
        example_weights.extend([1 / Q_u] * Q_u)
    matrix = np.vstack(differences)
    weights = np.asarray(example_weights) / len(cases)  # len(cases) is the size of V.
    eta = 0.02  # Penalty on the squared softmax parameters.

    def loss_and_gradient(theta):
        # Softmax keeps blend shares nonnegative and summing to one during optimization.
        w_k = softmax(theta)
        delta_uij = matrix @ w_k  # One validation margin per ordered pair (i, j) for u.
        loss = weights @ np.logaddexp(0, -delta_uij) + eta * (theta @ theta) / 2
        gradient = matrix.T @ (-weights * expit(-delta_uij))
        return loss, w_k * (gradient - w_k @ gradient) + eta * theta

    fit = minimize(loss_and_gradient, np.zeros(len(RANKING_SIGNALS)), jac=True, method="L-BFGS-B",
                   options={"gtol": 1e-8})
    if not fit.success:
        raise RuntimeError(f"Ranking-weight optimization failed: {fit.message}")
    return softmax(fit.x)
