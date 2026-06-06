"""
Synthetic bias injection for fairness benchmarking.

This module provides `generate_artificial_bias`, which augments a dataset with
synthetic rows that systematically flip the label of "typical" positive-class
members of chosen sensitive-attribute groups (e.g. gender, race) to the
negative class. The result is a dataset with a controllable, reproducible
amount of injected bias against those groups, useful for stress-testing
fairness metrics and mitigation techniques.
"""

from __future__ import annotations

from itertools import product as iter_product

import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde


def _robust_zscore(
    values: np.ndarray, 
    eps: float = 1e-8
) -> np.ndarray:
    """
    Normalize a 1D vector by its median and scaled median absolute deviation
    (MAD), i.e. a z-score built from robust (outlier-resistant) statistics
    rather than the mean and standard deviation.

    The MAD is scaled by 1.4826 so that, for normally distributed data, it is
    a consistent estimator of the standard deviation, making the result
    comparable to an ordinary z-score.
    """
    values = np.asarray(values, dtype=float)
    median = np.median(values)
    mad = np.median(np.abs(values - median))
    # Zero-variance guard: a near-constant vector (mad close to 0) carries no
    # information, so return zeros instead of dividing by a tiny epsilon (which
    # would amplify a meaningless gap into a huge spike).
    if 1.4826 * mad <= eps:
        return np.zeros_like(values)
    return (values - median) / (1.4826 * mad)


def _normalize_score(
    values: np.ndarray,
    eps: float = 1e-8,
) -> np.ndarray:
    """
    Normalize a 1D score vector via median/MAD (robust z-score) normalization.
    """
    values = np.asarray(values, dtype=float)

    if len(values) == 1:
        return np.zeros_like(values, dtype=float)

    return _robust_zscore(values, eps=eps)


def _categorical_log_frequency(
    group: pd.DataFrame,
    cat_cols: list[str],
    eps: float = 1e-12,
) -> np.ndarray:
    """
    For each row, compute the mean per-column log empirical probability of its
    categorical values (naive-Bayes style). Averaging per-column frequencies
    keeps each term well estimated even when the number of categorical columns
    is large relative to the sample size, giving a smooth typicality gradient.

    Example:
        If column education='Bachelors' occurs in 40/100 rows and job='Admin' in
        25/100, the row receives mean(log(0.40), log(0.25)).
    """
    if not cat_cols:
        return np.zeros(len(group), dtype=float)

    total = np.zeros(len(group), dtype=float)
    for col in cat_cols:
        freq = group[col].map(group[col].value_counts(normalize=True))
        total += np.log(freq.to_numpy(dtype=float) + eps)
    return total / len(cat_cols)


def _numerical_log_density(
    group: pd.DataFrame,
    num_cols: list[str],
) -> np.ndarray:
    """
    Compute KDE log-density for numerical features.

    Returns zero scores if there are no numerical features.
    """
    if not num_cols:
        return np.zeros(len(group), dtype=float)

    data = group[num_cols].to_numpy(dtype=float)

    if len(group) < 2:
        return np.zeros(len(group), dtype=float)

    kde = gaussian_kde(data.T)
    return kde.logpdf(data.T)


def generate_artificial_bias(
    df: pd.DataFrame,
    target_col: str,
    s: list[str],
    v: dict[str, list],
    k: int,
    t: float,
    *,
    positive_class: object = 1,
    negative_class: object = 0,
    jitter_scale: float = 0.05,
    band_frac: float = 0.05,
    lambda_cat: float = 1.0,
    random_state: int | None = None,
) -> pd.DataFrame:
    """
    Inject bias by relabelling synthetic copies of "typical" positive-class
    rows from targeted sensitive-attribute groups as negative.

    For each combination of sensitive-attribute values requested via `s`/`v`,
    positive-class rows belonging to that combination are ranked by a mixed
    numerical-categorical typicality score, and synthetic rows are bootstrapped
    from a narrow band around the rank selected by `t`. This ranks complete
    observed rows directly rather than separately sampling numerical values and
    categorical tuples, which keeps synthetic rows internally consistent.

    Mixed typicality score
    ----------------------
    For every positive-class row in a targeted sensitive group:

        score_i = norm(log p_num(x_i)) + lambda_cat * norm(log p_cat(z_i))

    where:

        x_i             = numerical features of row i
        z_i             = categorical values of row i
        log p_num(x_i)  = KDE log-density over numerical features
        log p_cat(z_i)  = mean per-column log-frequency of the categorical values
        norm(.)         = robust (median/MAD) normalization within the group

    Rows are then ranked by this mixed score, from least typical (lowest score)
    to most typical (highest score). The parameter `t` selects where in that
    ranking synthetic rows are sampled from:

        t = 0 -> sample from the least typical rows
        t = 1 -> sample from the most typical rows

    Synthetic-row construction
    --------------------------
    For each requested sample, a full row is bootstrapped (sampled with
    replacement) from the selected band of the ranking, then:

      1. Numerical columns are jittered with Gaussian noise scaled by
         `jitter_scale` times each column's standard deviation.
      2. The label (`target_col`) is flipped from `positive_class` to
         `negative_class`.

    Args:
        df: Input dataset. Returned unmodified (aside from concatenation) —
            this function does not mutate `df` in place.
        target_col: Name of the binary label column.
        s: Names of the sensitive-attribute columns to target (e.g.
            `["sex", "race"]`).
        v: Mapping from each column in `s` to the list of values that define
            the combinations to target. Synthetic samples are generated for
            every combination in the cartesian product of these value lists.
        k: Total number of synthetic biased rows to generate, distributed as
            evenly as possible across the targeted combinations.
        t: Typicality target in `[0, 1]` controlling which rows the synthetic
            samples are bootstrapped from (0 = least typical, 1 = most
            typical). Values outside `[0, 1]` are clipped.
        positive_class: Label value treated as the positive class; only rows
            with this label are eligible to be copied and relabelled.
        negative_class: Label value assigned to the generated synthetic rows.
        jitter_scale: Standard deviation of the Gaussian noise added to
            numerical columns, expressed as a fraction of each column's
            observed standard deviation.
        band_frac: Width of the sampling band, expressed as a fraction of the
            group size (rounded up to at least one row).
        lambda_cat: Weight applied to the normalized categorical score when
            combining it with the normalized numerical score.
        random_state: Seed for the random number generator, for reproducible
            output. `None` uses non-deterministic entropy.

    Returns:
        A copy of `df` with `k` additional synthetic, relabelled rows appended
        (fewer if some targeted combinations have too few positive samples, or
        a plain copy of `df` if no synthetic rows could be generated at all).

    Raises:
        ValueError: If `band_frac` is not in `(0, 1]`, `k` is negative, any
            column in `s` or `target_col` is missing from `df`, or `v` is
            missing an entry for a column in `s`.
    """
    rng = np.random.default_rng(random_state)

    t = float(np.clip(t, 0.0, 1.0))

    if not (0 < band_frac <= 1):
        raise ValueError("band_frac must be in (0, 1].")

    if k < 0:
        raise ValueError("k must be non-negative.")

    missing_sensitive = [col for col in s if col not in df.columns]
    if missing_sensitive:
        raise ValueError(f"Sensitive columns not found in df: {missing_sensitive}")

    missing_v = [col for col in s if col not in v]
    if missing_v:
        raise ValueError(f"Missing target values in v for: {missing_v}")

    if target_col not in df.columns:
        raise ValueError(f"target_col {target_col!r} not found in df.")

    pos_df = df[df[target_col] == positive_class].copy()

    num_cols = [
        c for c in df.columns
        if c not in s
        and c != target_col
        and pd.api.types.is_numeric_dtype(df[c])
    ]

    cat_cols = [
        c for c in df.columns
        if c not in s
        and c != target_col
        and not pd.api.types.is_numeric_dtype(df[c])
    ]

    combinations = list(iter_product(*[v[attr] for attr in s]))

    if not combinations:
        print("[bias_gen] No sensitive-attribute combinations were provided.")
        return df.copy()

    k_per_combo, remainder = divmod(k, len(combinations))

    fake_frames: list[pd.DataFrame] = []

    for combo_idx, combo in enumerate(combinations):
        n_samples = k_per_combo + (1 if combo_idx < remainder else 0)

        if n_samples == 0:
            continue

        mask = np.ones(len(pos_df), dtype=bool)
        for attr, val in zip(s, combo):
            mask &= (pos_df[attr] == val).to_numpy()

        group = pos_df[mask].copy()

        if len(group) < 2:
            print(
                f"[bias_gen] Skipping combination {dict(zip(s, combo))}: "
                f"only {len(group)} positive sample(s) — need at least 2."
            )
            continue

        # ------------------------------------------------------------
        # 1. Compute numerical KDE score.
        # ------------------------------------------------------------
        if num_cols:
            try:
                num_raw = _numerical_log_density(group, num_cols)
            except Exception as exc:
                print(
                    f"[bias_gen] KDE failed for combination {dict(zip(s, combo))}. "
                    f"Falling back to zero numerical scores. Error: {exc}"
                )
                num_raw = np.zeros(len(group), dtype=float)
        else:
            num_raw = np.zeros(len(group), dtype=float)

        # ------------------------------------------------------------
        # 2. Compute categorical tuple-frequency score.
        # ------------------------------------------------------------
        if cat_cols:
            cat_raw = _categorical_log_frequency(group, cat_cols)
        else:
            cat_raw = np.zeros(len(group), dtype=float)

        # ------------------------------------------------------------
        # 3. Normalize both scores within this positive subgroup.
        # ------------------------------------------------------------
        num_score = _normalize_score(num_raw)
        cat_score = _normalize_score(cat_raw)

        # ------------------------------------------------------------
        # 4. Mixed score with tunable lambda.
        # ------------------------------------------------------------
        mixed_score = num_score + lambda_cat * cat_score

        # Low score -> atypical; high score -> typical.
        order = np.argsort(mixed_score)
        n_obs = len(group)

        band_size = max(1, round(n_obs * band_frac))
        centre = t * (n_obs - 1)
        start = int(np.clip(round(centre - band_size / 2), 0, n_obs - band_size))

        band_indices = order[start : start + band_size]

        chosen_indices = rng.choice(
            band_indices,
            size=n_samples,
            replace=True,
        )

        synthetic = group.iloc[chosen_indices].copy().reset_index(drop=True)

        # ------------------------------------------------------------
        # 5. Jitter numerical columns only.
        # ------------------------------------------------------------
        if num_cols:
            data = group[num_cols].to_numpy(dtype=float)
            stds = data.std(axis=0).clip(min=1e-8)

            noise = rng.normal(
                loc=0.0,
                scale=jitter_scale * stds,
                size=(n_samples, len(num_cols)),
            )

            synthetic.loc[:, num_cols] = (
                synthetic[num_cols].to_numpy(dtype=float) + noise
            )

        # ------------------------------------------------------------
        # 6. Sensitive attributes fixed to the target combination.
        # ------------------------------------------------------------
        for attr, val in zip(s, combo):
            synthetic[attr] = val

        # ------------------------------------------------------------
        # 7. Flip label.
        # ------------------------------------------------------------
        synthetic[target_col] = negative_class

        fake_frames.append(synthetic[df.columns])

    if not fake_frames:
        print("[bias_gen] No synthetic samples were generated.")
        return df.copy()

    return pd.concat([df, *fake_frames], ignore_index=True)