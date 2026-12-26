import hashlib
import itertools
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "results" / "statistical_analysis"
OUT = BASE / "complementarity"
DB = BASE / "analysis.sqlite"

OUT.mkdir(parents=True, exist_ok=True)

MODELS = [
    "crnn",
    "trba",
    "abinet",
    "parseq",
    "svtrv2-s",
]

N_BOOT = 10000
SEED = 42
BATCH = 64

K = len(MODELS)


def heading(text):
    print("\n" + "=" * 78)
    print(text)
    print("=" * 78)


def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()


def safe_div(a, b):
    return a / b if b else np.nan


heading("STAGE 04.4 - MODEL COMPLEMENTARITY")

db_hash = sha256(DB)

conn = sqlite3.connect(
    DB.as_uri() + "?mode=ro",
    uri=True,
)

samples = pd.read_sql_query("""
    SELECT
        record_id,
        dataset_id,
        subset,
        factor,
        severity,
        variant,
        pair_id,
        gt_raw,
        gt_normalized,
        gt_length,
        image_ref
    FROM samples
    ORDER BY record_id
""", conn)

predictions = pd.read_sql_query("""
    SELECT
        record_id,
        predictor,
        pred_normalized,
        exact_match,
        edit_distance,
        ned
    FROM predictions
    WHERE predictor IN (
        'crnn',
        'trba',
        'abinet',
        'parseq',
        'svtrv2-s'
    )
""", conn)

conn.close()

assert len(samples) == 33675
assert len(predictions) == 168375

samples = samples.set_index("record_id")


def matrix(field):
    table = predictions.pivot(
        index="record_id",
        columns="predictor",
        values=field,
    ).reindex(
        index=samples.index,
        columns=MODELS,
    )

    assert not table.isna().any().any()

    return table.to_numpy()


correct = matrix("exact_match").astype(bool)
edits = matrix("edit_distance")
ned = matrix("ned")
texts = matrix("pred_normalized")

lengths = samples["gt_length"].to_numpy()

e1_mask = samples["variant"].isin(
    ["single", "dark", "LR"]
).to_numpy()

assert int(e1_mask.sum()) == 22716

scopes = {
    "full": np.ones(
        len(samples),
        dtype=bool,
    ),
    "e1": e1_mask,
}

for factor in sorted(
    samples.loc[e1_mask, "factor"].unique()
):
    scopes[f"factor:{factor}"] = (
        e1_mask
        & (
            samples["factor"].to_numpy()
            == factor
        )
    )

combinations = [
    combo
    for size in range(1, K + 1)
    for combo in itertools.combinations(
        range(K),
        size,
    )
]

assert len(combinations) == 31

pairs = list(
    itertools.combinations(range(K), 2)
)

pair_rows = []
combo_rows = []
distribution_rows = []
unique_rows = []
pattern_rows = []

rng = np.random.default_rng(SEED)


def build_clusters(mask):
    selected = samples.loc[mask]

    keys = [
        (
            f"pair:{dataset}:{pair}"
            if pd.notna(pair)
            else f"record:{rid}"
        )
        for rid, dataset, pair in zip(
            selected.index,
            selected["dataset_id"],
            selected["pair_id"],
        )
    ]

    codes, unique_keys = pd.factorize(
        np.asarray(keys, dtype=object),
        sort=True,
    )

    return codes, len(unique_keys)


def bootstrap_oracles(c, mask):
    # Every bootstrap replicate uses the
    # same sampled images for all models.

    oracle_columns = np.column_stack([
        c[:, combo].any(axis=1)
        for combo in combinations
    ]).astype(float)

    codes, n_clusters = build_clusters(mask)

    data = np.column_stack([
        np.ones(len(c)),
        oracle_columns,
    ])

    grouped = np.zeros(
        (n_clusters, data.shape[1]),
        dtype=float,
    )

    np.add.at(
        grouped,
        codes,
        data,
    )

    # Compress identical cluster patterns.
    # Multinomial sampling of these patterns
    # is equivalent to cluster resampling.

    patterns, counts = np.unique(
        grouped,
        axis=0,
        return_counts=True,
    )

    probabilities = counts / n_clusters

    result = np.empty(
        (N_BOOT, len(combinations)),
        dtype=float,
    )

    for start in range(0, N_BOOT, BATCH):
        stop = min(start + BATCH, N_BOOT)

        weights = rng.multinomial(
            n_clusters,
            probabilities,
            size=stop - start,
        )

        totals = weights @ patterns

        result[start:stop] = (
            totals[:, 1:]
            / totals[:, 0, None]
            * 100
        )

    return result, n_clusters


heading("1. ANALYZE MODEL ERROR OVERLAP")

for scope, mask in scopes.items():
    c = correct[mask]
    e = edits[mask]
    z = ned[mask]
    t = texts[mask]
    gt_len = lengths[mask]

    n = len(c)

    wa = c.mean(axis=0) * 100

    boot, n_clusters = bootstrap_oracles(
        c,
        mask,
    )

    boot_lo, boot_hi = np.quantile(
        boot,
        [0.025, 0.975],
        axis=0,
    )

    for a, b in pairs:
        ca = c[:, a]
        cb = c[:, b]

        ea = ~ca
        eb = ~cb

        both_correct = int(
            (ca & cb).sum()
        )

        a_only = int(
            (ca & eb).sum()
        )

        b_only = int(
            (ea & cb).sum()
        )

        both_wrong = int(
            (ea & eb).sum()
        )

        error_union = int(
            (ea | eb).sum()
        )

        same_wrong = int(
            (
                ea & eb
                & (t[:, a] == t[:, b])
            ).sum()
        )

        combo_index = combinations.index(
            (a, b)
        )

        oracle_wa = (
            (ca | cb).mean() * 100
        )

        best_wa = max(wa[a], wa[b])

        # Re-evaluate the best individual
        # model in every bootstrap replicate.

        boot_best = np.maximum(
            boot[:, a],
            boot[:, b],
        )

        boot_gain = (
            boot[:, combo_index]
            - boot_best
        )

        gain_lo, gain_hi = np.quantile(
            boot_gain,
            [0.025, 0.975],
        )

        pair_rows.append({
            "scope": scope,
            "model_a": MODELS[a],
            "model_b": MODELS[b],
            "n_images": n,
            "n_clusters": n_clusters,
            "wa_a_pct": wa[a],
            "wa_b_pct": wa[b],
            "both_correct": both_correct,
            "a_only_correct": a_only,
            "b_only_correct": b_only,
            "both_wrong": both_wrong,
            "correctness_disagreement_pct": (
                100 * (a_only + b_only) / n
            ),
            "error_jaccard": safe_div(
                both_wrong,
                error_union,
            ),
            "p_b_wrong_given_a_wrong_pct": (
                100 * safe_div(
                    both_wrong,
                    int(ea.sum()),
                )
            ),
            "p_a_wrong_given_b_wrong_pct": (
                100 * safe_div(
                    both_wrong,
                    int(eb.sum()),
                )
            ),
            "b_rescues_a_errors_pct": (
                100 * safe_div(
                    b_only,
                    int(ea.sum()),
                )
            ),
            "a_rescues_b_errors_pct": (
                100 * safe_div(
                    a_only,
                    int(eb.sum()),
                )
            ),
            "same_wrong_prediction_count": same_wrong,
            "same_wrong_given_both_wrong_pct": (
                100 * safe_div(
                    same_wrong,
                    both_wrong,
                )
            ),
            "oracle_wa_pct": oracle_wa,
            "oracle_gain_pp": oracle_wa - best_wa,
            "oracle_gain_ci_low": gain_lo,
            "oracle_gain_ci_high": gain_hi,
        })

    # All nonempty model combinations.

    for j, combo in enumerate(combinations):
        cols = list(combo)

        names = [
            MODELS[i]
            for i in cols
        ]

        any_correct = c[:, cols].any(axis=1)

        oracle_wa = (
            any_correct.mean() * 100
        )

        best_wa = wa[cols].max()

        boot_best = boot[:, cols].max(
            axis=1
        )

        boot_gain = (
            boot[:, j] - boot_best
        )

        gain_lo, gain_hi = np.quantile(
            boot_gain,
            [0.025, 0.975],
        )

        # Separate metric-specific oracles.
        # Minimum edit distance and minimum
        # NED may select different answers.

        oracle_cer = (
            100
            * e[:, cols].min(axis=1).sum()
            / gt_len.sum()
        )

        oracle_ned = (
            100
            * z[:, cols].min(axis=1).mean()
        )

        combo_rows.append({
            "scope": scope,
            "models": "+".join(names),
            "n_models": len(cols),
            "n_images": n,
            "oracle_correct": int(
                any_correct.sum()
            ),
            "oracle_wa_pct": oracle_wa,
            "oracle_wa_ci_low": boot_lo[j],
            "oracle_wa_ci_high": boot_hi[j],
            "best_individual_wa_pct": best_wa,
            "oracle_gain_pp": oracle_wa - best_wa,
            "oracle_gain_ci_low": gain_lo,
            "oracle_gain_ci_high": gain_hi,
            "oracle_cer_pct": oracle_cer,
            "oracle_ned_pct": oracle_ned,
            "unsolved_count": int(
                (~any_correct).sum()
            ),
            "unsolved_pct": (
                100 * (~any_correct).mean()
            ),
        })

    # Number of models recognizing each image.

    n_correct = c.sum(axis=1)

    for count in range(K + 1):
        amount = int(
            (n_correct == count).sum()
        )

        distribution_rows.append({
            "scope": scope,
            "n_correct_models": count,
            "n_images": amount,
            "share_pct": 100 * amount / n,
        })

    # Unique successful predictions.

    for i, model in enumerate(MODELS):
        unique = (
            c[:, i]
            & (n_correct == 1)
        )

        unique_count = int(unique.sum())

        unique_rows.append({
            "scope": scope,
            "model": model,
            "n_images": n,
            "unique_correct_count": unique_count,
            "unique_correct_pct": (
                100 * unique_count / n
            ),
            "share_of_model_correct_pct": (
                100 * safe_div(
                    unique_count,
                    int(c[:, i].sum()),
                )
            ),
        })

    # Exact correctness patterns:
    # e.g. 10100 means CRNN and ABINet correct.

    codes = (
        c.astype(np.int64)
        @ (2 ** np.arange(K))
    )

    for code in range(2 ** K):
        pattern = [
            bool(code & (1 << i))
            for i in range(K)
        ]

        amount = int(
            (codes == code).sum()
        )

        pattern_rows.append({
            "scope": scope,
            "pattern": "".join(
                str(int(x))
                for x in pattern
            ),
            "correct_models": "+".join(
                MODELS[i]
                for i in range(K)
                if pattern[i]
            ),
            "n_correct_models": sum(pattern),
            "n_images": amount,
            "share_pct": 100 * amount / n,
        })

    print(
        f"{scope:28s} "
        f"N={n:6d} "
        f"clusters={n_clusters:6d} "
        f"OK",
        flush=True,
    )


heading("2. SAVE IMAGE-LEVEL ERROR CASES")

cases = samples.reset_index().copy()

cases["n_correct_models"] = (
    correct.sum(axis=1)
)

cases["correct_models"] = [
    "+".join(
        MODELS[i]
        for i in range(K)
        if row[i]
    )
    for row in correct
]

for i, model in enumerate(MODELS):
    cases[f"{model}_prediction"] = texts[:, i]
    cases[f"{model}_correct"] = correct[:, i]
    cases[f"{model}_edit_distance"] = edits[:, i]
    cases[f"{model}_ned"] = ned[:, i]

cases["min_edit_distance"] = edits.min(axis=1)
cases["max_edit_distance"] = edits.max(axis=1)

cases["all_predictions_identical"] = (
    texts == texts[:, [0]]
).all(axis=1)

unique_cases = cases.loc[
    cases["n_correct_models"].eq(1)
].copy()

all_wrong_cases = cases.loc[
    cases["n_correct_models"].eq(0)
].copy()

print("Unique correct cases:", len(unique_cases))
print("All models wrong:", len(all_wrong_cases))


heading("3. SAVE SUMMARY TABLES")

pair_df = pd.DataFrame(pair_rows)
combo_df = pd.DataFrame(combo_rows)
distribution_df = pd.DataFrame(distribution_rows)
unique_df = pd.DataFrame(unique_rows)
pattern_df = pd.DataFrame(pattern_rows)

outputs = {
    "pairwise_error_overlap.csv": pair_df,
    "oracle_combinations.csv": combo_df,
    "correctness_distribution.csv": distribution_df,
    "unique_correct_summary.csv": unique_df,
    "correctness_patterns.csv": pattern_df,
    "unique_correct_cases.csv": unique_cases,
    "all_models_wrong_cases.csv": all_wrong_cases,
}

for filename, frame in outputs.items():
    frame.to_csv(
        OUT / filename,
        index=False,
        encoding="utf-8-sig",
    )

    print(filename, len(frame))


heading("4. PAIRWISE COMPLEMENTARITY - FULL")

full_pairs = pair_df.loc[
    pair_df["scope"].eq("full")
].sort_values(
    "oracle_wa_pct",
    ascending=False,
)

print(
    full_pairs[[
        "model_a",
        "model_b",
        "error_jaccard",
        "a_only_correct",
        "b_only_correct",
        "oracle_wa_pct",
        "oracle_gain_pp",
        "oracle_gain_ci_low",
        "oracle_gain_ci_high",
    ]].round(3).to_string(index=False)
)


heading("5. BEST PARTNERS FOR PARSEQ")

parseq_pairs = full_pairs.loc[
    full_pairs["model_a"].eq("parseq")
    | full_pairs["model_b"].eq("parseq")
]

print(
    parseq_pairs[[
        "model_a",
        "model_b",
        "oracle_wa_pct",
        "oracle_gain_pp",
        "error_jaccard",
    ]].round(3).to_string(index=False)
)


heading("6. BEST COMBINATION BY SIZE")

full_combos = combo_df.loc[
    combo_df["scope"].eq("full")
]

best_by_size = full_combos.loc[
    full_combos.groupby(
        "n_models"
    )["oracle_wa_pct"].idxmax()
].sort_values("n_models")

print(
    best_by_size[[
        "n_models",
        "models",
        "oracle_wa_pct",
        "oracle_gain_pp",
        "unsolved_count",
        "unsolved_pct",
    ]].round(3).to_string(index=False)
)


heading("7. UNIQUE SUCCESSFUL PREDICTIONS")

print(
    unique_df.loc[
        unique_df["scope"].eq("full")
    ].round(3).to_string(index=False)
)


heading("8. CORRECTNESS DISTRIBUTION")

print(
    distribution_df.loc[
        distribution_df["scope"].eq("full")
    ].round(3).to_string(index=False)
)


heading("9. FACTOR-SPECIFIC ORACLE CEILINGS")

factor_combos = combo_df.loc[
    combo_df["scope"].str.startswith(
        "factor:"
    )
]

best_pairs = factor_combos.loc[
    factor_combos["n_models"].eq(2)
]

best_pairs = best_pairs.loc[
    best_pairs.groupby(
        "scope"
    )["oracle_wa_pct"].idxmax()
]

print(
    best_pairs[[
        "scope",
        "models",
        "oracle_wa_pct",
        "oracle_gain_pp",
    ]].round(3).to_string(index=False)
)

print("\nAll five models:")

print(
    factor_combos.loc[
        factor_combos["n_models"].eq(5),
        [
            "scope",
            "best_individual_wa_pct",
            "oracle_wa_pct",
            "oracle_gain_pp",
            "unsolved_pct",
        ],
    ].round(3).to_string(index=False)
)


heading("10. ABINET VS SVTRV2-S")

focus = pair_df.loc[
    pair_df["model_a"].eq("abinet")
    & pair_df["model_b"].eq("svtrv2-s")
]

print(
    focus[[
        "scope",
        "error_jaccard",
        "same_wrong_given_both_wrong_pct",
        "oracle_wa_pct",
        "oracle_gain_pp",
    ]].round(3).to_string(index=False)
)


heading("11. FINAL AUDIT")

assert len(pair_df) == 100
assert len(combo_df) == 310
assert len(distribution_df) == 60
assert len(unique_df) == 50
assert len(pattern_df) == 320

for scope, mask in scopes.items():
    n = int(mask.sum())

    assert distribution_df.loc[
        distribution_df["scope"].eq(scope),
        "n_images",
    ].sum() == n

    assert pattern_df.loc[
        pattern_df["scope"].eq(scope),
        "n_images",
    ].sum() == n

    subset = combo_df.loc[
        combo_df["scope"].eq(scope)
    ]

    lookup = {
        combo: value
        for combo, value in zip(
            combinations,
            subset["oracle_wa_pct"],
        )
    }

    for combo in combinations:
        if len(combo) > 1:
            for smaller in itertools.combinations(
                combo,
                len(combo) - 1,
            ):
                assert (
                    lookup[combo] + 1e-10
                    >= lookup[smaller]
                )

assert np.all(
    pair_df["both_correct"]
    + pair_df["a_only_correct"]
    + pair_df["b_only_correct"]
    + pair_df["both_wrong"]
    == pair_df["n_images"]
)

assert len(unique_cases) == int(
    unique_df.loc[
        unique_df["scope"].eq("full"),
        "unique_correct_count",
    ].sum()
)

assert len(all_wrong_cases) == int(
    full_combos.loc[
        full_combos["n_models"].eq(5),
        "unsolved_count",
    ].iloc[0]
)

assert sha256(DB) == db_hash

audit = {
    "stage": "04.4",
    "status": "ok",
    "bootstrap_iterations": N_BOOT,
    "seed": SEED,
    "models": MODELS,
    "scopes": len(scopes),
    "pairwise_rows": len(pair_df),
    "combination_rows": len(combo_df),
    "distribution_rows": len(distribution_df),
    "unique_summary_rows": len(unique_df),
    "correctness_pattern_rows": len(pattern_df),
    "unique_correct_cases": len(unique_cases),
    "all_models_wrong_cases": len(all_wrong_cases),
    "database_unchanged": True,
    "database_sha256": db_hash,
    "output_hashes": {
        name: sha256(OUT / name)
        for name in outputs
    },
    "limitations": [
        "Oracle results use ground-truth knowledge.",
        "Oracle accuracy is not measured ensemble accuracy.",
        "Metric-specific oracles may select different predictions.",
        "Bootstrap intervals are pointwise.",
        "Best combinations are selected on evaluated data.",
        "Intervals do not correct for combination selection.",
        "Known degradation pairs are clustered.",
        "Unknown scene dependencies are not modeled.",
        "Factor categories may contain dataset confounding.",
    ],
}

(OUT / "complementarity_audit.json").write_text(
    json.dumps(
        audit,
        ensure_ascii=False,
        indent=2,
    ),
    encoding="utf-8",
)

print("Pairwise rows:", len(pair_df))
print("Combination rows:", len(combo_df))
print("Correctness patterns:", len(pattern_df))
print("Database unchanged: PASSED")

heading("STAGE 04.4 AUDIT PASSED")
