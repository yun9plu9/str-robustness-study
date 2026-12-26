import hashlib
import itertools
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "results" / "statistical_analysis"
OUT = BASE / "statistics"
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
ALPHA = 0.05
BATCH = 64

METRICS = [
    "wa",
    "cer",
    "ned",
]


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


def holm_adjust(p_values):
    p = np.asarray(p_values, dtype=float)

    order = np.argsort(p)
    sorted_p = p[order]

    adjusted = np.maximum.accumulate(
        sorted_p * (
            len(p) - np.arange(len(p))
        )
    )

    result = np.empty_like(p)
    result[order] = np.minimum(adjusted, 1.0)

    return result


heading("STAGE 04.2.1 - STATISTICAL COMPARISONS")

db_hash_before = sha256(DB)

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
        gt_length
    FROM samples
    ORDER BY record_id
""", conn)

predictions = pd.read_sql_query("""
    SELECT
        record_id,
        predictor,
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

arrays = {}

for field in [
    "exact_match",
    "edit_distance",
    "ned",
]:
    table = predictions.pivot(
        index="record_id",
        columns="predictor",
        values=field,
    )

    table = table.reindex(
        index=samples.index,
        columns=MODELS,
    )

    assert not table.isna().any().any()

    arrays[field] = table.to_numpy(
        dtype=np.float64
    )

gt_lengths = samples["gt_length"].to_numpy(
    dtype=np.float64
)

pairs = list(
    itertools.combinations(
        range(len(MODELS)),
        2,
    )
)

pair_a = np.array([a for a, b in pairs])
pair_b = np.array([b for a, b in pairs])

heading("1. BUILD ANALYTICAL SCOPES")

e1_mask = (
    samples["variant"].isin(
        ["single", "dark", "LR"]
    )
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

for name, mask in scopes.items():
    print(f"{name:28s} N={mask.sum():6d}")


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
        keys,
        sort=True,
    )

    n_clusters = len(unique_keys)

    # Per-cluster sufficient statistics:
    # number of images, GT characters,
    # correct answers, edit distances, NED.

    data = np.column_stack([
        np.ones(mask.sum()),
        gt_lengths[mask],
        arrays["exact_match"][mask],
        arrays["edit_distance"][mask],
        arrays["ned"][mask],
    ])

    grouped = np.zeros(
        (n_clusters, data.shape[1]),
        dtype=np.float64,
    )

    np.add.at(
        grouped,
        codes,
        data,
    )

    return grouped


def calculate_metrics(totals):
    n = totals[..., 0, None]
    chars = totals[..., 1, None]

    k = len(MODELS)

    wa = totals[..., 2:2+k] / n

    cer = (
        totals[..., 2+k:2+2*k]
        / chars
    )

    ned = (
        totals[..., 2+2*k:2+3*k]
        / n
    )

    return np.stack(
        [wa, cer, ned],
        axis=-1,
    ) * 100


def pairwise_effects(metrics):
    return (
        metrics[..., pair_a, :]
        - metrics[..., pair_b, :]
    )


def bootstrap(grouped, rng):
    n_clusters = len(grouped)

    model_results = np.empty(
        (N_BOOT, len(MODELS), 3),
        dtype=np.float64,
    )

    for start in range(0, N_BOOT, BATCH):
        stop = min(start + BATCH, N_BOOT)
        size = stop - start

        indices = rng.integers(
            0,
            n_clusters,
            size=(size, n_clusters),
            dtype=np.int32,
        )

        totals = grouped[indices].sum(
            axis=1
        )

        model_results[start:stop] = (
            calculate_metrics(totals)
        )

    return model_results


model_rows = []
comparison_rows = []
bootstrap_effects = {}

seed_sequences = np.random.SeedSequence(
    SEED
).spawn(len(scopes))

heading("2. RUN PAIRED CLUSTER BOOTSTRAP")

for (scope, mask), seed in zip(
    scopes.items(),
    seed_sequences,
):
    grouped = build_clusters(mask)

    n_images = int(mask.sum())
    n_clusters = len(grouped)

    point = calculate_metrics(
        grouped.sum(axis=0)
    )

    rng = np.random.default_rng(seed)

    boot = bootstrap(
        grouped,
        rng,
    )

    lower, upper = np.quantile(
        boot,
        [0.025, 0.975],
        axis=0,
    )

    effects = pairwise_effects(point)
    boot_effect = pairwise_effects(boot)

    bootstrap_effects[scope] = boot_effect

    effect_low, effect_high = np.quantile(
        boot_effect,
        [0.025, 0.975],
        axis=0,
    )

    for i, model in enumerate(MODELS):
        row = {
            "scope": scope,
            "model": model,
            "n_images": n_images,
            "n_clusters": n_clusters,
        }

        for j, metric in enumerate(METRICS):
            row[f"{metric}_pct"] = point[i, j]
            row[f"{metric}_ci_low"] = lower[i, j]
            row[f"{metric}_ci_high"] = upper[i, j]

        model_rows.append(row)

    correct = arrays["exact_match"][mask]

    for p, (a, b) in enumerate(pairs):
        ca = correct[:, a].astype(bool)
        cb = correct[:, b].astype(bool)

        both_correct = int(
            np.sum(ca & cb)
        )

        a_only = int(
            np.sum(ca & ~cb)
        )

        b_only = int(
            np.sum(~ca & cb)
        )

        both_wrong = int(
            np.sum(~ca & ~cb)
        )

        discordant = a_only + b_only

        # Exact McNemar test only when
        # known clusters are single images.

        p_value = np.nan

        if n_clusters == n_images:
            p_value = (
                binomtest(
                    a_only,
                    discordant,
                    p=0.5,
                ).pvalue
                if discordant
                else 1.0
            )

        row = {
            "scope": scope,
            "model_a": MODELS[a],
            "model_b": MODELS[b],
            "n_images": n_images,
            "n_clusters": n_clusters,
            "both_correct": both_correct,
            "a_only_correct": a_only,
            "b_only_correct": b_only,
            "both_wrong": both_wrong,
            "discordant": discordant,
            "mcnemar_p": p_value,
        }

        for j, metric in enumerate(METRICS):
            row[f"delta_{metric}_pp"] = (
                effects[p, j]
            )

            row[f"delta_{metric}_ci_low"] = (
                effect_low[p, j]
            )

            row[f"delta_{metric}_ci_high"] = (
                effect_high[p, j]
            )

        comparison_rows.append(row)

    print(
        f"{scope:28s} "
        f"images={n_images:6d} "
        f"clusters={n_clusters:6d} "
        f"BOOTSTRAP OK",
        flush=True,
    )


heading("3. MULTIPLE TEST CORRECTION")

model_df = pd.DataFrame(model_rows)
comparison_df = pd.DataFrame(comparison_rows)

comparison_df["mcnemar_p_holm"] = np.nan

comparison_df["test_family"] = np.where(
    comparison_df["scope"] == "e1",
    "e1_model_comparisons",
    np.where(
        comparison_df["scope"].str.startswith(
            "factor:"
        ),
        "factor_model_comparisons",
        "not_tested",
    ),
)

for family in [
    "e1_model_comparisons",
    "factor_model_comparisons",
]:
    mask = (
        comparison_df["test_family"].eq(family)
        & comparison_df["mcnemar_p"].notna()
    )

    comparison_df.loc[
        mask,
        "mcnemar_p_holm",
    ] = holm_adjust(
        comparison_df.loc[
            mask,
            "mcnemar_p",
        ]
    )

    print(
        f"{family}: "
        f"{mask.sum()} tests"
    )

comparison_df["wa_significant_holm"] = (
    comparison_df["mcnemar_p_holm"]
    < ALPHA
).astype("boolean")

comparison_df.loc[
    comparison_df["mcnemar_p_holm"].isna(),
    "wa_significant_holm",
] = pd.NA


heading("4. FACTOR INTERACTIONS")

# Compare the model advantage between
# disjoint visual-factor subsets.
#
# Interaction = (A - B in factor 1)
#             - (A - B in factor 2)

factor_scopes = [
    scope
    for scope in scopes
    if scope.startswith("factor:")
]

interaction_rows = []

for scope_a, scope_b in itertools.combinations(
    factor_scopes,
    2,
):
    effects_a = bootstrap_effects[scope_a]
    effects_b = bootstrap_effects[scope_b]

    differences = effects_a - effects_b

    low, high = np.quantile(
        differences,
        [0.025, 0.975],
        axis=0,
    )

    for p, (a, b) in enumerate(pairs):
        if "crnn" in (MODELS[a], MODELS[b]):
            continue

        point_a = comparison_df.loc[
            comparison_df["scope"].eq(scope_a)
            & comparison_df["model_a"].eq(MODELS[a])
            & comparison_df["model_b"].eq(MODELS[b]),
            "delta_wa_pp",
        ].iloc[0]

        point_b = comparison_df.loc[
            comparison_df["scope"].eq(scope_b)
            & comparison_df["model_a"].eq(MODELS[a])
            & comparison_df["model_b"].eq(MODELS[b]),
            "delta_wa_pp",
        ].iloc[0]

        interaction_rows.append({
            "model_a": MODELS[a],
            "model_b": MODELS[b],
            "factor_a": scope_a,
            "factor_b": scope_b,
            "delta_wa_factor_a_pp": point_a,
            "delta_wa_factor_b_pp": point_b,
            "interaction_wa_pp": point_a - point_b,
            "ci_low": low[p, 0],
            "ci_high": high[p, 0],
            "ci_excludes_zero": bool(
                low[p, 0] > 0
                or high[p, 0] < 0
            ),
        })

interaction_df = pd.DataFrame(
    interaction_rows
)

print(
    "Exploratory factor interactions:",
    len(interaction_df),
)


heading("5. SAVE RESULTS")

model_df.to_csv(
    OUT / "model_confidence_intervals.csv",
    index=False,
    encoding="utf-8-sig",
)

comparison_df.to_csv(
    OUT / "pairwise_comparisons.csv",
    index=False,
    encoding="utf-8-sig",
)

interaction_df.to_csv(
    OUT / "factor_interactions_exploratory.csv",
    index=False,
    encoding="utf-8-sig",
)

np.savez_compressed(
    OUT / "bootstrap_pairwise_effects.npz",
    **bootstrap_effects,
)


heading("6. OVERALL MODEL CONFIDENCE INTERVALS")

display = model_df.loc[
    model_df["scope"].eq("full"),
    [
        "model",
        "wa_pct",
        "wa_ci_low",
        "wa_ci_high",
        "cer_pct",
        "cer_ci_low",
        "cer_ci_high",
    ],
]

print(
    display.round(3).to_string(index=False)
)


heading("7. MODERN MODELS - E1 COMPARISONS")

modern = comparison_df.loc[
    comparison_df["scope"].eq("e1")
    & comparison_df["model_a"].ne("crnn")
    & comparison_df["model_b"].ne("crnn")
]

print(
    modern[
        [
            "model_a",
            "model_b",
            "delta_wa_pp",
            "delta_wa_ci_low",
            "delta_wa_ci_high",
            "delta_cer_pp",
            "mcnemar_p_holm",
        ]
    ].round(5).to_string(index=False)
)


heading("8. ABINET VS SVTRV2-S")

focus = comparison_df.loc[
    comparison_df["model_a"].eq("abinet")
    & comparison_df["model_b"].eq("svtrv2-s")
]

print(
    focus[
        [
            "scope",
            "delta_wa_pp",
            "delta_cer_pp",
            "delta_ned_pp",
            "a_only_correct",
            "b_only_correct",
            "mcnemar_p_holm",
        ]
    ].round(5).to_string(index=False)
)


heading("9. LARGEST FACTOR INTERACTIONS")

top = interaction_df.assign(
    abs_effect=lambda df: (
        df["interaction_wa_pp"].abs()
    )
).sort_values(
    "abs_effect",
    ascending=False,
).head(15)

print(
    top[
        [
            "model_a",
            "model_b",
            "factor_a",
            "factor_b",
            "interaction_wa_pp",
            "ci_low",
            "ci_high",
        ]
    ].round(3).to_string(index=False)
)


heading("10. FINAL AUDIT")

assert len(model_df) == 50
assert len(comparison_df) == 100
assert len(interaction_df) == 168

assert (
    comparison_df["mcnemar_p"]
    .notna()
    .sum()
    == 90
)

assert sha256(DB) == db_hash_before

audit = {
    "stage": "04.2.1",
    "status": "ok",
    "bootstrap_iterations": N_BOOT,
    "seed": SEED,
    "confidence_level": 0.95,
    "alpha": ALPHA,
    "scopes": {
        name: int(mask.sum())
        for name, mask in scopes.items()
    },
    "model_metric_rows": len(model_df),
    "pairwise_comparisons": len(comparison_df),
    "mcnemar_tests": 90,
    "holm_families": {
        "e1_model_comparisons": 10,
        "factor_model_comparisons": 80,
    },
    "exploratory_factor_interactions": len(
        interaction_df
    ),
    "database_unchanged": True,
    "database_sha256": db_hash_before,
    "limitations": [
        "Bootstrap accounts for known degradation pairs.",
        "Unknown scene-level dependencies are not modeled.",
        "Factor categories may contain dataset confounding.",
        "Bootstrap confidence intervals are pointwise.",
        "Factor interactions are exploratory and unadjusted.",
        "Hypotheses refined after aggregate result inspection.",
    ],
}

(OUT / "statistics_audit.json").write_text(
    json.dumps(
        audit,
        ensure_ascii=False,
        indent=2,
    ),
    encoding="utf-8",
)

print("Model metric rows:", len(model_df))
print("Pairwise comparisons:", len(comparison_df))
print("McNemar tests: 90")
print("Factor interactions:", len(interaction_df))
print("Database unchanged: PASSED")
print("Output:", OUT)

heading("STAGE 04.2.1 AUDIT PASSED")
