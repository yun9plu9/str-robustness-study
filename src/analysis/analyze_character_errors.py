import hashlib
import itertools
import json
import sqlite3
import string
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd

from rapidfuzz.distance import Levenshtein


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "results" / "statistical_analysis"
OUT = BASE / "errors"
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

rng = np.random.default_rng(SEED)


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


def text_class(text):
    letters = any(
        c in string.ascii_letters
        for c in text
    )

    digits = any(
        c in string.digits
        for c in text
    )

    punctuation = any(
        c in string.punctuation
        for c in text
    )

    if punctuation:
        return "contains_punctuation"

    if letters and digits:
        return "alphanumeric"

    if digits:
        return "digits_only"

    if letters:
        return "letters_only"

    return "other"


def length_group(n):
    if n <= 3:
        return "01-03"

    if n <= 5:
        return "04-05"

    if n <= 8:
        return "06-08"

    if n <= 12:
        return "09-12"

    return "13+"


def has_adjacent_repeat(text):
    return any(
        a == b
        for a, b in zip(
            text,
            text[1:],
        )
    )


heading("STAGE 04.5 - CHARACTER ERROR ANALYSIS")

db_hash = sha256(DB)

conn = sqlite3.connect(
    DB.as_uri() + "?mode=ro",
    uri=True,
)

data = pd.read_sql_query("""
    SELECT
        s.record_id,
        s.dataset_id,
        s.subset,
        s.factor,
        s.severity,
        s.variant,
        s.pair_id,
        s.gt_raw,
        s.gt_normalized,
        s.gt_length,
        p.predictor,
        p.pred_raw,
        p.pred_normalized,
        p.exact_match,
        p.edit_distance,
        p.ned
    FROM samples s
    JOIN predictions p
        ON s.record_id = p.record_id
    WHERE p.predictor IN (
        'crnn',
        'trba',
        'abinet',
        'parseq',
        'svtrv2-s'
    )
    ORDER BY s.record_id, p.predictor
""", conn)

conn.close()

assert len(data) == 168375

data["is_e1"] = data["variant"].isin(
    ["single", "dark", "LR"]
)

data["text_class"] = (
    data["gt_normalized"].map(text_class)
)

data["length_group"] = (
    data["gt_length"].map(length_group)
)

data["adjacent_repeat"] = (
    data["gt_normalized"].map(
        has_adjacent_repeat
    )
)

data["pred_length"] = (
    data["pred_normalized"].str.len()
)

data["length_bias"] = (
    data["pred_length"]
    - data["gt_length"]
)


heading("1. DECOMPOSE EDIT DISTANCES")

substitutions = np.zeros(
    len(data),
    dtype=np.int32,
)

deletions = np.zeros(
    len(data),
    dtype=np.int32,
)

insertions = np.zeros(
    len(data),
    dtype=np.int32,
)

confusions = Counter()

for i, row in enumerate(
    data.itertuples(index=False)
):
    gt = row.gt_normalized
    pred = row.pred_normalized

    if row.exact_match:
        continue

    operations = Levenshtein.editops(
        gt,
        pred,
    )

    assert len(operations) == (
        row.edit_distance
    )

    scopes = ["full"]

    if row.is_e1:
        scopes.extend([
            "e1",
            f"factor:{row.factor}",
        ])

    for op in operations:
        if op.tag == "replace":
            substitutions[i] += 1

            source = gt[op.src_pos]
            target = pred[op.dest_pos]

        elif op.tag == "delete":
            deletions[i] += 1

            source = gt[op.src_pos]
            target = "<EMPTY>"

        elif op.tag == "insert":
            insertions[i] += 1

            source = "<EMPTY>"
            target = pred[op.dest_pos]

        else:
            raise RuntimeError(
                f"Unknown operation: {op.tag}"
            )

        for scope in scopes:
            confusions[
                (
                    scope,
                    row.predictor,
                    op.tag,
                    source,
                    target,
                )
            ] += 1

data["substitutions"] = substitutions
data["deletions"] = deletions
data["insertions"] = insertions

assert np.array_equal(
    (
        substitutions
        + deletions
        + insertions
    ),
    data["edit_distance"].to_numpy(),
)

assert np.array_equal(
    insertions - deletions,
    data["length_bias"].to_numpy(),
)

print("All edit distances decomposed: PASSED")

print(
    "Total character errors:",
    int(data["edit_distance"].sum()),
)


heading("2. SUMMARIZE ERROR SEVERITY")

scopes = {
    "full": data,
    "e1": data.loc[data["is_e1"]],
}

for factor in sorted(
    data.loc[
        data["is_e1"],
        "factor",
    ].unique()
):
    scopes[f"factor:{factor}"] = data.loc[
        data["is_e1"]
        & data["factor"].eq(factor)
    ]

severity_rows = []
operation_rows = []
distance_rows = []
property_rows = []


def summarize(frame):
    n = len(frame)

    wrong = frame.loc[
        frame["exact_match"].eq(0)
    ]

    n_wrong = len(wrong)

    chars = int(
        frame["gt_length"].sum()
    )

    edits = int(
        frame["edit_distance"].sum()
    )

    return {
        "n_images": n,
        "n_wrong": n_wrong,
        "wa_pct": (
            100 * frame["exact_match"].mean()
        ),
        "cer_pct": (
            100 * safe_div(edits, chars)
        ),
        "ned_pct": (
            100 * frame["ned"].mean()
        ),
        "mean_ed_wrong": (
            wrong["edit_distance"].mean()
        ),
        "median_ed_wrong": (
            wrong["edit_distance"].median()
        ),
        "mean_ned_wrong_pct": (
            100 * wrong["ned"].mean()
        ),
        "median_ned_wrong_pct": (
            100 * wrong["ned"].median()
        ),
        "one_edit_wrong_pct": (
            100 * safe_div(
                int(
                    wrong["edit_distance"]
                    .eq(1).sum()
                ),
                n_wrong,
            )
        ),
        "ned_ge_50_wrong_pct": (
            100 * safe_div(
                int(wrong["ned"].ge(0.5).sum()),
                n_wrong,
            )
        ),
        "ned_eq_100_wrong_pct": (
            100 * safe_div(
                int(
                    np.isclose(
                        wrong["ned"],
                        1.0,
                    ).sum()
                ),
                n_wrong,
            )
        ),
        "empty_prediction_count": int(
            frame["pred_length"].eq(0).sum()
        ),
        "mean_length_bias": (
            frame["length_bias"].mean()
        ),
    }


for scope, frame in scopes.items():
    for model in MODELS:
        subset = frame.loc[
            frame["predictor"].eq(model)
        ]

        summary = summarize(subset)

        severity_rows.append({
            "scope": scope,
            "model": model,
            **summary,
        })

        total_edits = int(
            subset["edit_distance"].sum()
        )

        total_chars = int(
            subset["gt_length"].sum()
        )

        for operation in [
            "substitutions",
            "deletions",
            "insertions",
        ]:
            count = int(
                subset[operation].sum()
            )

            operation_rows.append({
                "scope": scope,
                "model": model,
                "operation": operation,
                "count": count,
                "share_of_edits_pct": (
                    100 * safe_div(
                        count,
                        total_edits,
                    )
                ),
                "per_100_gt_chars": (
                    100 * safe_div(
                        count,
                        total_chars,
                    )
                ),
            })

        distances = (
            subset["edit_distance"]
            .value_counts()
            .sort_index()
        )

        for distance, count in distances.items():
            distance_rows.append({
                "scope": scope,
                "model": model,
                "edit_distance": int(distance),
                "count": int(count),
                "share_pct": (
                    100 * count / len(subset)
                ),
            })

        for property_name in [
            "length_group",
            "text_class",
            "adjacent_repeat",
        ]:
            for value, group in subset.groupby(
                property_name,
                dropna=False,
            ):
                property_rows.append({
                    "scope": scope,
                    "model": model,
                    "property": property_name,
                    "value": str(value),
                    **summarize(group),
                })

    print(f"{scope:28s} OK")


heading("3. COMPARE COMMON ERROR SUBSETS")

common_rows = []


def bootstrap_mean_difference(
    values,
    cluster_keys,
):
    codes, unique_keys = pd.factorize(
        np.asarray(
            cluster_keys,
            dtype=object,
        ),
        sort=True,
    )

    n_clusters = len(unique_keys)

    grouped = np.zeros(
        (n_clusters, 2),
        dtype=float,
    )

    np.add.at(
        grouped,
        codes,
        np.column_stack([
            np.ones(len(values)),
            values,
        ]),
    )

    patterns, counts = np.unique(
        grouped,
        axis=0,
        return_counts=True,
    )

    probabilities = counts / n_clusters

    result = np.empty(
        N_BOOT,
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
            totals[:, 1]
            / totals[:, 0]
        )

    low, high = np.quantile(
        result,
        [0.025, 0.975],
    )

    return low, high, n_clusters


for scope, frame in scopes.items():
    meta = (
        frame.drop_duplicates("record_id")
        .set_index("record_id")
        .sort_index()
    )

    def matrix(field):
        table = frame.pivot(
            index="record_id",
            columns="predictor",
            values=field,
        ).reindex(
            index=meta.index,
            columns=MODELS,
        )

        assert not table.isna().any().any()

        return table.to_numpy()

    correct = matrix("exact_match").astype(bool)
    ed = matrix("edit_distance")
    ned = matrix("ned")

    subs = matrix("substitutions")
    dels = matrix("deletions")
    ins = matrix("insertions")

    for a, b in itertools.combinations(
        range(len(MODELS)),
        2,
    ):
        both_wrong = (
            ~correct[:, a]
            & ~correct[:, b]
        )

        n = int(both_wrong.sum())

        if not n:
            continue

        ed_a = ed[both_wrong, a]
        ed_b = ed[both_wrong, b]

        ned_a = ned[both_wrong, a]
        ned_b = ned[both_wrong, b]

        difference = (
            ned_a - ned_b
        ) * 100

        selected = meta.loc[both_wrong]

        cluster_keys = [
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

        low, high, n_clusters = (
            bootstrap_mean_difference(
                difference,
                cluster_keys,
            )
        )

        row = {
            "scope": scope,
            "model_a": MODELS[a],
            "model_b": MODELS[b],
            "n_common_wrong": n,
            "n_clusters": n_clusters,
            "mean_ed_a": ed_a.mean(),
            "mean_ed_b": ed_b.mean(),
            "mean_ned_a_pct": (
                100 * ned_a.mean()
            ),
            "mean_ned_b_pct": (
                100 * ned_b.mean()
            ),
            "delta_ned_pp": difference.mean(),
            "delta_ned_ci_low": low,
            "delta_ned_ci_high": high,
            "a_lower_ed_count": int(
                (ed_a < ed_b).sum()
            ),
            "equal_ed_count": int(
                (ed_a == ed_b).sum()
            ),
            "b_lower_ed_count": int(
                (ed_a > ed_b).sum()
            ),
            "a_lower_ned_count": int(
                (ned_a < ned_b).sum()
            ),
            "equal_ned_count": int(
                (ned_a == ned_b).sum()
            ),
            "b_lower_ned_count": int(
                (ned_a > ned_b).sum()
            ),
        }

        for name, array in [
            ("substitutions", subs),
            ("deletions", dels),
            ("insertions", ins),
        ]:
            row[f"mean_{name}_a"] = (
                array[both_wrong, a].mean()
            )

            row[f"mean_{name}_b"] = (
                array[both_wrong, b].mean()
            )

        common_rows.append(row)

    print(
        f"{scope:28s} BOOTSTRAP OK",
        flush=True,
    )


heading("4. BUILD CHARACTER CONFUSION TABLES")

confusion_rows = [
    {
        "scope": scope,
        "model": model,
        "operation": operation,
        "source_char": source,
        "target_char": target,
        "count": count,
    }
    for (
        scope,
        model,
        operation,
        source,
        target,
    ), count in confusions.items()
]

confusion_df = pd.DataFrame(
    confusion_rows
)

# Normalize confusion counts by the number
# of occurrences of the source character
# in ground-truth strings.

opportunities = Counter()

for scope, frame in scopes.items():
    gt_texts = (
        frame.drop_duplicates("record_id")
        ["gt_normalized"]
    )

    counts = Counter()

    for text in gt_texts:
        counts.update(text)

    for char, count in counts.items():
        opportunities[
            (scope, char)
        ] = count

confusion_df["gt_source_occurrences"] = [
    opportunities.get(
        (scope, char),
        np.nan,
    )
    if char != "<EMPTY>"
    else np.nan
    for scope, char in zip(
        confusion_df["scope"],
        confusion_df["source_char"],
    )
]

confusion_df["per_100_source_occurrences"] = (
    100
    * confusion_df["count"]
    / confusion_df["gt_source_occurrences"]
)


heading("5. SAVE RESULTS")

severity_df = pd.DataFrame(severity_rows)
operation_df = pd.DataFrame(operation_rows)
distance_df = pd.DataFrame(distance_rows)
property_df = pd.DataFrame(property_rows)
common_df = pd.DataFrame(common_rows)

outputs = {
    "error_severity.csv": severity_df,
    "edit_operation_summary.csv": operation_df,
    "edit_distance_distribution.csv": distance_df,
    "text_property_metrics.csv": property_df,
    "common_wrong_comparisons.csv": common_df,
    "character_confusions.csv": confusion_df,
    "image_level_character_errors.csv": data,
}

for filename, frame in outputs.items():
    frame.to_csv(
        OUT / filename,
        index=False,
        encoding="utf-8-sig",
    )

    print(filename, len(frame))


heading("6. OVERALL ERROR SEVERITY")

print(
    severity_df.loc[
        severity_df["scope"].eq("full"),
        [
            "model",
            "n_wrong",
            "mean_ed_wrong",
            "mean_ned_wrong_pct",
            "one_edit_wrong_pct",
            "ned_ge_50_wrong_pct",
            "ned_eq_100_wrong_pct",
            "empty_prediction_count",
        ],
    ].round(3).to_string(index=False)
)


heading("7. ERROR OPERATION STRUCTURE")

full_ops = operation_df.loc[
    operation_df["scope"].eq("full")
]

print(
    full_ops.pivot(
        index="model",
        columns="operation",
        values="per_100_gt_chars",
    ).round(3).to_string()
)


heading("8. COMMON WRONG - MODERN MODELS")

print(
    common_df.loc[
        common_df["scope"].eq("full")
        & common_df["model_a"].ne("crnn")
        & common_df["model_b"].ne("crnn"),
        [
            "model_a",
            "model_b",
            "n_common_wrong",
            "mean_ned_a_pct",
            "mean_ned_b_pct",
            "delta_ned_pp",
            "delta_ned_ci_low",
            "delta_ned_ci_high",
        ],
    ].round(3).to_string(index=False)
)


heading("9. PARSEQ VS SVTRV2-S - COMMON ERRORS")

print(
    common_df.loc[
        common_df["model_a"].eq("parseq")
        & common_df["model_b"].eq("svtrv2-s"),
        [
            "scope",
            "n_common_wrong",
            "delta_ned_pp",
            "delta_ned_ci_low",
            "delta_ned_ci_high",
        ],
    ].round(3).to_string(index=False)
)


heading("10. TEXT LENGTH AND CHARACTER CONTENT")

for prop in [
    "length_group",
    "text_class",
    "adjacent_repeat",
]:
    subset = property_df.loc[
        property_df["scope"].eq("e1")
        & property_df["property"].eq(prop)
    ]

    print(f"\nProperty: {prop}")

    print(
        subset.pivot(
            index="value",
            columns="model",
            values="wa_pct",
        ).round(2).to_string()
    )

    print("\nGroup sizes:")

    print(
        subset.groupby("value")[
            "n_images"
        ].first().to_string()
    )


heading("11. MOST FREQUENT SUBSTITUTIONS")

for model in MODELS:
    print(f"\n{model}")

    top = confusion_df.loc[
        confusion_df["scope"].eq("full")
        & confusion_df["model"].eq(model)
        & confusion_df["operation"].eq("replace")
    ].nlargest(8, "count")

    print(
        top[[
            "source_char",
            "target_char",
            "count",
            "per_100_source_occurrences",
        ]].round(3).to_string(index=False)
    )


heading("12. FINAL AUDIT")

assert len(severity_df) == 50
assert len(operation_df) == 150
assert len(common_df) == 100

for scope, frame in scopes.items():
    expected_edits = int(
        frame["edit_distance"].sum()
    )

    actual_edits = int(
        confusion_df.loc[
            confusion_df["scope"].eq(scope),
            "count",
        ].sum()
    )

    assert expected_edits == actual_edits

assert sha256(DB) == db_hash

audit = {
    "stage": "04.5",
    "status": "ok",
    "predictions_analyzed": len(data),
    "bootstrap_iterations": N_BOOT,
    "seed": SEED,
    "severity_rows": len(severity_df),
    "operation_rows": len(operation_df),
    "common_wrong_rows": len(common_df),
    "confusion_rows": len(confusion_df),
    "database_unchanged": True,
    "database_sha256": db_hash,
    "output_hashes": {
        name: sha256(OUT / name)
        for name in outputs
    },
    "limitations": [
        "Edit operation decomposition uses RapidFuzz.",
        "Optimal character alignments may not be unique.",
        "Character confusion counts depend on alignment.",
        "Common-wrong subsets are model-dependent.",
        "Bootstrap intervals are pointwise.",
        "Text property comparisons are descriptive.",
        "Text properties may be confounded with datasets.",
        "NED equal to one does not necessarily mean empty output.",
        "Known degradation pairs are clustered.",
        "Unknown scene dependencies are not modeled.",
    ],
}

(OUT / "character_error_audit.json").write_text(
    json.dumps(
        audit,
        ensure_ascii=False,
        indent=2,
    ),
    encoding="utf-8",
)

print("Predictions:", len(data))
print("Edit decomposition: PASSED")
print("Confusion totals: PASSED")
print("Database unchanged: PASSED")

heading("STAGE 04.5 AUDIT PASSED")
