import hashlib
import itertools
import json
import sqlite3
import string
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd

from scipy.stats import binomtest
from rapidfuzz.distance import Levenshtein


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "results" / "statistical_analysis"
OUT = BASE / "decoding"
DB = BASE / "analysis.sqlite"

OUT.mkdir(parents=True, exist_ok=True)

MODES = [
    "nar",
    "ar",
    "ar_refine",
]

MODE_MAP = {
    "parseq_nar": "nar",
    "parseq_ar": "ar",
    "parseq": "ar_refine",
}

COMPARISONS = [
    (0, 1),
    (1, 2),
    (0, 2),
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


def holm(values):
    p = np.asarray(values, dtype=float)

    order = np.argsort(p)

    adjusted = np.maximum.accumulate(
        p[order] * (
            len(p) - np.arange(len(p))
        )
    )

    result = np.empty_like(p)
    result[order] = np.minimum(adjusted, 1)

    return result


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


heading("STAGE 04.6 - PARSEQ DECODING ANALYSIS")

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
        pred_raw,
        pred_normalized,
        exact_match,
        edit_distance,
        ned
    FROM predictions
    WHERE predictor IN (
        'parseq_nar',
        'parseq_ar',
        'parseq'
    )
""", conn)

empty_data = pd.read_sql_query("""
    SELECT
        s.record_id,
        s.dataset_id,
        s.factor,
        s.variant,
        s.gt_normalized,
        p.predictor,
        p.pred_raw,
        p.pred_normalized
    FROM samples s
    JOIN predictions p
        ON s.record_id = p.record_id
    WHERE p.pred_normalized = ''
""", conn)

conn.close()

assert len(samples) == 33675
assert len(predictions) == 101025

samples = samples.set_index("record_id")

predictions["mode"] = (
    predictions["predictor"].map(MODE_MAP)
)

assert predictions["mode"].notna().all()

samples["text_class"] = (
    samples["gt_normalized"].map(text_class)
)

samples["length_group"] = (
    samples["gt_length"].map(length_group)
)

samples["adjacent_repeat"] = (
    samples["gt_normalized"].map(
        lambda text: any(
            a == b
            for a, b in zip(text, text[1:])
        )
    )
)


def matrix(field):
    table = predictions.pivot(
        index="record_id",
        columns="mode",
        values=field,
    ).reindex(
        index=samples.index,
        columns=MODES,
    )

    assert not table.isna().any().any()

    return table.to_numpy()


correct = matrix("exact_match").astype(bool)
edits = matrix("edit_distance").astype(float)
ned = matrix("ned").astype(float)

texts = matrix("pred_normalized")
raw_texts = matrix("pred_raw")

lengths = samples["gt_length"].to_numpy(
    dtype=float
)

e1_mask = samples["variant"].isin(
    ["single", "dark", "LR"]
).to_numpy()

assert int(e1_mask.sum()) == 22716


heading("1. BUILD ANALYTICAL SCOPES")

scopes = {
    "full": np.ones(
        len(samples),
        dtype=bool,
    ),
    "e1": e1_mask,
}

for property_name in [
    "factor",
    "length_group",
    "text_class",
    "adjacent_repeat",
]:
    values = samples.loc[
        e1_mask,
        property_name,
    ].unique()

    for value in sorted(values):
        scopes[f"{property_name}:{value}"] = (
            e1_mask
            & samples[property_name]
                .eq(value).to_numpy()
        )

for name, mask in scopes.items():
    print(f"{name:38s} N={mask.sum():6d}")


def cluster_statistics(mask):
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

    n_clusters = len(unique_keys)

    data = np.column_stack([
        np.ones(mask.sum()),
        lengths[mask],
        correct[mask],
        edits[mask],
        ned[mask],
    ]).astype(float)

    grouped = np.zeros(
        (n_clusters, data.shape[1]),
        dtype=float,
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

    wa = totals[..., 2:5] / n
    cer = totals[..., 5:8] / chars
    ned_value = totals[..., 8:11] / n

    return np.stack(
        [wa, cer, ned_value],
        axis=-1,
    ) * 100


def bootstrap(grouped):
    n_clusters = len(grouped)

    patterns, counts = np.unique(
        grouped,
        axis=0,
        return_counts=True,
    )

    probabilities = counts / n_clusters

    result = np.empty(
        (N_BOOT, 3, 3),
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
            calculate_metrics(totals)
        )

    return result


heading("2. PAIRED DECODING COMPARISONS")

metric_rows = []
transition_rows = []

boot_effects = {}

for scope, mask in scopes.items():
    n = int(mask.sum())

    grouped = cluster_statistics(mask)

    n_clusters = len(grouped)

    point = calculate_metrics(
        grouped.sum(axis=0)
    )

    boot = bootstrap(grouped)

    low, high = np.quantile(
        boot,
        [0.025, 0.975],
        axis=0,
    )

    for i, mode in enumerate(MODES):
        row = {
            "scope": scope,
            "mode": mode,
            "n_images": n,
            "n_clusters": n_clusters,
        }

        for j, metric in enumerate(
            ["wa", "cer", "ned"]
        ):
            row[f"{metric}_pct"] = point[i, j]
            row[f"{metric}_ci_low"] = low[i, j]
            row[f"{metric}_ci_high"] = high[i, j]

        metric_rows.append(row)

    for a, b in COMPARISONS:
        ca = correct[mask, a]
        cb = correct[mask, b]

        fixed = int((~ca & cb).sum())
        spoiled = int((ca & ~cb).sum())

        both_correct = int(
            (ca & cb).sum()
        )

        both_wrong = int(
            (~ca & ~cb).sum()
        )

        ed_a = edits[mask, a]
        ed_b = edits[mask, b]

        ned_a = ned[mask, a]
        ned_b = ned[mask, b]

        effect = point[b] - point[a]
        boot_diff = boot[:, b] - boot[:, a]

        boot_effects[
            (scope, MODES[a], MODES[b])
        ] = boot_diff

        lo, hi = np.quantile(
            boot_diff,
            [0.025, 0.975],
            axis=0,
        )

        p_value = np.nan

        if n_clusters == n:
            discordant = fixed + spoiled

            p_value = (
                binomtest(
                    fixed,
                    discordant,
                    p=0.5,
                ).pvalue
                if discordant
                else 1.0
            )

        row = {
            "scope": scope,
            "from_mode": MODES[a],
            "to_mode": MODES[b],
            "n_images": n,
            "n_clusters": n_clusters,
            "both_correct": both_correct,
            "fixed": fixed,
            "spoiled": spoiled,
            "both_wrong": both_wrong,
            "changed_predictions": int(
                (
                    texts[mask, a]
                    != texts[mask, b]
                ).sum()
            ),
            "ed_improved": int(
                (ed_b < ed_a).sum()
            ),
            "ed_worsened": int(
                (ed_b > ed_a).sum()
            ),
            "ed_unchanged": int(
                (ed_b == ed_a).sum()
            ),
            "ned_improved": int(
                (ned_b < ned_a).sum()
            ),
            "ned_worsened": int(
                (ned_b > ned_a).sum()
            ),
            "both_wrong_ed_improved": int(
                (
                    ~ca & ~cb
                    & (ed_b < ed_a)
                ).sum()
            ),
            "both_wrong_ed_worsened": int(
                (
                    ~ca & ~cb
                    & (ed_b > ed_a)
                ).sum()
            ),
            "mcnemar_p": p_value,
        }

        for j, metric in enumerate(
            ["wa", "cer", "ned"]
        ):
            row[f"delta_{metric}_pp"] = effect[j]
            row[f"delta_{metric}_ci_low"] = lo[j]
            row[f"delta_{metric}_ci_high"] = hi[j]

        assert (
            fixed
            + spoiled
            + both_correct
            + both_wrong
            == n
        )

        assert np.isclose(
            effect[0],
            100 * (fixed - spoiled) / n,
        )

        transition_rows.append(row)

    print(
        f"{scope:38s} BOOTSTRAP OK",
        flush=True,
    )


heading("3. MULTIPLE TEST CORRECTION")

metrics_df = pd.DataFrame(metric_rows)
transitions = pd.DataFrame(transition_rows)

transitions["test_family"] = (
    transitions["scope"].map(
        lambda x: (
            x.split(":")[0]
            if ":" in x
            else x
        )
    )
)

transitions["mcnemar_p_holm"] = np.nan

for family in transitions["test_family"].unique():
    mask = (
        transitions["test_family"].eq(family)
        & transitions["mcnemar_p"].notna()
    )

    if mask.any():
        transitions.loc[
            mask,
            "mcnemar_p_holm",
        ] = holm(
            transitions.loc[mask, "mcnemar_p"]
        )

        print(f"{family}: {mask.sum()} tests")


heading("4. EXPLORATORY EFFECT HETEROGENEITY")

interaction_rows = []

for family in [
    "factor",
    "length_group",
    "text_class",
    "adjacent_repeat",
]:
    groups = [
        scope
        for scope in scopes
        if scope.startswith(family + ":")
    ]

    for group_a, group_b in itertools.combinations(
        groups,
        2,
    ):
        for a, b in COMPARISONS:
            mode_a = MODES[a]
            mode_b = MODES[b]

            boot_a = boot_effects[
                (group_a, mode_a, mode_b)
            ]

            boot_b = boot_effects[
                (group_b, mode_a, mode_b)
            ]

            diff = boot_a[:, 0] - boot_b[:, 0]

            lo, hi = np.quantile(
                diff,
                [0.025, 0.975],
            )

            def effect_for(scope):
                return transitions.loc[
                    transitions["scope"].eq(scope)
                    & transitions["from_mode"].eq(mode_a)
                    & transitions["to_mode"].eq(mode_b),
                    "delta_wa_pp",
                ].iloc[0]

            interaction_rows.append({
                "family": family,
                "group_a": group_a,
                "group_b": group_b,
                "from_mode": mode_a,
                "to_mode": mode_b,
                "interaction_wa_pp": (
                    effect_for(group_a)
                    - effect_for(group_b)
                ),
                "ci_low": lo,
                "ci_high": hi,
            })

interactions = pd.DataFrame(
    interaction_rows
)


heading("5. ANALYZE CHARACTER ERROR CHANGES")

operation_rows = []
zero_rows = []
zero_cases = []

ground_truth = (
    samples["gt_normalized"].to_numpy()
)

factors = samples["factor"].to_numpy()
datasets = samples["dataset_id"].to_numpy()

op_arrays = np.zeros(
    (len(samples), 3, 3),
    dtype=np.int32,
)

zero_substitutions = np.zeros(
    (len(samples), 3),
    dtype=np.int32,
)

zero_insertions = np.zeros(
    (len(samples), 3),
    dtype=np.int32,
)

zero_sources = Counter()

for i, gt in enumerate(ground_truth):
    for j, mode in enumerate(MODES):
        pred = texts[i, j]

        operations = Levenshtein.editops(
            gt,
            pred,
        )

        assert len(operations) == edits[i, j]

        for op in operations:
            if op.tag == "replace":
                op_arrays[i, j, 0] += 1

                source = gt[op.src_pos]
                target = pred[op.dest_pos]

                if target == "0":
                    zero_substitutions[i, j] += 1

                    zero_sources[
                        (mode, source)
                    ] += 1

            elif op.tag == "delete":
                op_arrays[i, j, 1] += 1

            elif op.tag == "insert":
                op_arrays[i, j, 2] += 1

                if pred[op.dest_pos] == "0":
                    zero_insertions[i, j] += 1

        if (
            zero_substitutions[i, j]
            or zero_insertions[i, j]
        ):
            zero_cases.append({
                "record_id": samples.index[i],
                "dataset": datasets[i],
                "factor": factors[i],
                "mode": mode,
                "ground_truth": gt,
                "prediction": pred,
                "raw_prediction": raw_texts[i, j],
                "zero_substitutions": int(
                    zero_substitutions[i, j]
                ),
                "zero_insertions": int(
                    zero_insertions[i, j]
                ),
                "gt_contains_zero": "0" in gt,
                "prediction_contains_00": (
                    "00" in pred
                ),
            })

assert np.array_equal(
    op_arrays.sum(axis=2),
    edits,
)

zero_scope_masks = dict(scopes)

for dataset in sorted(
    samples["dataset_id"].unique()
):
    zero_scope_masks[f"dataset:{dataset}"] = (
        samples["dataset_id"].eq(dataset)
        .to_numpy()
    )

for scope, mask in zero_scope_masks.items():
    n = int(mask.sum())
    chars = lengths[mask].sum()

    gt_subset = ground_truth[mask]

    for j, mode in enumerate(MODES):
        for k, operation in enumerate(
            ["substitution", "deletion", "insertion"]
        ):
            count = int(
                op_arrays[mask, j, k].sum()
            )

            operation_rows.append({
                "scope": scope,
                "mode": mode,
                "operation": operation,
                "count": count,
                "per_100_gt_chars": (
                    100 * count / chars
                ),
            })

        pred_subset = texts[mask, j]

        unexpected_zero = np.array([
            "0" in pred and "0" not in gt
            for gt, pred in zip(
                gt_subset,
                pred_subset,
            )
        ])

        zero_rows.append({
            "scope": scope,
            "mode": mode,
            "n_images": n,
            "zero_substitutions": int(
                zero_substitutions[mask, j].sum()
            ),
            "zero_insertions": int(
                zero_insertions[mask, j].sum()
            ),
            "unexpected_zero_predictions": int(
                unexpected_zero.sum()
            ),
            "unexpected_zero_pct": (
                100 * unexpected_zero.mean()
            ),
            "predictions_containing_00": int(
                sum(
                    "00" in pred
                    for pred in pred_subset
                )
            ),
        })

operations_df = pd.DataFrame(operation_rows)
zero_df = pd.DataFrame(zero_rows)
zero_cases_df = pd.DataFrame(zero_cases)

zero_sources_df = pd.DataFrame([
    {
        "mode": mode,
        "source_char": source,
        "target_char": "0",
        "count": count,
    }
    for (mode, source), count in (
        zero_sources.items()
    )
])


heading("6. EMPTY PREDICTION DIAGNOSTICS")

empty_data["raw_is_empty"] = (
    empty_data["pred_raw"].eq("")
)

empty_data["raw_is_whitespace"] = (
    empty_data["pred_raw"].str.strip().eq("")
    & ~empty_data["raw_is_empty"]
)

empty_data["removed_by_normalization"] = (
    ~empty_data["raw_is_empty"]
    & ~empty_data["raw_is_whitespace"]
)

empty_summary = empty_data.groupby(
    "predictor"
).agg(
    normalized_empty=("record_id", "size"),
    raw_empty=("raw_is_empty", "sum"),
    whitespace_only=("raw_is_whitespace", "sum"),
    removed_by_normalization=(
        "removed_by_normalization",
        "sum",
    ),
).reset_index()

print(
    empty_summary.to_string(index=False)
)


heading("7. SAVE DECODING TRANSITION CASES")

cases = samples.reset_index().copy()

for i, mode in enumerate(MODES):
    cases[f"{mode}_prediction"] = texts[:, i]
    cases[f"{mode}_correct"] = correct[:, i]
    cases[f"{mode}_ed"] = edits[:, i]
    cases[f"{mode}_ned"] = ned[:, i]

    cases[f"{mode}_zero_substitutions"] = (
        zero_substitutions[:, i]
    )

    cases[f"{mode}_zero_insertions"] = (
        zero_insertions[:, i]
    )

for a, b in COMPARISONS:
    name = f"{MODES[a]}_to_{MODES[b]}"

    cases[f"{name}_transition"] = np.select(
        [
            correct[:, a] & correct[:, b],
            correct[:, a] & ~correct[:, b],
            ~correct[:, a] & correct[:, b],
        ],
        [
            "correct_correct",
            "correct_wrong",
            "wrong_correct",
        ],
        default="wrong_wrong",
    )

    cases[f"{name}_delta_ed"] = (
        edits[:, b] - edits[:, a]
    )

changed_cases = cases.loc[
    (
        texts[:, 0] != texts[:, 1]
    )
    | (
        texts[:, 1] != texts[:, 2]
    )
].copy()


heading("8. SAVE OUTPUTS")

outputs = {
    "decoding_metrics.csv": metrics_df,
    "decoding_transitions.csv": transitions,
    "decoding_interactions_exploratory.csv": interactions,
    "decoding_edit_operations.csv": operations_df,
    "decoding_zero_diagnostics.csv": zero_df,
    "decoding_zero_sources.csv": zero_sources_df,
    "decoding_zero_cases.csv": zero_cases_df,
    "decoding_changed_cases.csv": changed_cases,
    "empty_prediction_summary.csv": empty_summary,
    "empty_prediction_cases.csv": empty_data,
}

for filename, frame in outputs.items():
    frame.to_csv(
        OUT / filename,
        index=False,
        encoding="utf-8-sig",
    )

    print(filename, len(frame))


heading("9. OVERALL DECODING EFFECTS")

columns = [
    "scope",
    "from_mode",
    "to_mode",
    "fixed",
    "spoiled",
    "delta_wa_pp",
    "delta_wa_ci_low",
    "delta_wa_ci_high",
    "delta_cer_pp",
    "delta_ned_pp",
    "mcnemar_p_holm",
]

print(
    transitions.loc[
        transitions["scope"].isin(["full", "e1"]),
        columns,
    ].round(5).to_string(index=False)
)


heading("10. FACTOR-SPECIFIC DECODING EFFECTS")

print(
    transitions.loc[
        transitions["scope"].str.startswith(
            "factor:"
        ),
        [
            "scope",
            "from_mode",
            "to_mode",
            "fixed",
            "spoiled",
            "delta_wa_pp",
            "mcnemar_p_holm",
        ],
    ].round(5).to_string(index=False)
)


heading("11. TEXT PROPERTY EFFECTS")

for family in [
    "length_group",
    "text_class",
    "adjacent_repeat",
]:
    print(f"\n{family}")

    selected = transitions.loc[
        transitions["scope"].str.startswith(
            family + ":"
        )
    ]

    print(
        selected[[
            "scope",
            "from_mode",
            "to_mode",
            "n_images",
            "delta_wa_pp",
            "delta_wa_ci_low",
            "delta_wa_ci_high",
            "mcnemar_p_holm",
        ]].round(5).to_string(index=False)
    )


heading("12. CHANGES BEYOND EXACT MATCH")

print(
    transitions.loc[
        transitions["scope"].eq("full"),
        [
            "from_mode",
            "to_mode",
            "changed_predictions",
            "ed_improved",
            "ed_worsened",
            "both_wrong_ed_improved",
            "both_wrong_ed_worsened",
        ],
    ].to_string(index=False)
)


heading("13. ZERO CHARACTER DIAGNOSTICS")

print(
    zero_df.loc[
        zero_df["scope"].eq("full")
        | zero_df["scope"].str.startswith(
            "dataset:"
        )
    ].round(3).to_string(index=False)
)

print("\nMost frequent substitutions into zero:")

for mode in MODES:
    print(f"\n{mode}")

    print(
        zero_sources_df.loc[
            zero_sources_df["mode"].eq(mode)
        ].nlargest(
            10,
            "count",
        ).to_string(index=False)
    )


heading("14. LARGEST EXPLORATORY INTERACTIONS")

top = interactions.assign(
    abs_effect=lambda df: (
        df["interaction_wa_pp"].abs()
    )
).sort_values(
    "abs_effect",
    ascending=False,
).head(15)

print(
    top.drop(
        columns="abs_effect"
    ).round(3).to_string(index=False)
)


heading("15. FINAL AUDIT")

assert len(metrics_df) == len(scopes) * 3
assert len(transitions) == len(scopes) * 3

assert int(
    correct[:, 2].sum()
) == 26476

assert int(
    correct[:, 1].sum()
) == 26292

assert int(
    correct[:, 0].sum()
) == 25455

assert int(
    zero_substitutions.sum()
) == int(
    zero_sources_df["count"].sum()
)

assert sha256(DB) == db_hash

audit = {
    "stage": "04.6",
    "status": "ok",
    "n_images": len(samples),
    "n_predictions": len(predictions),
    "modes": MODES,
    "bootstrap_iterations": N_BOOT,
    "seed": SEED,
    "scopes": len(scopes),
    "metric_rows": len(metrics_df),
    "transition_rows": len(transitions),
    "interaction_rows": len(interactions),
    "changed_cases": len(changed_cases),
    "zero_error_cases": len(zero_cases_df),
    "database_unchanged": True,
    "database_sha256": db_hash,
    "output_hashes": {
        name: sha256(OUT / name)
        for name in outputs
    },
    "limitations": [
        "NAR does not imply absence of learned language context.",
        "Comparisons use the same checkpoint and images.",
        "Text properties may be confounded with datasets.",
        "Factor interactions are exploratory and unadjusted.",
        "Bootstrap intervals are pointwise.",
        "Known degradation pairs are clustered.",
        "Character alignments may not be unique.",
        "Zero-character diagnostics do not establish causality.",
        "Unknown scene dependencies are not modeled.",
    ],
}

(OUT / "decoding_audit.json").write_text(
    json.dumps(
        audit,
        ensure_ascii=False,
        indent=2,
    ),
    encoding="utf-8",
)

print("Predictions:", len(predictions))
print("Scopes:", len(scopes))
print("Transition rows:", len(transitions))
print("Character decomposition: PASSED")
print("Database unchanged: PASSED")

heading("STAGE 04.6 AUDIT PASSED")
