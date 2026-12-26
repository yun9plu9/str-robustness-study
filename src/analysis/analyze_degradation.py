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
OUT = BASE / "degradation"
DB = BASE / "analysis.sqlite"

OUT.mkdir(parents=True, exist_ok=True)

MODELS = [
    "crnn",
    "trba",
    "abinet",
    "parseq",
    "svtrv2-s",
]

MODERN = MODELS[1:]

N_BOOT = 10000
SEED = 42
ALPHA = 0.05
BATCH = 64

VARIANTS = {
    "LSTR": ("lit", "dark"),
    "TextZoom": ("HR", "LR"),
}

EXPECTED = {
    "LSTR": 6588,
    "TextZoom": 4371,
}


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


def holm(p):
    p = np.asarray(p, dtype=float)

    order = np.argsort(p)

    adjusted = np.maximum.accumulate(
        p[order] * (
            len(p) - np.arange(len(p))
        )
    )

    result = np.empty_like(p)
    result[order] = np.minimum(adjusted, 1)

    return result


def safe_div(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    return np.divide(
        a,
        b,
        out=np.full(
            np.broadcast_shapes(
                a.shape,
                b.shape,
            ),
            np.nan,
        ),
        where=b != 0,
    )


def ci(values):
    return np.nanquantile(
        values,
        [0.025, 0.975],
        axis=0,
    )


def exact_p(a, b):
    n = a + b

    return (
        binomtest(a, n, p=0.5).pvalue
        if n else 1.0
    )


heading("STAGE 04.3 - PAIRED DEGRADATION ANALYSIS")

db_hash = sha256(DB)

conn = sqlite3.connect(
    DB.as_uri() + "?mode=ro",
    uri=True,
)

data = pd.read_sql_query("""
    SELECT
        s.record_id,
        s.dataset_id,
        s.pair_id,
        s.variant,
        s.severity,
        s.gt_normalized,
        s.gt_length,
        p.predictor,
        p.exact_match,
        p.edit_distance,
        p.ned,
        p.pred_normalized
    FROM samples s
    JOIN predictions p
        ON s.record_id = p.record_id
    WHERE s.pair_id IS NOT NULL
      AND p.predictor IN (
        'crnn',
        'trba',
        'abinet',
        'parseq',
        'svtrv2-s'
      )
""", conn)

conn.close()

assert len(data) == 10959 * 2 * 5

transition_rows = []
comparison_rows = []
common_rows = []
recovery_rows = []
severity_rows = []

rng = np.random.default_rng(SEED)

metric_names = [
    "reference_wa",
    "degraded_wa",
    "wa_loss",
    "failure_rate",
    "retention_rate",
    "recovery_rate",
    "cer_increase",
    "ned_increase",
]


def calculate(t):
    # Shape: (..., model, statistic)
    #
    # 0: number of pairs
    # 1: reference correct
    # 2: degraded correct
    # 3: correct -> correct
    # 4: correct -> wrong
    # 5: wrong -> correct
    # 6: wrong -> wrong
    # 7: reference edit distance
    # 8: degraded edit distance
    # 9: GT length
    # 10: reference NED
    # 11: degraded NED

    n = t[..., 0]
    ref = t[..., 1]
    deg = t[..., 2]

    return 100 * np.stack([
        safe_div(ref, n),
        safe_div(deg, n),
        safe_div(ref - deg, n),
        safe_div(t[..., 4], ref),
        safe_div(t[..., 3], ref),
        safe_div(t[..., 5], n - ref),
        safe_div(
            t[..., 8] - t[..., 7],
            t[..., 9],
        ),
        safe_div(
            t[..., 11] - t[..., 10],
            n,
        ),
    ], axis=-1)


def bootstrap(stats):
    n, k, _ = stats.shape

    result = np.empty(
        (N_BOOT, k, len(metric_names)),
        dtype=float,
    )

    for start in range(0, N_BOOT, BATCH):
        stop = min(start + BATCH, N_BOOT)

        indices = rng.integers(
            0,
            n,
            size=(stop - start, n),
            dtype=np.int32,
        )

        totals = stats[indices].sum(axis=1)

        result[start:stop] = calculate(totals)

    return result


for dataset, (ref_variant, deg_variant) in (
    VARIANTS.items()
):
    heading(f"DATASET: {dataset}")

    ds = data.loc[
        data["dataset_id"].eq(dataset)
    ].copy()

    ref = ds.loc[
        ds["variant"].eq(ref_variant)
    ]

    deg = ds.loc[
        ds["variant"].eq(deg_variant)
    ]

    pair_ids = sorted(ref["pair_id"].unique())

    n = len(pair_ids)

    assert n == EXPECTED[dataset]
    assert set(pair_ids) == set(deg["pair_id"])


    def matrix(frame, field):
        table = frame.pivot(
            index="pair_id",
            columns="predictor",
            values=field,
        ).reindex(
            index=pair_ids,
            columns=MODELS,
        )

        assert not table.isna().any().any()

        return table.to_numpy()


    r = matrix(ref, "exact_match").astype(bool)
    d = matrix(deg, "exact_match").astype(bool)

    ref_ed = matrix(ref, "edit_distance")
    deg_ed = matrix(deg, "edit_distance")

    ref_ned = matrix(ref, "ned")
    deg_ned = matrix(deg, "ned")

    lengths = matrix(ref, "gt_length")

    assert np.array_equal(
        lengths,
        matrix(deg, "gt_length"),
    )

    cc = r & d
    cw = r & ~d
    wc = ~r & d
    ww = ~r & ~d

    assert np.all(
        cc.astype(int)
        + cw.astype(int)
        + wc.astype(int)
        + ww.astype(int)
        == 1
    )

    stats = np.stack([
        np.ones_like(r),
        r,
        d,
        cc,
        cw,
        wc,
        ww,
        ref_ed,
        deg_ed,
        lengths,
        ref_ned,
        deg_ned,
    ], axis=-1).astype(float)

    point = calculate(stats.sum(axis=0))
    boot = bootstrap(stats)

    low, high = ci(boot)

    print("Pairs:", n)

    for i, model in enumerate(MODELS):
        row = {
            "dataset": dataset,
            "model": model,
            "n_pairs": n,
            "correct_correct": int(cc[:, i].sum()),
            "correct_wrong": int(cw[:, i].sum()),
            "wrong_correct": int(wc[:, i].sum()),
            "wrong_wrong": int(ww[:, i].sum()),
            "degradation_mcnemar_p": exact_p(
                int(cw[:, i].sum()),
                int(wc[:, i].sum()),
            ),
        }

        for j, metric in enumerate(metric_names):
            row[f"{metric}_pct"] = point[i, j]
            row[f"{metric}_ci_low"] = low[i, j]
            row[f"{metric}_ci_high"] = high[i, j]

        transition_rows.append(row)

    # Common-correct subsets.
    #
    # Compare retention on exactly the same pairs.

    common_masks = {
        "all_five_models": r.all(axis=1),
        "four_modern_models": r[:, 1:].all(axis=1),
    }

    for scope, mask in common_masks.items():
        selected_models = (
            MODELS
            if scope == "all_five_models"
            else MODERN
        )

        cols = [
            MODELS.index(model)
            for model in selected_models
        ]

        selected = d[mask][:, cols]

        common_n = int(mask.sum())

        assert common_n > 0

        boot_retention = np.empty(
            (N_BOOT, len(cols)),
            dtype=float,
        )

        for start in range(0, N_BOOT, BATCH):
            stop = min(start + BATCH, N_BOOT)

            indices = rng.integers(
                0,
                common_n,
                size=(stop - start, common_n),
                dtype=np.int32,
            )

            boot_retention[start:stop] = (
                selected[indices].mean(axis=1) * 100
            )

        lo, hi = ci(boot_retention)

        for j, model in enumerate(selected_models):
            common_rows.append({
                "dataset": dataset,
                "scope": scope,
                "model": model,
                "n_pairs": common_n,
                "retained": int(selected[:, j].sum()),
                "retention_pct": (
                    selected[:, j].mean() * 100
                ),
                "ci_low": lo[j],
                "ci_high": hi[j],
            })

        print(
            f"{scope}: "
            f"{common_n} initially correct pairs"
        )

    # Direct comparisons of degradation loss.
    #
    # Loss per pair:
    # +1 = correct -> wrong
    #  0 = unchanged correctness
    # -1 = wrong -> correct

    loss = r.astype(int) - d.astype(int)

    for a, b in itertools.combinations(
        range(len(MODELS)),
        2,
    ):
        delta = loss[:, a] - loss[:, b]

        # Paired sign-flip randomization test.
        #
        # Differences have magnitude 0, 1, or 2.
        # Binomial sampling is equivalent to
        # independently flipping their signs.

        n1 = int((np.abs(delta) == 1).sum())
        n2 = int((np.abs(delta) == 2).sum())

        observed = abs(int(delta.sum()))

        n_perm = 100000

        simulated = (
            2 * rng.binomial( n1, 0.5, n_perm)
            - n1
            + 2 * (
                2 * rng.binomial(n2, 0.5, n_perm)
                - n2
            )
        )

        p_perm = (
            1 + np.sum(
                np.abs(simulated) >= observed
            )
        ) / (n_perm + 1)

        # Both models initially correct:
        # identical starting conditions.

        common = r[:, a] & r[:, b]

        da = d[common, a]
        db = d[common, b]

        a_only = int((da & ~db).sum())
        b_only = int((~da & db).sum())

        common_delta = (
            da.mean() - db.mean()
        ) * 100

        common_diff = (
            da.astype(int) - db.astype(int)
        )

        common_boot = np.empty(
            N_BOOT,
            dtype=float,
        )

        for start in range(0, N_BOOT, BATCH):
            stop = min(start + BATCH, N_BOOT)

            indices = rng.integers(
                0,
                len(common_diff),
                size=(
                    stop - start,
                    len(common_diff),
                ),
                dtype=np.int32,
            )

            common_boot[start:stop] = (
                common_diff[indices].mean(axis=1)
                * 100
            )

        common_lo, common_hi = ci(common_boot)

        row = {
            "dataset": dataset,
            "model_a": MODELS[a],
            "model_b": MODELS[b],
            "n_pairs": n,
            "loss_permutation_p": p_perm,
            "common_correct_n": int(common.sum()),
            "common_a_only_retained": a_only,
            "common_b_only_retained": b_only,
            "common_retention_delta_pp": common_delta,
            "common_retention_ci_low": common_lo,
            "common_retention_ci_high": common_hi,
            "common_retention_mcnemar_p": exact_p(
                a_only,
                b_only,
            ),
        }

        for j, metric in enumerate(metric_names):
            diff_boot = boot[:, a, j] - boot[:, b, j]
            lo, hi = ci(diff_boot)

            row[f"delta_{metric}_pp"] = (
                point[a, j] - point[b, j]
            )

            row[f"delta_{metric}_ci_low"] = lo
            row[f"delta_{metric}_ci_high"] = hi

        comparison_rows.append(row)

    # Severity analysis.
    # TextZoom severity groups are not paired
    # with each other, only HR/LR within each group.

    meta = (
        ref.drop_duplicates("pair_id")
        .set_index("pair_id")
        .reindex(pair_ids)
    )

    if dataset == "TextZoom":
        for severity in sorted(
            meta["severity"].dropna().unique()
        ):
            mask = meta["severity"].eq(
                severity
            ).to_numpy()

            group_point = calculate(
                stats[mask].sum(axis=0)
            )

            for i, model in enumerate(MODELS):
                row = {
                    "dataset": dataset,
                    "severity": severity,
                    "model": model,
                    "n_pairs": int(mask.sum()),
                }

                for j, metric in enumerate(metric_names):
                    row[f"{metric}_pct"] = (
                        group_point[i, j]
                    )

                severity_rows.append(row)

    # Preserve all unexpected recoveries
    # for subsequent qualitative inspection.

    ref_text = matrix(ref, "pred_normalized")
    deg_text = matrix(deg, "pred_normalized")
    gt = matrix(ref, "gt_normalized")

    ref_ids = matrix(ref, "record_id")
    deg_ids = matrix(deg, "record_id")

    for i, model in enumerate(MODELS):
        for j in np.flatnonzero(wc[:, i]):
            recovery_rows.append({
                "dataset": dataset,
                "pair_id": pair_ids[j],
                "model": model,
                "severity": meta.iloc[j]["severity"],
                "reference_record_id": ref_ids[j, i],
                "degraded_record_id": deg_ids[j, i],
                "ground_truth": gt[j, i],
                "reference_prediction": ref_text[j, i],
                "degraded_prediction": deg_text[j, i],
                "reference_edit_distance": ref_ed[j, i],
                "degraded_edit_distance": deg_ed[j, i],
            })

    print("Bootstrap: PASSED")
    print("Pairwise comparisons: PASSED")


heading("MULTIPLE TEST CORRECTION")

transitions = pd.DataFrame(transition_rows)
comparisons = pd.DataFrame(comparison_rows)
common_df = pd.DataFrame(common_rows)
recoveries = pd.DataFrame(recovery_rows)
severity_df = pd.DataFrame(severity_rows)

transitions["degradation_p_holm"] = holm(
    transitions["degradation_mcnemar_p"]
)

comparisons["loss_permutation_p_holm"] = holm(
    comparisons["loss_permutation_p"]
)

comparisons["common_retention_p_holm"] = holm(
    comparisons["common_retention_mcnemar_p"]
)

heading("SAVE RESULTS")

outputs = {
    "degradation_transitions.csv": transitions,
    "degradation_model_comparisons.csv": comparisons,
    "common_correct_retention.csv": common_df,
    "degradation_recovery_cases.csv": recoveries,
    "textzoom_severity_transitions.csv": severity_df,
}

for filename, frame in outputs.items():
    frame.to_csv(
        OUT / filename,
        index=False,
        encoding="utf-8-sig",
    )

    print(filename, len(frame))


heading("1. DEGRADATION TRANSITIONS")

print(
    transitions[[
        "dataset",
        "model",
        "reference_wa_pct",
        "degraded_wa_pct",
        "wa_loss_pct",
        "correct_wrong",
        "wrong_correct",
        "failure_rate_pct",
        "recovery_rate_pct",
    ]].round(3).to_string(index=False)
)


heading("2. COMMON-CORRECT RETENTION")

print(
    common_df.round(3).to_string(index=False)
)


heading("3. MODERN MODEL LOSS COMPARISONS")

modern = comparisons.loc[
    comparisons["model_a"].ne("crnn")
    & comparisons["model_b"].ne("crnn")
]

print(
    modern[[
        "dataset",
        "model_a",
        "model_b",
        "delta_wa_loss_pp",
        "delta_wa_loss_ci_low",
        "delta_wa_loss_ci_high",
        "loss_permutation_p_holm",
        "common_retention_delta_pp",
        "common_retention_p_holm",
    ]].round(5).to_string(index=False)
)


heading("4. TEXTZOOM SEVERITY")

print(
    severity_df[[
        "severity",
        "model",
        "n_pairs",
        "reference_wa_pct",
        "degraded_wa_pct",
        "wa_loss_pct",
        "failure_rate_pct",
        "recovery_rate_pct",
    ]].round(3).to_string(index=False)
)


heading("5. UNEXPECTED RECOVERIES")

print(
    recoveries.groupby(
        ["dataset", "model"]
    ).size().to_string()
)


heading("6. FINAL AUDIT")

assert len(transitions) == 10
assert len(comparisons) == 20
assert len(common_df) == 18

assert len(recoveries) == int(
    transitions["wrong_correct"].sum()
)

assert np.all(
    transitions["correct_correct"]
    + transitions["correct_wrong"]
    + transitions["wrong_correct"]
    + transitions["wrong_wrong"]
    == transitions["n_pairs"]
)

assert sha256(DB) == db_hash

audit = {
    "stage": "04.3",
    "status": "ok",
    "n_pairs": 10959,
    "datasets": EXPECTED,
    "bootstrap_iterations": N_BOOT,
    "permutation_iterations": 100000,
    "seed": SEED,
    "alpha": ALPHA,
    "transition_rows": len(transitions),
    "comparison_rows": len(comparisons),
    "common_correct_rows": len(common_df),
    "recovery_cases": len(recoveries),
    "severity_rows": len(severity_df),
    "database_unchanged": True,
    "database_sha256": db_hash,
    "output_hashes": {
        name: sha256(OUT / name)
        for name in outputs
    },
    "limitations": [
        "Common-correct subsets are selected by model performance.",
        "Pairwise common-correct subsets differ between model pairs.",
        "Recovery after degradation does not establish a causal mechanism.",
        "Sign-flip tests assume exchangeability under the null.",
        "Bootstrap intervals are pointwise.",
        "Unknown scene-level dependencies are not modeled.",
        "TextZoom severity results are descriptive.",
    ],
}

(OUT / "degradation_audit.json").write_text(
    json.dumps(
        audit,
        ensure_ascii=False,
        indent=2,
    ),
    encoding="utf-8",
)

print("Transition rows:", len(transitions))
print("Model comparisons:", len(comparisons))
print("Recovery cases:", len(recoveries))
print("Database unchanged: PASSED")

heading("STAGE 04.3 AUDIT PASSED")
