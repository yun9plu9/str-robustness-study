import hashlib
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import spearmanr

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "results" / "statistical_analysis"
OUT = BASE / "brightness"
DATASETS = ROOT / "datasets"
DB = BASE / "analysis.sqlite"

OUT.mkdir(parents=True, exist_ok=True)

MODES = {
    "parseq_nar": "NAR",
    "parseq_ar": "AR",
    "parseq": "AR+refinement",
}

db_hash = hashlib.sha256(
    DB.read_bytes()
).hexdigest()

print("=" * 72)
print("LSTR BRIGHTNESS AND ZERO ERROR ANALYSIS")
print("=" * 72)

conn = sqlite3.connect(
    DB.as_uri() + "?mode=ro",
    uri=True,
)

samples = pd.read_sql_query("""
    SELECT
        record_id,
        pair_id,
        variant,
        gt_normalized,
        gt_length,
        image_ref
    FROM samples
    WHERE dataset_id = 'LSTR'
    ORDER BY record_id
""", conn).set_index("record_id")

predictions = pd.read_sql_query("""
    SELECT
        p.record_id,
        p.predictor,
        p.pred_normalized,
        p.exact_match,
        p.ned
    FROM predictions p
    JOIN samples s
        ON p.record_id = s.record_id
    WHERE s.dataset_id = 'LSTR'
      AND p.predictor IN (
          'parseq_nar',
          'parseq_ar',
          'parseq'
      )
""", conn)

conn.close()

assert len(samples) == 13176
assert len(predictions) == 13176 * 3

print("\n1. MEASURING IMAGE PROPERTIES")

rows = []

for i, (rid, row) in enumerate(
    samples.iterrows(), start=1
):
    ref = json.loads(row["image_ref"])

    assert ref["type"] == "file"

    path = DATASETS / ref["path"]

    with Image.open(path) as image:
        gray = np.asarray(
            image.convert("L"),
            dtype=np.float64,
        ) / 255.0

    rows.append({
        "record_id": rid,
        "mean_brightness": gray.mean(),
        "median_brightness": np.median(gray),
        "contrast_std": gray.std(),
        "p05": np.percentile(gray, 5),
        "p95": np.percentile(gray, 95),
        "contrast_p95_p05":
            np.percentile(gray, 95)
            - np.percentile(gray, 5),
        "near_black_pct":
            100 * np.mean(gray <= 10 / 255),
        "width": gray.shape[1],
        "height": gray.shape[0],
    })

    if i % 2000 == 0:
        print(f"Processed {i}/{len(samples)}")

properties = pd.DataFrame(rows).set_index(
    "record_id"
)

data = samples.join(properties)

assert len(data) == 13176
assert not properties.isna().any().any()

for predictor, mode in MODES.items():
    part = predictions.loc[
        predictions["predictor"].eq(predictor)
    ].set_index("record_id")

    data[mode + "_prediction"] = (
        part["pred_normalized"]
    )

    data[mode + "_correct"] = (
        part["exact_match"]
    )

    data[mode + "_ned"] = part["ned"]

    data[mode + "_unexpected_zero"] = (
        ~data["gt_normalized"].str.contains(
            "0", regex=False
        )
        & data[mode + "_prediction"].str.contains(
            "0", regex=False
        )
    ).astype(int)

assert not data.isna().any().any()

print("\n2. IMAGE PROPERTY DISTRIBUTIONS")

print(data.groupby("variant")[
    [
        "mean_brightness",
        "contrast_std",
        "contrast_p95_p05",
        "near_black_pct",
    ]
].agg(
    ["mean", "median"]
).to_string())

dark = data.loc[
    data["variant"].eq("dark")
].copy()

assert len(dark) == 6588

eligible = dark.loc[
    ~dark["gt_normalized"].str.contains(
        "0", regex=False
    )
].copy()

assert len(eligible) == 6450

print("\n3. BRIGHTNESS AND CONTRAST GROUPS")

FEATURES = [
    "mean_brightness",
    "contrast_std",
    "contrast_p95_p05",
]

group_rows = []

for feature in FEATURES:
    eligible["group"] = pd.qcut(
        eligible[feature],
        q=5,
        duplicates="drop",
    )

    for i, (_, group) in enumerate(
        eligible.groupby(
            "group",
            observed=True,
        ),
        start=1,
    ):
        for mode in MODES.values():
            group_rows.append({
                "feature": feature,
                "group": i,
                "n_images": len(group),
                "feature_min": group[feature].min(),
                "feature_max": group[feature].max(),
                "feature_median":
                    group[feature].median(),
                "mode": mode,
                "wa_pct":
                    100 * group[mode + "_correct"].mean(),
                "unexpected_zero_count": int(
                    group[
                        mode + "_unexpected_zero"
                    ].sum()
                ),
                "unexpected_zero_pct":
                    100 * group[
                        mode + "_unexpected_zero"
                    ].mean(),
            })

groups = pd.DataFrame(group_rows)

for feature in FEATURES:
    print(f"\n{feature}")

    part = groups.loc[
        groups["feature"].eq(feature)
    ]

    table = part.pivot(
        index="group",
        columns="mode",
        values="unexpected_zero_pct",
    )

    print(table.to_string(
        float_format=lambda x: f"{x:.3f}"
    ))

print("\n4. ASSOCIATIONS WITH IMAGE PROPERTIES")

correlation_rows = []

for feature in FEATURES:
    for mode in MODES.values():
        for outcome in [
            "unexpected_zero",
            "correct",
        ]:
            result = spearmanr(
                eligible[feature],
                eligible[mode + "_" + outcome],
            )

            correlation_rows.append({
                "feature": feature,
                "mode": mode,
                "outcome": outcome,
                "n_images": len(eligible),
                "spearman_rho": result.statistic,
                "p_raw": result.pvalue,
            })

correlations = pd.DataFrame(
    correlation_rows
)

# Holm correction across the 18 diagnostic tests.

p = correlations["p_raw"].to_numpy()
assert np.isfinite(p).all()

order = np.argsort(p)
adjusted = np.empty(len(p))

adjusted[order] = np.minimum(
    1,
    np.maximum.accumulate(
        p[order] * (
            len(p) - np.arange(len(p))
        )
    ),
)

correlations["p_holm"] = adjusted
correlations["significant"] = adjusted < 0.05

print(correlations.to_string(
    index=False,
    float_format=lambda x: f"{x:.6g}",
))

print("\n5. AR EFFECT BY BRIGHTNESS")

eligible["brightness_group"] = pd.qcut(
    eligible["mean_brightness"],
    q=5,
    duplicates="drop",
)

rng = np.random.default_rng(42)

effect_rows = []

for i, (_, group) in enumerate(
    eligible.groupby(
        "brightness_group",
        observed=True,
    ),
    start=1,
):
    zero_delta = (
        group["AR_unexpected_zero"]
        - group["NAR_unexpected_zero"]
    ).to_numpy()

    wa_delta = (
        group["AR_correct"]
        - group["NAR_correct"]
    ).to_numpy()

    values = np.column_stack([
        zero_delta,
        wa_delta,
    ])

    boot = []

    for start in range(0, 10000, 100):
        indices = rng.integers(
            0,
            len(group),
            size=(100, len(group)),
        )

        boot.append(
            values[indices].mean(axis=1) * 100
        )

    boot = np.concatenate(boot)

    lo, hi = np.percentile(
        boot,
        [2.5, 97.5],
        axis=0,
    )

    effect_rows.append({
        "brightness_group": i,
        "n_images": len(group),
        "median_brightness":
            group["mean_brightness"].median(),
        "ar_zero_effect_pp":
            100 * zero_delta.mean(),
        "zero_ci_low": lo[0],
        "zero_ci_high": hi[0],
        "ar_wa_effect_pp":
            100 * wa_delta.mean(),
        "wa_ci_low": lo[1],
        "wa_ci_high": hi[1],
    })

effects = pd.DataFrame(effect_rows)

print(effects.to_string(
    index=False,
    float_format=lambda x: f"{x:.4f}",
))

print("\n6. GENERATING FIGURES")

for feature in FEATURES:
    part = groups.loc[
        groups["feature"].eq(feature)
    ]

    fig, axes = plt.subplots(
        1, 2,
        figsize=(12, 4.5),
    )

    for mode in MODES.values():
        series = part.loc[
            part["mode"].eq(mode)
        ].sort_values("group")

        axes[0].plot(
            series["group"],
            series["unexpected_zero_pct"],
            marker="o",
            label=mode,
        )

        axes[1].plot(
            series["group"],
            series["wa_pct"],
            marker="o",
            label=mode,
        )

    axes[0].set_ylabel(
        "Unexpected zero predictions (%)"
    )

    axes[1].set_ylabel(
        "Word accuracy (%)"
    )

    for ax in axes:
        ax.set_xlabel(
            "Property group: lowest to highest"
        )
        ax.set_xticks(
            sorted(part["group"].unique())
        )
        ax.grid(alpha=0.25)
        ax.legend()

    fig.suptitle(
        "LSTR dark: " + feature.replace("_", " ")
    )

    fig.tight_layout()

    for ext in ["png", "svg"]:
        fig.savefig(
            OUT / f"{feature}.{ext}",
            dpi=200,
            bbox_inches="tight",
        )

    plt.close(fig)

print("\n7. SAVE AND AUDIT")

data.to_csv(
    OUT / "lstr_image_properties.csv",
    encoding="utf-8-sig",
)

groups.to_csv(
    OUT / "brightness_group_metrics.csv",
    index=False,
)

correlations.to_csv(
    OUT / "brightness_correlations.csv",
    index=False,
)

effects.to_csv(
    OUT / "ar_effect_by_brightness.csv",
    index=False,
)

assert hashlib.sha256(
    DB.read_bytes()
).hexdigest() == db_hash

audit = {
    "status": "ok",
    "n_images": len(data),
    "n_dark_images": len(dark),
    "n_dark_without_gt_zero": len(eligible),
    "bootstrap_iterations": 10000,
    "seed": 42,
    "database_unchanged": True,
    "additional_inference": False,
    "limitations": [
        "Brightness is measured in stored image pixels.",
        "Global brightness and contrast are not direct "
        "measures of text readability.",
        "Associations do not establish causal mechanisms.",
        "Brightness groups may differ in other properties.",
        "Group confidence intervals are pointwise.",
        "Analysis is exploratory."
    ],
}

(OUT / "brightness_audit.json").write_text(
    json.dumps(audit, indent=2),
    encoding="utf-8",
)

print("Images analyzed:", len(data))
print("Eligible dark images:", len(eligible))
print("Database unchanged: PASSED")
print("Additional inference: NONE")

print("\n" + "=" * 72)
print("BRIGHTNESS ANALYSIS AUDIT PASSED")
print("=" * 72)
