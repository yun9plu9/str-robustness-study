import json
import sqlite3
import re
import hashlib
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "results" / "statistical_analysis"
OUT = BASE / "annotation_quality"
DB = BASE / "analysis.sqlite"

OUT.mkdir(parents=True, exist_ok=True)

MODELS = [
    "crnn",
    "trba",
    "abinet",
    "parseq",
    "svtrv2-s",
]

db_hash = hashlib.sha256(DB.read_bytes()).hexdigest()

conn = sqlite3.connect(
    DB.as_uri() + "?mode=ro",
    uri=True,
)

samples = pd.read_sql_query("""
    SELECT record_id, dataset_id, factor,
           subset, variant, pair_id,
           gt_raw, gt_normalized, image_ref
    FROM samples
    ORDER BY record_id
""", conn).set_index("record_id")

predictions = pd.read_sql_query("""
    SELECT record_id, predictor,
           pred_normalized, exact_match
    FROM predictions
    WHERE predictor IN (
        'crnn', 'trba', 'abinet',
        'parseq', 'svtrv2-s'
    )
""", conn)

conn.close()

texts = predictions.pivot(
    index="record_id",
    columns="predictor",
    values="pred_normalized",
).reindex(
    index=samples.index,
    columns=MODELS,
)

correct = predictions.pivot(
    index="record_id",
    columns="predictor",
    values="exact_match",
).reindex(
    index=samples.index,
    columns=MODELS,
)

assert len(samples) == 33675
assert not texts.isna().any().any()
assert not correct.isna().any().any()

def alphanumeric(text):
    return re.sub(r"[^a-z0-9]", "", text.lower())

all_wrong = correct.sum(axis=1).eq(0)

unanimous = (
    texts.nunique(axis=1).eq(1)
    & texts["crnn"].ne("")
)

suspect_mask = all_wrong & unanimous

cases = samples.loc[suspect_mask].copy()

cases["consensus"] = texts.loc[
    suspect_mask, "crnn"
]

cases["gt_alphanumeric"] = (
    cases["gt_normalized"].map(alphanumeric)
)

cases["consensus_alphanumeric"] = (
    cases["consensus"].map(alphanumeric)
)

cases["punctuation_only_difference"] = (
    cases["gt_alphanumeric"]
    .eq(cases["consensus_alphanumeric"])
    & cases["gt_alphanumeric"].ne("")
)

cases["scope_e1"] = cases["variant"].isin(
    ["single", "dark", "LR"]
)

print("=" * 72)
print("ANNOTATION QUALITY DIAGNOSTICS")
print("=" * 72)

print("Total images:", len(samples))
print("All models wrong:", int(all_wrong.sum()))
print("Unanimous nonempty disagreement:", len(cases))

print(
    "Share of all images:",
    f"{100 * len(cases) / len(samples):.3f}%"
)

print(
    "Share of shared failures:",
    f"{100 * len(cases) / all_wrong.sum():.3f}%"
)

print(
    "Punctuation-only differences:",
    int(cases["punctuation_only_difference"].sum())
)

summary_rows = []

for factor, group in samples.groupby("factor"):
    selected = cases.loc[
        cases["factor"].eq(factor)
    ]

    shared_failures = int(
        all_wrong.loc[group.index].sum()
    )

    summary_rows.append({
        "factor": factor,
        "n_images": len(group),
        "all_models_wrong": shared_failures,
        "unanimous_disagreement": len(selected),
        "share_all_images_pct":
            100 * len(selected) / len(group),
        "share_shared_failures_pct":
            100 * len(selected) / shared_failures
            if shared_failures else 0,
        "punctuation_only": int(
            selected[
                "punctuation_only_difference"
            ].sum()
        ),
    })

summary = pd.DataFrame(summary_rows)

print("\nBY VISUAL FACTOR")

print(summary.to_string(
    index=False,
    float_format=lambda x: f"{x:.3f}",
))

print("\nRANDOM EXAMPLES")

if len(cases):
    preview = cases.sample(
        n=min(25, len(cases)),
        random_state=42,
    )

    print(preview[
        [
            "dataset_id",
            "variant",
            "gt_raw",
            "consensus",
            "punctuation_only_difference",
        ]
    ].to_string(index=False))

# Alternative scoring sensitivity.
# This is NOT a replacement for the main protocol.

print("\nPUNCTUATION SENSITIVITY")

gt_alt = samples["gt_normalized"].map(
    alphanumeric
)

valid = gt_alt.ne("")

sensitivity_rows = []

for model in MODELS:
    pred_alt = texts[model].map(alphanumeric)

    original = correct.loc[valid, model]
    alternative = pred_alt.loc[valid].eq(
        gt_alt.loc[valid]
    )

    sensitivity_rows.append({
        "model": model,
        "n_images": int(valid.sum()),
        "original_wa_pct":
            100 * original.mean(),
        "alphanumeric_wa_pct":
            100 * alternative.mean(),
        "delta_wa_pp":
            100 * (
                alternative.mean()
                - original.mean()
            ),
        "newly_correct": int(
            (alternative & original.eq(0)).sum()
        ),
    })

sensitivity = pd.DataFrame(sensitivity_rows)

print(sensitivity.to_string(
    index=False,
    float_format=lambda x: f"{x:.3f}",
))

cases.to_csv(
    OUT / "unanimous_disagreement_cases.csv",
    encoding="utf-8-sig",
)

summary.to_csv(
    OUT / "annotation_diagnostics_by_factor.csv",
    index=False,
    encoding="utf-8-sig",
)

sensitivity.to_csv(
    OUT / "punctuation_sensitivity.csv",
    index=False,
    encoding="utf-8-sig",
)

assert hashlib.sha256(
    DB.read_bytes()
).hexdigest() == db_hash

audit = {
    "status": "ok",
    "n_images": len(samples),
    "shared_failures": int(all_wrong.sum()),
    "unanimous_disagreements": len(cases),
    "punctuation_only": int(
        cases["punctuation_only_difference"].sum()
    ),
    "database_unchanged": True,
    "main_evaluation_unchanged": True,
    "limitations": [
        "Model agreement does not prove annotation error.",
        "Models may share systematic biases.",
        "Alternative scoring is diagnostic only.",
        "Annotation error prevalence requires manual validation."
    ],
}

(OUT / "annotation_quality_audit.json").write_text(
    json.dumps(audit, indent=2),
    encoding="utf-8",
)

print("\nDatabase unchanged: PASSED")
print("Main evaluation unchanged: PASSED")
print("ANNOTATION QUALITY AUDIT PASSED")
