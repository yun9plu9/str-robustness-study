import hashlib
import sqlite3
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[2]
DB = ROOT / "results/analysis_stage04/analysis.sqlite"
GROUPS = ROOT / (
    "results/analysis_stage05/low_light_sensitivity/"
    "brightness_groups.csv"
)
OUT = ROOT / "results/analysis_stage05/decoding_errors"
DOC = ROOT / "docs/decoding_error_patterns.md"

MODELS = [
    "crnn", "trba", "abinet", "parseq_nar",
    "parseq_ar", "parseq", "svtrv2-s"
]

MAIN = ["crnn", "trba", "abinet", "parseq", "svtrv2-s"]

LABELS = {
    "crnn": "CRNN",
    "trba": "TRBA",
    "abinet": "ABINet",
    "parseq_nar": "PARSeq NAR",
    "parseq_ar": "PARSeq AR",
    "parseq": "PARSeq",
    "svtrv2-s": "SVTRv2-S"
}


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def paired_test(a, b):
    a = np.asarray(a, dtype=bool)
    b = np.asarray(b, dtype=bool)
    assert len(a) == len(b)

    new = int((~a & b).sum())
    removed = int((a & ~b).sum())

    p = (
        binomtest(new, new + removed, 0.5).pvalue
        if new + removed else 1.0
    )

    return {
        "n": len(a),
        "new": new,
        "removed": removed,
        "delta_pp": 100 * (b.mean() - a.mean()),
        "p_raw": p
    }


def main():
    before = {p: sha256(p) for p in [DB, GROUPS]}

    groups = pd.read_csv(GROUPS)
    assert len(groups) == 6588
    assert groups["record_id"].is_unique

    with sqlite3.connect(
        DB.resolve().as_uri() + "?mode=ro", uri=True
    ) as conn:
        data = pd.read_sql_query("""
            SELECT s.record_id, s.pair_id, s.variant,
                   s.gt_normalized, p.predictor,
                   p.pred_normalized, p.exact_match
            FROM samples s
            JOIN predictions p
                ON s.record_id = p.record_id
            WHERE s.dataset_id = 'LSTR'
        """, conn)

    assert len(data) == 6588 * 2 * 7
    assert not data.duplicated(
        ["pair_id", "variant", "predictor"]
    ).any()
    assert data["pred_normalized"].notna().all()
    assert data.groupby("pair_id")[
        "gt_normalized"
    ].nunique().eq(1).all()

    pairs = data[
        data["variant"] == "dark"
    ][["record_id", "pair_id"]].drop_duplicates().merge(
        groups[["record_id", "quintile"]],
        on="record_id",
        validate="one_to_one"
    )

    assert len(pairs) == 6588
    assert pairs["pair_id"].is_unique

    data = data.merge(
        pairs[["pair_id", "quintile"]],
        on="pair_id",
        validate="many_to_one"
    )

    data["wrong"] = data["exact_match"].eq(0)
    data["numeric"] = data["pred_normalized"].str.fullmatch(
        r"[0-9]+"
    )
    data["multi_digit"] = data[
        "pred_normalized"
    ].str.fullmatch(r"[0-9]{2,}")

    letters = data[
        data["gt_normalized"].str.fullmatch(r"[a-z]+")
    ].copy()

    rows = []

    for model in MODELS:
        m = letters[letters["predictor"] == model]

        subsets = [
            ("LIT_FILTERED", m[
                (m["variant"] == "lit")
                & (m["quintile"] >= 2)
            ]),
            ("DARK_FILTERED", m[
                (m["variant"] == "dark")
                & (m["quintile"] >= 2)
            ])
        ]

        for q in range(1, 6):
            subsets.append((
                f"Q{q}", m[
                    (m["variant"] == "dark")
                    & (m["quintile"] == q)
                ]
            ))

        for label, s in subsets:
            wrong = int(s["wrong"].sum())
            numeric = int(s["numeric"].sum())
            multi = int(s["multi_digit"].sum())

            rows.append({
                "predictor": model,
                "group": label,
                "n": len(s),
                "wrong": wrong,
                "numeric": numeric,
                "multi_digit": multi,
                "numeric_among_errors_pct":
                    100 * numeric / wrong if wrong else np.nan,
                "multi_among_numeric_pct":
                    100 * multi / numeric if numeric else np.nan
            })

    result = pd.DataFrame(rows)
    assert len(result) == 49

    tests = []

    for model in MODELS:
        s = letters[
            (letters["predictor"] == model)
            & (letters["quintile"] >= 2)
        ]

        w = s.pivot(
            index="pair_id",
            columns="variant",
            values="numeric"
        )

        assert len(w) == 4803
        assert w.notna().all().all()

        tests.append({
            "test": model + ": lit -> dark numeric",
            **paired_test(w["lit"], w["dark"])
        })

    s = data[
        (data["variant"] == "dark")
        & (data["quintile"] >= 2)
        & ~data["gt_normalized"].str.contains(
            "0", regex=False
        )
        & data["predictor"].isin(
            ["parseq_nar", "parseq_ar", "parseq"]
        )
    ].copy()

    s["repeat_zero"] = s[
        "pred_normalized"
    ].str.contains("00", regex=False)

    w = s.pivot(
        index="pair_id",
        columns="predictor",
        values="repeat_zero"
    )

    assert len(w) == 5158
    assert w.notna().all().all()
    assert w[
        ["parseq_nar", "parseq_ar", "parseq"]
    ].sum().tolist() == [49, 102, 108]

    for a, b in [
        ("parseq_nar", "parseq_ar"),
        ("parseq_ar", "parseq")
    ]:
        tests.append({
            "test": a + " -> " + b + ": repeated zero",
            **paired_test(w[a], w[b])
        })

    tests = pd.DataFrame(tests)

    p = tests["p_raw"].to_numpy()
    order = np.argsort(p)
    adjusted = np.empty(len(p))

    adjusted[order] = np.minimum(
        1,
        np.maximum.accumulate(
            p[order] * (len(p) - np.arange(len(p)))
        )
    )

    tests["p_holm"] = adjusted
    tests["significant"] = tests["p_holm"] < 0.05

    # Verify agreement with completed diagnostics.
    filtered = result[
        result["group"] == "DARK_FILTERED"
    ].set_index("predictor").loc[MODELS]

    assert filtered["numeric"].tolist() == [
        213, 200, 211, 178, 233, 233, 88
    ]

    assert tests["new"].tolist() == [
        201, 195, 206, 175, 228, 228, 86, 66, 9
    ]

    assert tests["removed"].tolist() == [
        3, 5, 2, 2, 1, 1, 0, 13, 3
    ]

    assert int(tests["significant"].sum()) == 8
    assert not bool(tests.iloc[-1]["significant"])

    OUT.mkdir(parents=True, exist_ok=True)

    result.to_csv(
        OUT / "numeric_errors.csv",
        index=False, lineterminator="\n"
    )

    tests.to_csv(
        OUT / "paired_tests.csv",
        index=False, lineterminator="\n"
    )

    # One composite figure.
    fig, axes = plt.subplots(
        1, 3, figsize=(16, 5.3),
        constrained_layout=True
    )

    colors = plt.get_cmap("tab10").colors

    ax = axes[0]

    for i, model in enumerate(MAIN):
        m = result[
            result["predictor"] == model
        ].set_index("group")

        values = m.loc[
            ["Q1", "Q2", "Q3", "Q4", "Q5"],
            "numeric_among_errors_pct"
        ]

        ax.plot(
            range(1, 6), values,
            marker="o", linewidth=2,
            label=LABELS[model], color=colors[i]
        )

    ax.set_xticks(
        range(1, 6), ["Q1", "Q2", "Q3", "Q4", "Q5"]
    )
    ax.set_xlabel("Brightness quintile (dark to bright)")
    ax.set_ylabel("Numeric outputs among errors (%)")
    ax.set_title("A. Brightness dependence")
    ax.legend(fontsize=8)
    ax.set_ylim(bottom=0)

    ax = axes[1]
    x = np.arange(len(MAIN))

    lit = result[
        result["group"] == "LIT_FILTERED"
    ].set_index("predictor").loc[MAIN]

    dark = filtered.loc[MAIN]

    ax.bar(
        x - 0.18,
        lit["numeric_among_errors_pct"],
        width=0.36, label="Lit", color="#94a3b8"
    )

    ax.bar(
        x + 0.18,
        dark["numeric_among_errors_pct"],
        width=0.36, label="Dark", color="#0d9488"
    )

    ax.set_xticks(
        x, [LABELS[m] for m in MAIN],
        rotation=25, ha="right"
    )
    ax.set_ylabel("Numeric outputs among errors (%)")
    ax.set_title("B. Matched images, Q2-Q5")
    ax.legend()

    ax = axes[2]

    multi = dark["multi_among_numeric_pct"].to_numpy()

    ax.barh(
        x, 100 - multi,
        label="Single digit", color="#94a3b8"
    )

    ax.barh(
        x, multi, left=100 - multi,
        label="Multiple digits", color="#0d9488"
    )

    ax.set_yticks(x, [LABELS[m] for m in MAIN])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of numeric outputs (%)")
    ax.set_title("C. Numeric error structure")
    ax.legend(fontsize=8, loc="lower right")

    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.2)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle(
        "Systematic numeric errors under low illumination",
        fontsize=15
    )

    fig.savefig(
        OUT / "numeric_error_patterns.png", dpi=220
    )

    svg = OUT / "numeric_error_patterns.svg"
    fig.savefig(svg)
    plt.close(fig)

    svg.write_text(
        "\n".join(
            line.rstrip()
            for line in svg.read_text(
                encoding="utf-8"
            ).splitlines()
        ) + "\n",
        encoding="utf-8"
    )

    # Idempotent documentation update.
    marker = "<!-- STAGE05_FINAL_NUMERIC_RESULTS -->"

    appendix = """
<!-- STAGE05_FINAL_NUMERIC_RESULTS -->

## Final results and conclusion

The final analysis uses 4803 matched LSTR image pairs
with alphabetic-only normalized references, excluding Q1.

A numeric error is an output consisting exclusively
of one or more digits.

### Numeric outputs among incorrect predictions

| Model | Lit (%) | Dark (%) | Multiple digits among dark numeric outputs (%) |
|---|---:|---:|---:|
| CRNN | 1.366 | 8.968 | 25.822 |
| TRBA | 1.520 | 11.884 | 77.500 |
| ABINet | 1.056 | 13.130 | 76.303 |
| PARSeq | 0.977 | 15.219 | 87.554 |
| SVTRv2-S | 0.317 | 5.425 | 20.455 |

All five models show a higher conditional proportion
of numeric errors under low illumination.

The proportion generally increases toward the darkest
brightness groups. The trend is not strictly monotonic
for every model.

CRNN and SVTRv2-S predominantly produce single-digit
numeric errors. TRBA, ABINet and PARSeq predominantly
produce multi-digit numeric errors.

### Paired statistical tests

Exact McNemar tests with Holm correction across nine
exploratory comparisons confirm an increase in the
unconditional numeric-output rate for all seven
predictors on the 4803 matched alphabetic references.

The conditional proportions among incorrect predictions
are descriptive and were not separately significance-tested.

For PARSeq, repeated-zero outputs were evaluated on
5158 dark images whose references contain no zero:

- NAR: 49 cases.
- AR: 102 cases.
- AR+refinement: 108 cases.

NAR to AR: +1.028 percentage points,
Holm-adjusted p = 2.15629e-9.

AR to refinement: +0.116 percentage points,
Holm-adjusted p = 0.145996; not significant.

Among the 66 new repeated-zero cases under AR,
all preserved the first NAR character, 65 preserved
an incorrect first character, and 53 became longer.

This is a selected subset, not a representative sample
of all recognition errors.

### Final interpretation

Visual degradation affects both recognition accuracy
and the composition of recognition errors.

Numeric-output errors are shared by all five evaluated
models, but their sequence structure differs.

Within PARSeq, autoregressive decoding increases
the frequency of repeated-zero errors despite improving
overall recognition accuracy.

These observations are consistent with an increased
influence of learned sequence preferences under weak
visual evidence. They do not establish the internal
mechanism or explain the origin of specific templates.

The findings are exploratory and restricted to the
evaluated models and LSTR dataset.

### Reproducibility

Script: `src/analysis_stage05/analyze_decoding_error_patterns.py`

Outputs:

- `results/analysis_stage05/decoding_errors/numeric_errors.csv`
- `results/analysis_stage05/decoding_errors/paired_tests.csv`
- `results/analysis_stage05/decoding_errors/numeric_error_patterns.png`
- `results/analysis_stage05/decoding_errors/numeric_error_patterns.svg`

No additional model inference was performed.
Original predictions and source data remain unchanged.

Status: analysis completed.
"""

    assert before == {
        p: sha256(p) for p in before
    }

    original = DOC.read_text(encoding="utf-8-sig")
    original = original.split(marker)[0].rstrip()

    DOC.write_text(
        original + "\n\n" + appendix.strip() + "\n",
        encoding="utf-8"
    )

    print("Numeric summary: 49 rows")
    print("Paired tests: 9 (8 significant)")
    print("Alphabetic image pairs: 4803")
    print("Repeated-zero sample: 5158")
    print("Previous diagnostic results: MATCH")
    print("Source hashes: UNCHANGED")
    print("Additional inference: NONE")
    print("CSV tables: 2")
    print("Figures: 1 PNG + 1 SVG")
    print("Documentation: UPDATED")
    print("STAGE 05.4.2 FINALIZATION PASSED")


if __name__ == "__main__":
    main()
