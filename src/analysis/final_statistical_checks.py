import hashlib
import json
import sqlite3
import string
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "results" / "statistical_analysis"
OUT = BASE / "final_statistics"
DB = BASE / "analysis.sqlite"

OUT.mkdir(parents=True, exist_ok=True)

ALPHA = 0.05

MODELS = [
    "crnn",
    "trba",
    "abinet",
    "parseq",
    "svtrv2-s",
    "parseq_nar",
    "parseq_ar",
]

results = []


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


def add_result(
    hypothesis,
    test,
    effect,
    se,
    df,
    p_value,
    n,
    method,
    unit="pp",
):
    critical = stats.t.ppf(0.975, df)

    lo = effect - critical * se
    hi = effect + critical * se

    results.append({
        "hypothesis": hypothesis,
        "test": test,
        "effect": effect,
        "ci_low": lo,
        "ci_high": hi,
        "p_raw": p_value,
        "n": n,
        "unit": unit,
        "method": method,
    })


def one_sample(
    hypothesis,
    test,
    values,
    method="paired mean contrast",
):
    x = np.asarray(values, dtype=float)

    assert len(x) > 1

    effect = x.mean()
    se = x.std(ddof=1) / np.sqrt(len(x))
    df = len(x) - 1

    if se == 0:
        p = 1.0 if effect == 0 else 0.0
    else:
        p = 2 * stats.t.sf(
            abs(effect / se),
            df,
        )

    add_result(
        hypothesis,
        test,
        effect,
        se,
        df,
        p,
        len(x),
        method,
    )


def independent_contrast(
    hypothesis,
    test,
    values_a,
    values_b,
):
    a = np.asarray(values_a, dtype=float)
    b = np.asarray(values_b, dtype=float)

    assert len(a) > 1
    assert len(b) > 1

    effect = a.mean() - b.mean()

    va = a.var(ddof=1) / len(a)
    vb = b.var(ddof=1) / len(b)

    se = np.sqrt(va + vb)

    if se == 0:
        df = len(a) + len(b) - 2
        p = 1.0 if effect == 0 else 0.0
    else:
        df = (
            (va + vb) ** 2
            / (
                va ** 2 / (len(a) - 1)
                + vb ** 2 / (len(b) - 1)
            )
        )

        p = 2 * stats.t.sf(
            abs(effect / se),
            df,
        )

    add_result(
        hypothesis,
        test,
        effect,
        se,
        df,
        p,
        len(a) + len(b),
        "Welch contrast of paired effects",
    )


def ratio_contrast(
    hypothesis,
    test,
    differences,
    lengths,
):
    # Difference in errors per 100 GT characters.
    # Paired ratio estimator with linearized SE.

    d = np.asarray(differences, dtype=float)
    l = np.asarray(lengths, dtype=float)

    assert len(d) == len(l)
    assert np.all(l > 0)

    n = len(d)

    ratio = d.sum() / l.sum()

    influence = (
        (d - ratio * l)
        / l.mean()
    ) * 100

    effect = ratio * 100

    se = (
        influence.std(ddof=1)
        / np.sqrt(n)
    )

    df = n - 1

    p = (
        2 * stats.t.sf(
            abs(effect / se),
            df,
        )
        if se > 0
        else (1.0 if effect == 0 else 0.0)
    )

    add_result(
        hypothesis,
        test,
        effect,
        se,
        df,
        p,
        n,
        "paired ratio contrast, linearized SE",
        "errors_per_100_gt_chars",
    )


def fixed_effect_regression(
    hypothesis,
    test,
    frame,
    x_col,
    y_col,
    group_col,
):
    # Within-group regression with HC1
    # heteroskedasticity-robust standard errors.

    frame = frame[
        [x_col, y_col, group_col]
    ].dropna().copy()

    variation = frame.groupby(
        group_col
    )[x_col].transform("nunique")

    frame = frame.loc[
        variation > 1
    ].copy()

    n = len(frame)

    groups = frame[group_col].nunique()

    x = (
        frame[x_col]
        - frame.groupby(group_col)[x_col]
            .transform("mean")
    ).to_numpy(dtype=float)

    y = (
        frame[y_col]
        - frame.groupby(group_col)[y_col]
            .transform("mean")
    ).to_numpy(dtype=float)

    xx = x @ x

    assert xx > 0

    beta = (x @ y) / xx

    residuals = y - beta * x

    df = n - groups - 1

    assert df > 0

    variance = (
        np.sum(x ** 2 * residuals ** 2)
        / xx ** 2
        * n / df
    )

    se = np.sqrt(variance)

    p = (
        2 * stats.t.sf(
            abs(beta / se),
            df,
        )
        if se > 0
        else (1.0 if beta == 0 else 0.0)
    )

    add_result(
        hypothesis,
        test,
        beta,
        se,
        df,
        p,
        n,
        f"within-stratum regression, HC1, {groups} strata",
    )

    print(
        f"{test}: "
        f"N={n}, strata={groups}, "
        f"effect={beta:.3f}, p={p:.6g}"
    )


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


heading("STAGE 04.7.1 - FINAL STATISTICAL CHECKS")

db_hash = sha256(DB)

conn = sqlite3.connect(
    DB.as_uri() + "?mode=ro",
    uri=True,
)

samples = pd.read_sql_query("""
    SELECT
        record_id,
        dataset_id,
        factor,
        severity,
        variant,
        pair_id,
        gt_normalized,
        gt_length
    FROM samples
    ORDER BY record_id
""", conn).set_index("record_id")

predictions = pd.read_sql_query("""
    SELECT
        record_id,
        predictor,
        exact_match,
        edit_distance,
        ned,
        pred_normalized
    FROM predictions
""", conn)

conn.close()

assert len(samples) == 33675
assert len(predictions) == 235725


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

    return table


correct = matrix("exact_match").astype(int)
edits = matrix("edit_distance")
ned = matrix("ned")
texts = matrix("pred_normalized")

e1 = samples["variant"].isin(
    ["single", "dark", "LR"]
)

assert int(e1.sum()) == 22716


# ----------------------------------------------------------
# H1: visual-factor interaction
# ----------------------------------------------------------

heading("1. H1 - VISUAL FACTOR INTERACTIONS")

delta = (
    correct["abinet"]
    - correct["svtrv2-s"]
) * 100

occ = e1 & samples["factor"].eq("occlusion")
ori = e1 & samples["factor"].eq("orientation")

independent_contrast(
    "H1",
    "ABINet-SVTR: occlusion vs orientation",
    delta[occ],
    delta[ori],
)

delta = (
    correct["trba"]
    - correct["abinet"]
) * 100

independent_contrast(
    "H1",
    "TRBA-ABINet: occlusion vs orientation",
    delta[occ],
    delta[ori],
)


# ----------------------------------------------------------
# H3: decoding effect
# ----------------------------------------------------------

heading("2. H3 - DECODING EFFECT HETEROGENEITY")

frame = samples.loc[e1].copy()

frame["ar_gain"] = (
    correct.loc[e1, "parseq_ar"]
    - correct.loc[e1, "parseq_nar"]
) * 100

frame["refine_gain"] = (
    correct.loc[e1, "parseq"]
    - correct.loc[e1, "parseq_ar"]
) * 100

frame["log2_length"] = np.log2(
    frame["gt_length"]
)

frame["text_class"] = (
    frame["gt_normalized"].map(text_class)
)

frame["length_group"] = pd.cut(
    frame["gt_length"],
    bins=[0, 3, 5, 8, 12, np.inf],
    labels=["1-3", "4-5", "6-8", "9-12", "13+"],
)

frame["factor_class"] = (
    frame["factor"]
    + "|"
    + frame["text_class"]
)

fixed_effect_regression(
    "H3",
    "AR gain per doubling of text length",
    frame,
    "log2_length",
    "ar_gain",
    "factor_class",
)

fixed_effect_regression(
    "H3",
    "Refinement gain per doubling of text length",
    frame,
    "log2_length",
    "refine_gain",
    "factor_class",
)

letters_digits = frame.loc[
    frame["text_class"].isin(
        ["letters_only", "digits_only"]
    )
].copy()

letters_digits["is_letters"] = (
    letters_digits["text_class"]
    .eq("letters_only")
    .astype(int)
)

letters_digits["factor_length"] = (
    letters_digits["factor"]
    + "|"
    + letters_digits["length_group"].astype(str)
)

fixed_effect_regression(
    "H3",
    "AR gain: letters vs digits, adjusted",
    letters_digits,
    "is_letters",
    "ar_gain",
    "factor_length",
)

pers = frame["factor"].eq("perspective")
occ_f = frame["factor"].eq("occlusion")
ori_f = frame["factor"].eq("orientation")

independent_contrast(
    "H3",
    "AR gain: occlusion vs perspective",
    frame.loc[occ_f, "ar_gain"],
    frame.loc[pers, "ar_gain"],
)

independent_contrast(
    "H3",
    "Refinement gain: occlusion vs orientation",
    frame.loc[occ_f, "refine_gain"],
    frame.loc[ori_f, "refine_gain"],
)


# ----------------------------------------------------------
# Additional descriptive length diagnostics
# ----------------------------------------------------------

heading("3. BASELINE ACCURACY AND LENGTH")

frame["nar_correct"] = (
    correct.loc[e1, "parseq_nar"]
)

frame["ar_correct"] = (
    correct.loc[e1, "parseq_ar"]
)

frame["fixed"] = (
    frame["nar_correct"].eq(0)
    & frame["ar_correct"].eq(1)
)

frame["spoiled"] = (
    frame["nar_correct"].eq(1)
    & frame["ar_correct"].eq(0)
)

length_rows = []

for value, group in frame.groupby(
    "length_group",
    observed=True,
):
    wrong = int(
        group["nar_correct"].eq(0).sum()
    )

    right = int(
        group["nar_correct"].eq(1).sum()
    )

    length_rows.append({
        "length_group": str(value),
        "n_images": len(group),
        "nar_wa_pct": (
            100 * group["nar_correct"].mean()
        ),
        "ar_gain_pp": group["ar_gain"].mean(),
        "fixed": int(group["fixed"].sum()),
        "spoiled": int(group["spoiled"].sum()),
        "recovery_pct": (
            100 * group["fixed"].sum() / wrong
            if wrong else np.nan
        ),
        "spoilage_pct": (
            100 * group["spoiled"].sum() / right
            if right else np.nan
        ),
    })

length_df = pd.DataFrame(length_rows)

print(
    length_df.round(3).to_string(index=False)
)


# ----------------------------------------------------------
# H4: severity-dependent robustness
# ----------------------------------------------------------

heading("4. H4 - TEXTZOOM ROBUSTNESS")

tz = samples.loc[
    samples["dataset_id"].eq("TextZoom")
].copy()

tz["parseq"] = correct.loc[
    tz.index, "parseq"
]

tz["svtr"] = correct.loc[
    tz.index, "svtrv2-s"
]

hr = tz.loc[
    tz["variant"].eq("HR")
].set_index("pair_id").sort_index()

lr = tz.loc[
    tz["variant"].eq("LR")
].set_index("pair_id").sort_index()

assert len(hr) == 4371
assert hr.index.equals(lr.index)

parseq_loss = hr["parseq"] - lr["parseq"]
svtr_loss = hr["svtr"] - lr["svtr"]

advantage = (
    svtr_loss - parseq_loss
) * 100

severity = (
    hr["severity"].astype(str)
    .str.strip().str.lower()
)

assert severity.isin(
    ["easy", "medium", "hard"]
).all()

independent_contrast(
    "H4",
    "PARSeq robustness advantage: medium vs hard",
    advantage[severity.eq("medium")],
    advantage[severity.eq("hard")],
)

for level in ["easy", "medium", "hard"]:
    x = advantage[severity.eq(level)]

    print(
        f"{level:8s} N={len(x):4d} "
        f"PARSeq advantage={x.mean():.3f} pp"
    )


# ----------------------------------------------------------
# H5: character error composition
# ----------------------------------------------------------

heading("5. H5 - CHARACTER ERROR STRUCTURE")

errors = pd.read_csv(
    BASE / "errors"
    / "image_level_character_errors.csv",
    usecols=[
        "record_id",
        "predictor",
        "substitutions",
        "deletions",
        "insertions",
    ],
)

assert len(errors) == 168375

lengths = samples.loc[e1, "gt_length"]

for operation in [
    "substitutions",
    "deletions",
    "insertions",
]:
    table = errors.pivot(
        index="record_id",
        columns="predictor",
        values=operation,
    ).reindex(samples.index)

    assert not table.isna().any().any()

    diff = (
        table.loc[e1, "parseq"]
        - table.loc[e1, "svtrv2-s"]
    )

    ratio_contrast(
        "H5",
        f"PARSeq-SVTR: {operation}",
        diff,
        lengths,
    )

ratio_contrast(
    "H5",
    "ABINet-SVTR: CER difference",
    (
        edits.loc[e1, "abinet"]
        - edits.loc[e1, "svtrv2-s"]
    ),
    lengths,
)

one_sample(
    "H5",
    "ABINet-SVTR: NED difference",
    (
        ned.loc[e1, "abinet"]
        - ned.loc[e1, "svtrv2-s"]
    ) * 100,
)


# ----------------------------------------------------------
# Additional diagnostics: unexpected zeros
# ----------------------------------------------------------

heading("6. LSTR - UNEXPECTED ZERO DIAGNOSTICS")

lstr = samples.loc[
    samples["dataset_id"].eq("LSTR")
].copy()

# Alignment-independent definition:
# prediction contains zero while GT does not.

lstr = lstr.loc[
    ~lstr["gt_normalized"].str.contains(
        "0", regex=False
    )
].copy()

mode_map = {
    "nar": "parseq_nar",
    "ar": "parseq_ar",
    "ar_refine": "parseq",
}

for mode, predictor in mode_map.items():
    lstr[mode] = texts.loc[
        lstr.index, predictor
    ].str.contains(
        "0", regex=False
    ).astype(int)

lit = lstr.loc[
    lstr["variant"].eq("lit")
].set_index("pair_id").sort_index()

dark = lstr.loc[
    lstr["variant"].eq("dark")
].set_index("pair_id").sort_index()

assert lit.index.equals(dark.index)

zero_rows = []

for variant, group in [
    ("lit", lit),
    ("dark", dark),
]:
    for mode in mode_map:
        zero_rows.append({
            "variant": variant,
            "mode": mode,
            "eligible_images": len(group),
            "unexpected_zero_count": int(
                group[mode].sum()
            ),
            "unexpected_zero_pct": (
                100 * group[mode].mean()
            ),
        })

    one_sample(
        "diagnostic",
        f"LSTR {variant}: unexpected zeros AR-NAR",
        (group["ar"] - group["nar"]) * 100,
    )

one_sample(
    "diagnostic",
    "LSTR: AR zero effect dark vs lit",
    (
        (dark["ar"] - dark["nar"])
        - (lit["ar"] - lit["nar"])
    ) * 100,
    method="paired difference-in-differences",
)

zero_df = pd.DataFrame(zero_rows)

print(
    zero_df.round(3).to_string(index=False)
)


# ----------------------------------------------------------
# Multiple comparisons
# ----------------------------------------------------------

heading("7. HOLM-CORRECTED RESULTS")

result_df = pd.DataFrame(results)

result_df["p_holm"] = holm(
    result_df["p_raw"]
)

result_df["significant"] = (
    result_df["p_holm"] < ALPHA
)

for row in result_df.itertuples(index=False):
    print(f"\n[{row.hypothesis}] {row.test}")

    print(
        f"  Effect: {row.effect:+.4f} "
        f"{row.unit}"
    )

    print(
        f"  95% CI: "
        f"[{row.ci_low:.4f}, "
        f"{row.ci_high:.4f}]"
    )

    print(
        f"  p_raw={row.p_raw:.6g}, "
        f"p_holm={row.p_holm:.6g}"
    )

    print(
        f"  Significant: {row.significant}"
    )


# ----------------------------------------------------------
# Save and audit
# ----------------------------------------------------------

heading("8. SAVE AND AUDIT")

outputs = {
    "targeted_statistical_tests.csv": result_df,
    "decoding_length_diagnostics.csv": length_df,
    "lstr_zero_diagnostics.csv": zero_df,
}

for filename, table in outputs.items():
    table.to_csv(
        OUT / filename,
        index=False,
        encoding="utf-8-sig",
    )

    print(filename, len(table))

assert len(result_df) == 16

assert np.isfinite(
    result_df[
        ["effect", "p_raw", "p_holm"]
    ].to_numpy()
).all()

assert (
    result_df["p_holm"]
    >= result_df["p_raw"] - 1e-12
).all()

assert sha256(DB) == db_hash

audit = {
    "stage": "04.7.1",
    "status": "ok",
    "n_tests": len(result_df),
    "significant_after_holm": int(
        result_df["significant"].sum()
    ),
    "alpha": ALPHA,
    "correction": "Holm across all targeted tests",
    "database_unchanged": True,
    "database_sha256": db_hash,
    "output_hashes": {
        name: sha256(OUT / name)
        for name in outputs
    },
    "limitations": [
        "Targeted comparisons selected after earlier results.",
        "Holm correction covers this block only.",
        "Confidence intervals are pointwise.",
        "Fixed effects control observed strata only.",
        "Length coefficient is a within-stratum linear trend.",
        "Unknown scene or source dependencies are not modeled.",
        "Factor categories may differ in other properties.",
        "Zero diagnostic does not establish a model mechanism.",
    ],
}

(OUT / "final_statistics_audit.json").write_text(
    json.dumps(
        audit,
        ensure_ascii=False,
        indent=2,
    ),
    encoding="utf-8",
)

print("Total tests:", len(result_df))
print(
    "Significant after Holm:",
    int(result_df["significant"].sum()),
)
print("Database unchanged: PASSED")

heading("STAGE 04.7.1 AUDIT PASSED")
