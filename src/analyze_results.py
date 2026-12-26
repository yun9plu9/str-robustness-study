from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "results/gpu_full_v2"
OUTPUT = ROOT / "results/analysis_v2"
OUTPUT.mkdir(parents=True, exist_ok=True)

MODELS = ["crnn", "trba", "abinet", "parseq", "svtrv2-s"]
EXPECTED_RECORDS = 33675
EXPECTED_PAIRS = 10959

# Load and validate predictions
frames = []

for model in MODELS:
    path = INPUT / model / "predictions.jsonl"
    part = pd.read_json(path, lines=True, dtype={"sample_id": str})

    assert len(part) == EXPECTED_RECORDS, model
    assert part["record_id"].is_unique, model
    assert part["status"].eq("ok").all(), model
    assert part["model_id"].eq(model).all(), model
    assert part["eligible"].eq(True).all(), model
    assert part["protocol"].eq(
        "ascii_68_case_insensitive_v2"
    ).all(), model

    frames.append(part)
    print(f"Loaded {model}: {len(part)} records")

df = pd.concat(frames, ignore_index=True)

reference_ids = set(frames[0]["record_id"])

for part in frames:
    assert set(part["record_id"]) == reference_ids

assert len(df) == 168375
assert df["gt_length"].gt(0).all()
assert df["exact_match"].isin([0, 1]).all()
assert df["ned"].between(0, 1).all()


def metrics(group):
    return {
        "n": len(group),
        "wa_pct": 100 * group["exact_match"].mean(),
        "cer_pct": (
            100 * group["edit_distance"].sum()
            / group["gt_length"].sum()
        ),
        "ned_pct": 100 * group["ned"].mean(),
    }


def aggregate(data, columns):
    rows = []

    for keys, group in data.groupby(
        columns, dropna=False, sort=True
    ):
        if not isinstance(keys, tuple):
            keys = (keys,)

        row = dict(zip(columns, keys))
        row.update(metrics(group))
        rows.append(row)

    return pd.DataFrame(rows)


def save(table, name):
    table.to_csv(
        OUTPUT / name,
        index=False,
        encoding="utf-8-sig",
        float_format="%.6f",
    )
    print(f"Saved {name}: {len(table)} rows")


# Dataset structure
structure = (
    df.groupby(
        ["model_id", "dataset_id", "factor",
         "subset", "variant", "severity"],
        dropna=False,
    )
    .size()
    .reset_index(name="n")
)

save(structure, "dataset_structure.csv")

# E1: quality by visual factor
dataset = df["dataset_id"].str.lower()
variant = df["variant"].str.lower()

is_lstr = dataset.eq("lstr")
is_textzoom = dataset.eq("textzoom")

main = df[
    (~is_lstr & ~is_textzoom)
    | (is_lstr & variant.eq("dark"))
    | (is_textzoom & variant.eq("lr"))
].copy()

assert main["factor"].nunique() == 8

e1 = aggregate(main, ["model_id", "factor"])

assert len(e1) == 40
assert e1.groupby("factor")["n"].nunique().eq(1).all()

save(e1, "e1_factor_metrics.csv")

for metric in ["wa_pct", "cer_pct", "ned_pct"]:
    matrix = e1.pivot(
        index="factor",
        columns="model_id",
        values=metric,
    ).reindex(columns=MODELS)

    matrix.to_csv(
        OUTPUT / f"e1_matrix_{metric}.csv",
        encoding="utf-8-sig",
        float_format="%.6f",
    )

# E2: paired degradation
def paired_metrics(data, reference, degraded):
    variants = data["variant"].str.lower()

    ref = data[variants.eq(reference)].copy()
    deg = data[variants.eq(degraded)].copy()

    assert ref["pair_id"].notna().all()
    assert deg["pair_id"].notna().all()
    assert ref["pair_id"].is_unique
    assert deg["pair_id"].is_unique
    assert set(ref["pair_id"]) == set(deg["pair_id"])

    pairs = ref.merge(
        deg,
        on="pair_id",
        suffixes=("_ref", "_deg"),
        validate="one_to_one",
    )

    assert len(pairs) == len(ref) == len(deg)
    assert pairs["gt_normalized_ref"].eq(
        pairs["gt_normalized_deg"]
    ).all()

    a = pairs["exact_match_ref"].eq(1)
    b = pairs["exact_match_deg"].eq(1)

    m_ref = metrics(ref)
    m_deg = metrics(deg)

    lost = int((a & ~b).sum())
    recovered = int((~a & b).sum())

    return {
        "n_pairs": len(pairs),
        "wa_ref_pct": m_ref["wa_pct"],
        "wa_deg_pct": m_deg["wa_pct"],
        "delta_wa_pp": (
            m_ref["wa_pct"] - m_deg["wa_pct"]
        ),
        "cer_ref_pct": m_ref["cer_pct"],
        "cer_deg_pct": m_deg["cer_pct"],
        "delta_cer_pp": (
            m_deg["cer_pct"] - m_ref["cer_pct"]
        ),
        "ned_ref_pct": m_ref["ned_pct"],
        "ned_deg_pct": m_deg["ned_pct"],
        "delta_ned_pp": (
            m_deg["ned_pct"] - m_ref["ned_pct"]
        ),
        "correct_to_correct": int((a & b).sum()),
        "correct_to_wrong": lost,
        "wrong_to_correct": recovered,
        "wrong_to_wrong": int((~a & ~b).sum()),
        "conditional_loss_pct": (
            100 * lost / a.sum()
            if a.sum() else float("nan")
        ),
        "conditional_recovery_pct": (
            100 * recovered / (~a).sum()
            if (~a).sum() else float("nan")
        ),
    }


rows = []

for model in MODELS:
    for name, reference, degraded in [
        ("lstr", "lit", "dark"),
        ("textzoom", "hr", "lr"),
    ]:
        group = df[
            df["model_id"].eq(model)
            & dataset.eq(name)
        ]

        row = {
            "model_id": model,
            "dataset_id": name,
        }
        row.update(
            paired_metrics(group, reference, degraded)
        )
        rows.append(row)

e2 = pd.DataFrame(rows)

assert len(e2) == 10
assert e2.groupby("model_id")["n_pairs"].sum().eq(
    EXPECTED_PAIRS
).all()

save(e2, "e2_paired_degradation.csv")

# E3: quality by difficulty group
ost = df[dataset.eq("ost")].copy()
textzoom = df[is_textzoom].copy()

assert not ost.empty
assert not textzoom.empty

e3_ost = aggregate(
    ost,
    ["model_id", "subset", "severity"],
)

e3_textzoom = aggregate(
    textzoom,
    ["model_id", "subset", "severity", "variant"],
)

save(e3_ost, "e3_ost_severity.csv")
save(e3_textzoom, "e3_textzoom_severity.csv")

rows = []

for (model, subset), group in textzoom.groupby(
    ["model_id", "subset"]
):
    row = {
        "model_id": model,
        "subset": subset,
    }
    row.update(paired_metrics(group, "hr", "lr"))
    rows.append(row)

e3_pairs = pd.DataFrame(rows)

assert e3_pairs.groupby("model_id")["n_pairs"].sum().eq(
    4371
).all()

save(e3_pairs, "e3_textzoom_paired.csv")

# Overall metrics
overall = aggregate(df, ["model_id"])
save(overall, "overall_metrics.csv")

print("\nE1: WORD ACCURACY (%)")
print(
    e1.pivot(
        index="factor",
        columns="model_id",
        values="wa_pct",
    ).reindex(columns=MODELS).round(2).to_string()
)

print("\nE2: ACCURACY LOSS (percentage points)")
print(
    e2.pivot(
        index="dataset_id",
        columns="model_id",
        values="delta_wa_pp",
    ).reindex(columns=MODELS).round(2).to_string()
)

print("\nALL CHECKS PASSED")
