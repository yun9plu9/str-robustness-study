import hashlib
import io
import json
import sqlite3
from pathlib import Path

import lmdb
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "results" / "statistical_analysis"
DATASETS = ROOT / "datasets"
OUT = BASE / "examples"
DB = BASE / "analysis.sqlite"

OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
RNG = np.random.default_rng(SEED)

MODELS = [
    "crnn",
    "trba",
    "abinet",
    "parseq",
    "svtrv2-s",
]

PREDICTORS = MODELS + [
    "parseq_nar",
    "parseq_ar",
]

LABELS = {
    "crnn": "CRNN",
    "trba": "TRBA",
    "abinet": "ABINet",
    "parseq": "PARSeq",
    "svtrv2-s": "SVTRv2-S",
    "parseq_nar": "NAR",
    "parseq_ar": "AR",
}

ENVIRONMENTS = {}
SELECTED = []


def heading(text):
    print("\n" + "=" * 76)
    print(text)
    print("=" * 76)


def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()


def load_image(reference):
    ref = json.loads(reference)

    path = DATASETS / ref["path"]

    if ref["type"] == "file":
        with Image.open(path) as image:
            return image.convert("RGB")

    if ref["type"] == "lmdb":
        key = str(path)

        if key not in ENVIRONMENTS:
            ENVIRONMENTS[key] = lmdb.open(
                key,
                readonly=True,
                lock=False,
                readahead=False,
                meminit=False,
                max_readers=32,
            )

        with ENVIRONMENTS[key].begin() as txn:
            data = txn.get(
                ref["key"].encode("utf-8")
            )

        if data is None:
            raise KeyError(
                f"Missing LMDB key: {ref}"
            )

        with Image.open(io.BytesIO(data)) as image:
            return image.convert("RGB")

    raise ValueError(f"Unknown image type: {ref}")


def choose(mask, n, category):
    ids = samples.index[mask].tolist()
    ids = sorted(ids)

    if not ids:
        raise RuntimeError(
            f"No candidates for {category}"
        )

    selected = RNG.choice(
        ids,
        size=min(n, len(ids)),
        replace=False,
    ).tolist()

    print(
        f"{category}: "
        f"candidates={len(ids)}, "
        f"selected={len(selected)}"
    )

    for rid in selected:
        SELECTED.append({
            "category": category,
            "record_id": rid,
            "candidate_count": len(ids),
            "selection": "seeded_random",
        })

    return selected


def show_image(ax, rid):
    image = load_image(
        samples.loc[rid, "image_ref"]
    )

    ax.imshow(image)
    ax.axis("off")

    return image


def prediction_line(rid, model):
    value = texts.loc[rid, model]

    if value == "":
        value = "<EMPTY>"

    state = (
        "OK"
        if correct.loc[rid, model] == 1
        else "ERROR"
    )

    return (
        f"{LABELS[model]}: {value} "
        f"[{state}]"
    )


def save_figure(fig, name):
    for extension in ["png", "svg"]:
        path = OUT / f"{name}.{extension}"

        fig.savefig(
            path,
            dpi=220,
            bbox_inches="tight",
            facecolor="white",
        )

    plt.close(fig)

    print("Saved:", name)


def single_panel(groups, models, name, title):
    entries = [
        (label, rid)
        for label, ids in groups
        for rid in ids
    ]

    fig, axes = plt.subplots(
        len(entries),
        2,
        figsize=(12, 2.4 * len(entries)),
        gridspec_kw={
            "width_ratios": [1.0, 1.5]
        },
        squeeze=False,
    )

    fig.suptitle(
        title,
        fontsize=16,
        fontweight="bold",
    )

    for i, (label, rid) in enumerate(entries):
        image_ax, text_ax = axes[i]

        show_image(image_ax, rid)

        image_ax.set_title(
            label,
            fontsize=10,
        )

        text_ax.axis("off")

        lines = [
            f"GT: {samples.loc[rid, 'gt_raw']}",
            "",
        ]

        lines += [
            prediction_line(rid, model)
            for model in models
        ]

        text_ax.text(
            0.02,
            0.5,
            "\n".join(lines),
            va="center",
            ha="left",
            fontsize=10,
            family="monospace",
            wrap=True,
        )

    fig.tight_layout(
        rect=[0, 0, 1, 0.96]
    )

    save_figure(fig, name)


def paired_panel(
    ids,
    models,
    reference_variant,
    degraded_variant,
    name,
    title,
):
    fig, axes = plt.subplots(
        len(ids),
        2,
        figsize=(13, 3.6 * len(ids)),
        squeeze=False,
    )

    fig.suptitle(
        title,
        fontsize=16,
        fontweight="bold",
    )

    for i, rid in enumerate(ids):
        pair_id = samples.loc[rid, "pair_id"]

        pair = samples.loc[
            samples["pair_id"].eq(pair_id)
        ]

        for j, variant in enumerate([
            reference_variant,
            degraded_variant,
        ]):
            matching = pair.loc[
                pair["variant"].eq(variant)
            ]

            assert len(matching) == 1

            current = matching.index[0]

            ax = axes[i, j]

            show_image(ax, current)

            lines = [
                f"{variant.upper()} | "
                f"GT: {samples.loc[current, 'gt_raw']}"
            ]

            lines += [
                prediction_line(current, model)
                for model in models
            ]

            ax.set_title(
                "\n".join(lines),
                fontsize=9,
                family="monospace",
                loc="left",
                pad=10,
            )

            SELECTED.append({
                "category": name + "_paired",
                "record_id": current,
                "candidate_count": None,
                "selection": "paired_counterpart",
            })

    fig.tight_layout(
        rect=[0, 0, 1, 0.96],
        h_pad=3.0,
    )

    save_figure(fig, name)


heading("STAGE 04.7.2 - VISUAL EXAMPLES")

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
""", conn).set_index("record_id")

predictions = pd.read_sql_query("""
    SELECT
        record_id,
        predictor,
        pred_raw,
        pred_normalized,
        exact_match,
        edit_distance
    FROM predictions
""", conn)

conn.close()

assert len(samples) == 33675
assert len(predictions) == 235725


def matrix(field):
    result = predictions.pivot(
        index="record_id",
        columns="predictor",
        values=field,
    ).reindex(
        index=samples.index,
        columns=PREDICTORS,
    )

    assert not result.isna().any().any()

    return result


texts = matrix("pred_raw")
normalized = matrix("pred_normalized")
correct = matrix("exact_match").astype(int)
edits = matrix("edit_distance")

e1 = samples["variant"].isin(
    ["single", "dark", "LR"]
)

assert int(e1.sum()) == 22716


# ----------------------------------------------------------
# 1. Model specialization
# ----------------------------------------------------------

heading("1. MODEL SPECIALIZATION")

occ = samples["factor"].eq("occlusion")
ori = samples["factor"].eq("orientation")

a_only = (
    correct["abinet"].eq(1)
    & correct["svtrv2-s"].eq(0)
)

s_only = (
    correct["svtrv2-s"].eq(1)
    & correct["abinet"].eq(0)
)

groups = [
    (
        "Occlusion: ABINet correct",
        choose(
            e1 & occ & a_only,
            3,
            "occlusion_abinet_only",
        ),
    ),
    (
        "Occlusion: SVTRv2-S correct",
        choose(
            e1 & occ & s_only,
            3,
            "occlusion_svtr_only",
        ),
    ),
    (
        "Orientation: ABINet correct",
        choose(
            e1 & ori & a_only,
            3,
            "orientation_abinet_only",
        ),
    ),
    (
        "Orientation: SVTRv2-S correct",
        choose(
            e1 & ori & s_only,
            3,
            "orientation_svtr_only",
        ),
    ),
]

single_panel(
    groups,
    ["abinet", "svtrv2-s", "parseq"],
    "01_model_specialization",
    "Model specialization: contrasting examples",
)


# ----------------------------------------------------------
# 2. Low-light degradation
# ----------------------------------------------------------

heading("2. LOW-LIGHT DEGRADATION")

lstr_dark = (
    samples["dataset_id"].eq("LSTR")
    & samples["variant"].eq("dark")
)

all_wrong = correct[MODELS].sum(axis=1).eq(0)

lstr_ids = choose(
    lstr_dark & all_wrong,
    4,
    "low_light_all_wrong",
)

paired_panel(
    lstr_ids,
    MODELS,
    "lit",
    "dark",
    "02_low_light_degradation",
    "Paired low-light degradation",
)


# ----------------------------------------------------------
# 3. Resolution degradation
# ----------------------------------------------------------

heading("3. RESOLUTION DEGRADATION")

tz_lr = (
    samples["dataset_id"].eq("TextZoom")
    & samples["variant"].eq("LR")
)

tz_ids = []

for severity in ["easy", "medium", "hard"]:
    mask = (
        tz_lr
        & samples["severity"].eq(severity)
        & correct["parseq"].eq(1)
        & correct["svtrv2-s"].eq(0)
    )

    tz_ids += choose(
        mask,
        2,
        f"textzoom_{severity}_parseq_correct",
    )

paired_panel(
    tz_ids,
    ["abinet", "parseq", "svtrv2-s"],
    "HR",
    "LR",
    "03_resolution_degradation",
    "Paired resolution degradation",
)


# ----------------------------------------------------------
# 4. Autoregressive decoding
# ----------------------------------------------------------

heading("4. DECODING TRANSITIONS")

ar_fixed = (
    correct["parseq_nar"].eq(0)
    & correct["parseq_ar"].eq(1)
)

ar_spoiled = (
    correct["parseq_nar"].eq(1)
    & correct["parseq_ar"].eq(0)
)

refine_fixed = (
    correct["parseq_ar"].eq(0)
    & correct["parseq"].eq(1)
)

refine_spoiled = (
    correct["parseq_ar"].eq(1)
    & correct["parseq"].eq(0)
)

groups = [
    (
        "AR corrects NAR",
        choose(e1 & ar_fixed, 3, "ar_fixed"),
    ),
    (
        "AR spoils NAR",
        choose(e1 & ar_spoiled, 3, "ar_spoiled"),
    ),
    (
        "Refinement corrects AR",
        choose(
            e1 & refine_fixed,
            3,
            "refinement_fixed",
        ),
    ),
    (
        "Refinement spoils AR",
        choose(
            e1 & refine_spoiled,
            3,
            "refinement_spoiled",
        ),
    ),
]

single_panel(
    groups,
    ["parseq_nar", "parseq_ar", "parseq"],
    "04_decoding_transitions",
    "Positive and negative decoding effects",
)


# ----------------------------------------------------------
# 5. Unexpected zeros
# ----------------------------------------------------------

heading("5. UNEXPECTED ZEROS")

gt_without_zero = (
    ~samples["gt_normalized"]
    .str.contains("0", regex=False)
)

nar_zero = (
    normalized["parseq_nar"]
    .str.contains("0", regex=False)
)

ar_zero = (
    normalized["parseq_ar"]
    .str.contains("0", regex=False)
)

refine_zero = (
    normalized["parseq"]
    .str.contains("0", regex=False)
)

zero_base = lstr_dark & gt_without_zero

new_zero = choose(
    zero_base & ~nar_zero & ar_zero,
    4,
    "zero_introduced_by_ar",
)

persistent_zero = choose(
    zero_base & nar_zero & ar_zero,
    3,
    "zero_persistent",
)

removed_zero = choose(
    zero_base & nar_zero & ~ar_zero,
    2,
    "zero_removed_by_ar",
)

paired_panel(
    new_zero + persistent_zero + removed_zero,
    ["parseq_nar", "parseq_ar", "parseq"],
    "lit",
    "dark",
    "05_unexpected_zeros",
    "Unexpected zeros under low light",
)


# ----------------------------------------------------------
# 6. Shared failure cases
# ----------------------------------------------------------

heading("6. SHARED FAILURES")

groups = []

for factor in [
    "low_light",
    "low_resolution",
    "occlusion",
    "curvature",
    "orientation",
    "artistic",
    "competing_text",
    "perspective",
]:
    mask = (
        e1
        & samples["factor"].eq(factor)
        & all_wrong
    )

    ids = choose(
        mask,
        1,
        f"shared_failure_{factor}",
    )

    groups.append((factor, ids))

single_panel(
    groups,
    MODELS,
    "06_shared_failures",
    "Examples not recognized by any model",
)


# ----------------------------------------------------------
# 7. Save selected original images and predictions
# ----------------------------------------------------------

heading("7. EXPORT SELECTED CASES")

originals = OUT / "original_images"
originals.mkdir(exist_ok=True)

selection = pd.DataFrame(SELECTED)

selection = selection.merge(
    samples.reset_index(),
    on="record_id",
    how="left",
    validate="many_to_one",
)

for predictor in PREDICTORS:
    selection[predictor + "_prediction"] = (
        selection["record_id"]
        .map(texts[predictor])
    )

    selection[predictor + "_correct"] = (
        selection["record_id"]
        .map(correct[predictor])
    )

    selection[predictor + "_edit_distance"] = (
        selection["record_id"]
        .map(edits[predictor])
    )

image_paths = {}

for rid in sorted(selection["record_id"].unique()):
    filename = (
        hashlib.sha256(
            rid.encode("utf-8")
        ).hexdigest()[:20]
        + ".png"
    )

    image = load_image(
        samples.loc[rid, "image_ref"]
    )

    image.save(originals / filename)

    image_paths[rid] = (
        "original_images/" + filename
    )

selection["exported_image"] = (
    selection["record_id"].map(image_paths)
)

selection.to_csv(
    OUT / "selected_visual_cases.csv",
    index=False,
    encoding="utf-8-sig",
)

for env in ENVIRONMENTS.values():
    env.close()


# ----------------------------------------------------------
# 8. Audit
# ----------------------------------------------------------

heading("8. FINAL AUDIT")

assert sha256(DB) == db_hash

figure_names = [
    "01_model_specialization",
    "02_low_light_degradation",
    "03_resolution_degradation",
    "04_decoding_transitions",
    "05_unexpected_zeros",
    "06_shared_failures",
]

for name in figure_names:
    for extension in ["png", "svg"]:
        path = OUT / f"{name}.{extension}"

        assert path.exists()
        assert path.stat().st_size > 0

assert selection["exported_image"].notna().all()

audit = {
    "stage": "04.7.2",
    "status": "ok",
    "seed": SEED,
    "selection_rows": len(selection),
    "unique_images": len(image_paths),
    "figures": len(figure_names),
    "database_unchanged": True,
    "database_sha256": db_hash,
    "selection_method": (
        "Seeded random sampling within "
        "predefined analytical categories"
    ),
    "limitations": [
        "Examples are conditional on selection criteria.",
        "Examples are illustrative, not representative "
        "of the full population.",
        "Image inspection cannot establish internal "
        "model mechanisms.",
        "No additional inference was performed.",
    ],
}

(OUT / "visual_examples_audit.json").write_text(
    json.dumps(
        audit,
        ensure_ascii=False,
        indent=2,
    ),
    encoding="utf-8",
)

print("Selection rows:", len(selection))
print("Unique images:", len(image_paths))
print("Figures:", len(figure_names))
print("Database unchanged: PASSED")
print("Output:", OUT)

heading("STAGE 04.7.2 AUDIT PASSED")
