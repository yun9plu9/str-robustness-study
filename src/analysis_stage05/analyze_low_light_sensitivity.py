"""Exploratory sensitivity analysis of extreme low-light images."""

import hashlib
import json
import sqlite3
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "results/analysis_stage04"
ORIGINAL = ROOT / "results/analysis_v2"
OUT = ROOT / "results/analysis_stage05/low_light_sensitivity"
DB = BASE / "analysis.sqlite"

MODELS = ["crnn", "trba", "abinet", "parseq", "svtrv2-s"]
NAMES = ["CRNN", "TRBA", "ABINet", "PARSeq", "SVTRv2-S"]
COLORS = ["#808080", "#D97706", "#16A34A", "#2563EB", "#9333EA"]

FACTORS = [
    "perspective", "occlusion", "low_light",
    "low_resolution", "curvature", "orientation",
    "artistic", "competing_text"
]

FACTOR_NAMES = [
    "Perspective", "Occlusion", "Low light",
    "Low resolution", "Curvature", "Orientation",
    "Artistic", "Competing text"
]


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def metrics(g):
    return {
        "n": len(g),
        "WA_pct": 100 * g["exact_match"].mean(),
        "CER_pct": 100 * g["edit_distance"].sum()
                   / g["gt_length"].sum(),
        "NED_pct": 100 * g["ned"].mean()
    }


def save_figure(fig, name):
    for ext in ["png", "svg"]:
        fig.savefig(
            OUT / f"{name}.{ext}",
            dpi=200,
            bbox_inches="tight",
            facecolor="white"
        )
    svg = OUT / f"{name}.svg"
    data = svg.read_bytes()
    svg.write_bytes(
        b"\n".join(line.rstrip(b" \t\r")
                   for line in data.splitlines()) + b"\n"
    )
    plt.close(fig)
    print("Figure saved:", name)


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    source_paths = [
        DB,
        BASE / "brightness/lstr_image_properties.csv",
        ORIGINAL / "e1_factor_metrics.csv",
        ORIGINAL / "e1_matrix_wa_pct.csv",
        ORIGINAL / "e2_paired_degradation.csv"
    ]

    hashes_before = {
        str(p.relative_to(ROOT)): sha256(p)
        for p in source_paths
    }

    props = pd.read_csv(
        source_paths[1], encoding="utf-8-sig"
    )

    dark = props[props["variant"] == "dark"].copy()

    assert len(dark) == 6588
    assert dark["record_id"].is_unique
    assert dark["pair_id"].is_unique
    assert dark["pair_id"].notna().all()

    dark["quintile"] = pd.qcut(
        dark["mean_brightness"], q=5, labels=False
    ) + 1

    counts = dark["quintile"].value_counts().sort_index()
    assert counts.tolist() == [1318, 1317, 1318, 1317, 1318]

    with sqlite3.connect(
        DB.resolve().as_uri() + "?mode=ro", uri=True
    ) as conn:

        pred = pd.read_sql_query("""
            SELECT s.record_id, s.pair_id, s.variant,
                   s.gt_length, p.predictor,
                   p.exact_match, p.edit_distance, p.ned
            FROM samples s
            JOIN predictions p ON s.record_id = p.record_id
            WHERE s.dataset_id = 'LSTR'
        """, conn)

        pairs = pd.read_sql_query("""
            SELECT pair_id, record_id_a, record_id_b,
                   variant_a, variant_b
            FROM degradation_pairs
            WHERE dataset_id = 'LSTR'
        """, conn)

    assert len(pairs) == 6588
    assert set(pairs["pair_id"]) == set(dark["pair_id"])
    assert set(pairs["variant_a"]) == {"dark"}
    assert set(pairs["variant_b"]) == {"lit"}

    assert set(pairs["record_id_a"]) == set(dark["record_id"])

    pred_dark = pred[pred["variant"] == "dark"].merge(
        dark[["record_id", "quintile"]],
        on="record_id",
        validate="many_to_one"
    )

    rows = []
    pair_rows = []

    for predictor, g in pred_dark.groupby("predictor"):
        assert len(g) == 6588

        groups = [
            (f"Q{q}", g[g["quintile"] == q])
            for q in range(1, 6)
        ]

        groups += [
            ("ALL", g),
            ("Q2-Q5", g[g["quintile"] >= 2])
        ]

        for label, subset in groups:
            rows.append({
                "predictor": predictor,
                "group": label,
                **metrics(subset)
            })

    result = pd.DataFrame(rows)

    pair_groups = dark.set_index("pair_id")["quintile"]

    for predictor, g in pred.groupby("predictor"):
        wide = g.pivot(
            index="pair_id",
            columns="variant",
            values="exact_match"
        ).join(pair_groups)

        assert len(wide) == 6588
        assert not wide.isna().any().any()

        for label, subset in [
            ("ALL", wide),
            ("Q2-Q5", wide[wide["quintile"] >= 2])
        ]:
            lit_wa = 100 * subset["lit"].mean()
            dark_wa = 100 * subset["dark"].mean()

            pair_rows.append({
                "predictor": predictor,
                "group": label,
                "n_pairs": len(subset),
                "lit_WA_pct": lit_wa,
                "dark_WA_pct": dark_wa,
                "WA_loss_pp": lit_wa - dark_wa
            })

    pair_result = pd.DataFrame(pair_rows)

    wa = result.pivot(
        index="predictor", columns="group", values="WA_pct"
    )[["Q1", "Q2", "Q3", "Q4", "Q5", "ALL", "Q2-Q5"]]

    wa["gain_pp"] = wa["Q2-Q5"] - wa["ALL"]

    # Verify original E1 and E2 values.
    e1 = pd.read_csv(source_paths[2])
    e2 = pd.read_csv(source_paths[4])

    old_e1 = e1[e1["factor"] == "low_light"].set_index("model_id")
    old_e2 = e2[e2["dataset_id"] == "lstr"].set_index("model_id")

    all_metrics = result[
        result["group"] == "ALL"
    ].set_index("predictor")

    all_pairs = pair_result[
        pair_result["group"] == "ALL"
    ].set_index("predictor")

    for model in MODELS:
        for new_col, old_col in [
            ("WA_pct", "wa_pct"),
            ("CER_pct", "cer_pct"),
            ("NED_pct", "ned_pct")
        ]:
            assert np.isclose(
                all_metrics.loc[model, new_col],
                old_e1.loc[model, old_col],
                atol=1e-6, rtol=0
            ), (model, new_col)

        for new_col, old_col in [
            ("lit_WA_pct", "wa_ref_pct"),
            ("dark_WA_pct", "wa_deg_pct"),
            ("WA_loss_pp", "delta_wa_pp")
        ]:
            assert np.isclose(
                all_pairs.loc[model, new_col],
                old_e2.loc[model, old_col],
                atol=1e-6, rtol=0
            ), (model, new_col)

    print("Original E1 and E2 agreement: PASSED")

    original_matrix = pd.read_csv(
        source_paths[3]
    ).set_index("factor").loc[FACTORS, MODELS]

    filtered_matrix = original_matrix.copy()

    filtered_matrix.loc["low_light", MODELS] = (
        wa.loc[MODELS, "Q2-Q5"].to_numpy()
    )

    other_factors = [f for f in FACTORS if f != "low_light"]

    assert original_matrix.loc[other_factors].equals(
        filtered_matrix.loc[other_factors]
    )

    assert np.allclose(
        original_matrix.loc["low_light", MODELS],
        wa.loc[MODELS, "ALL"],
        atol=1e-6, rtol=0
    )

    # Save numerical results.
    result.to_csv(OUT / "metrics_by_brightness.csv", index=False)
    pair_result.to_csv(OUT / "paired_degradation.csv", index=False)
    wa.to_csv(OUT / "wa_comparison.csv")

    dark[[
        "record_id", "pair_id", "mean_brightness", "quintile"
    ]].to_csv(OUT / "brightness_groups.csv", index=False)

    filtered_matrix.to_csv(OUT / "e1_matrix_wa_without_q1.csv")

    brightness_summary = dark.groupby("quintile")[
        "mean_brightness"
    ].agg(["count", "min", "median", "max"])

    brightness_summary.to_csv(OUT / "brightness_summary.csv")

    plt.rcParams.update({
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False
    })

    # Figures 01 and 04: accuracy and CER by quintile.
    for metric, ylabel, name in [
        ("WA_pct", "Word accuracy (%)", "01_brightness_accuracy"),
        ("CER_pct", "Character error rate (%)", "04_brightness_cer")
    ]:
        fig, ax = plt.subplots(figsize=(8, 5))

        for model, label, color in zip(MODELS, NAMES, COLORS):
            values = result[
                result["predictor"] == model
            ].set_index("group").loc[
                ["Q1", "Q2", "Q3", "Q4", "Q5"], metric
            ]

            ax.plot(
                range(1, 6), values,
                marker="o", linewidth=2,
                color=color, label=label
            )

        ax.axvspan(0.7, 1.3, color="gray", alpha=0.12)
        ax.set_xticks(range(1, 6), ["Q1", "Q2", "Q3", "Q4", "Q5"])
        ax.set_xlim(0.7, 5.3)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("Mean brightness quintile (dark to bright)")
        ax.set_ylabel(ylabel)
        ax.set_title("LSTR: recognition quality by brightness")
        ax.grid(axis="y", alpha=0.2)
        ax.legend(ncol=3, frameon=False)

        save_figure(fig, name)

    # Figure 02: heatmaps with identical color scales.
    fig, axes = plt.subplots(
        1, 2, figsize=(14, 6),
        layout="constrained"
    )

    for ax, matrix, title in zip(
        axes,
        [original_matrix, filtered_matrix],
        ["Original E1 (LSTR n=6588)", "Without Q1 (LSTR n=5270)"]
    ):
        im = ax.imshow(
            matrix.to_numpy(),
            cmap="RdYlGn", vmin=0, vmax=100,
            aspect="auto"
        )

        ax.set_xticks(range(5), NAMES, rotation=35, ha="right")
        ax.set_yticks(range(8), FACTOR_NAMES)
        ax.set_title(title)

        for i in range(8):
            for j in range(5):
                ax.text(
                    j, i, f"{matrix.iloc[i, j]:.1f}",
                    ha="center", va="center", fontsize=10
                )

        ax.add_patch(plt.Rectangle(
            (-0.5, 1.5), 5, 1,
            fill=False, edgecolor="#2563EB",
            linewidth=2
        ))

    fig.colorbar(im, ax=axes, label="Word accuracy (%)", shrink=0.8)

    save_figure(fig, "02_heatmap_comparison")

    # Standalone filtered heatmap for the presentation.
    fig, ax = plt.subplots(figsize=(9, 6))

    im = ax.imshow(
        filtered_matrix.to_numpy(),
        cmap="RdYlGn", vmin=0, vmax=100,
        aspect="auto"
    )

    ax.set_xticks(range(5), NAMES, rotation=30, ha="right")
    ax.set_yticks(range(8), FACTOR_NAMES)
    ax.set_title("Recognition accuracy by visual difficulty factor")

    for i in range(8):
        for j in range(5):
            ax.text(
                j, i, f"{filtered_matrix.iloc[i, j]:.1f}",
                ha="center", va="center", fontsize=12
            )

    fig.colorbar(im, ax=ax, label="Word accuracy (%)")
    save_figure(fig, "05_heatmap_filtered")


    # Figure 03: paired degradation.
    fig, ax = plt.subplots(figsize=(9, 5))

    loss = pair_result.pivot(
        index="predictor", columns="group", values="WA_loss_pp"
    ).loc[MODELS]

    x = np.arange(len(MODELS))

    for offset, group, label, color in [
        (-0.18, "ALL", "All pairs", "#8993A4"),
        (0.18, "Q2-Q5", "Without Q1", "#0D9488")
    ]:
        bars = ax.bar(
            x + offset, loss[group],
            width=0.36, label=label, color=color
        )

        ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=9)

    ax.set_xticks(x, NAMES)
    ax.set_ylabel("Word accuracy loss (percentage points)")
    ax.set_title("LSTR: paired degradation under low light")
    ax.set_ylim(0, 42)
    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False)

    save_figure(fig, "03_paired_degradation")

    # Final audit.
    hashes_after = {
        str(p.relative_to(ROOT)): sha256(p)
        for p in source_paths
    }

    assert hashes_before == hashes_after

    hardest_original = original_matrix.idxmin()
    hardest_filtered = filtered_matrix.idxmin()

    print("\n=== HARDEST FACTOR BY MODEL (WA) ===")
    print(pd.DataFrame({
        "original": hardest_original,
        "without_Q1": hardest_filtered
    }).to_string())

    print("\n=== ACCURACY COMPARISON ===")
    print(wa.loc[MODELS].round(2).to_string())

    audit = {
        "status": "PASSED",
        "analysis_type": "post_hoc_sensitivity_analysis",
        "n_dark": 6588,
        "n_excluded_q1": 1318,
        "n_retained": 5270,
        "quintile_counts": counts.tolist(),
        "original_e1_e2_agreement": True,
        "other_heatmap_rows_unchanged": True,
        "source_files_unchanged": True,
        "source_sha256": hashes_before,
        "hardest_factor_original": hardest_original.to_dict(),
        "hardest_factor_without_q1": hardest_filtered.to_dict(),
        "additional_inference": False,
        "statistical_inference": False
    }

    with (OUT / "audit.json").open("w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)

    print("\nSource files unchanged: PASSED")
    print("Additional inference: NONE")
    print("Figures: 5 PNG + 5 SVG")
    print("LOW LIGHT SENSITIVITY FINAL AUDIT PASSED")


if __name__ == "__main__":
    main()
