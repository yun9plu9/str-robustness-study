from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/analysis_v2"
OUT = DATA / "figures"
OUT.mkdir(parents=True, exist_ok=True)

MODELS = ["crnn", "trba", "abinet", "parseq", "svtrv2-s"]

LABELS = {
    "crnn": "CRNN",
    "trba": "TRBA",
    "abinet": "ABINet",
    "parseq": "PARSeq",
    "svtrv2-s": "SVTRv2-S",
}

COLORS = {
    "crnn": "#64748b",
    "trba": "#2563eb",
    "abinet": "#059669",
    "parseq": "#dc2626",
    "svtrv2-s": "#9333ea",
}

FACTORS = {
    "perspective": "Perspective",
    "occlusion": "Occlusion",
    "low_light": "Low light",
    "low_resolution": "Low resolution",
    "curvature": "Curvature",
    "orientation": "Orientation",
    "artistic": "Artistic text",
    "competing_text": "Competing text",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def save(fig, name):
    fig.tight_layout()

    for ext in ["png", "svg"]:
        fig.savefig(
            OUT / f"{name}.{ext}",
            dpi=200,
            bbox_inches="tight",
        )

    plt.close(fig)
    print(f"Saved: {name}")


def style_axis(ax):
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)


# E1: heatmaps
e1 = pd.read_csv(DATA / "e1_factor_metrics.csv")

for metric, title, cmap in [
    ("wa_pct", "Word accuracy (%)", "RdYlGn"),
    ("cer_pct", "Character error rate (%)", "RdYlGn_r"),
    ("ned_pct", "Normalized edit distance (%)", "RdYlGn_r"),
]:
    matrix = e1.pivot(
        index="factor",
        columns="model_id",
        values=metric,
    ).reindex(
        index=list(FACTORS),
        columns=MODELS,
    )

    assert matrix.notna().all().all()

    values = matrix.to_numpy()

    fig, ax = plt.subplots(figsize=(10, 6))

    im = ax.imshow(
        values,
        cmap=cmap,
        aspect="auto",
        vmin=0,
        vmax=max(100, values.max()),
    )

    ax.set_xticks(
        range(len(MODELS)),
        [LABELS[m] for m in MODELS],
    )

    ax.set_yticks(
        range(len(FACTORS)),
        list(FACTORS.values()),
    )

    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            ax.text(
                j, i,
                f"{values[i, j]:.1f}",
                ha="center",
                va="center",
                color="black",
            )

    ax.set_title(title, pad=15)
    fig.colorbar(im, ax=ax, shrink=0.85)

    save(fig, f"e1_heatmap_{metric}")


# E2: reference vs degraded accuracy
e2 = pd.read_csv(DATA / "e2_paired_degradation.csv")

for dataset, title, ref_label, deg_label in [
    ("lstr", "Low-light degradation", "Lit", "Dark"),
    ("textzoom", "Resolution degradation", "HR", "LR"),
]:
    part = (
        e2[e2["dataset_id"].eq(dataset)]
        .set_index("model_id")
        .reindex(MODELS)
    )

    x = np.arange(len(MODELS))
    width = 0.34

    fig, ax = plt.subplots(figsize=(10, 5))

    ref = ax.bar(
        x - width / 2,
        part["wa_ref_pct"],
        width,
        label=ref_label,
        color="#94a3b8",
    )

    deg = ax.bar(
        x + width / 2,
        part["wa_deg_pct"],
        width,
        label=deg_label,
        color="#2563eb",
    )

    ax.bar_label(ref, fmt="%.1f", fontsize=9)
    ax.bar_label(deg, fmt="%.1f", fontsize=9)

    ax.set_xticks(x, [LABELS[m] for m in MODELS])
    ax.set_ylim(0, 110)
    ax.set_ylabel("Word accuracy (%)")
    ax.set_title(title)
    ax.legend()

    style_axis(ax)
    save(fig, f"e2_reference_vs_degraded_{dataset}")


# E2: accuracy loss
fig, ax = plt.subplots(figsize=(10, 5))

x = np.arange(len(MODELS))
width = 0.34

for dataset, label, offset, color in [
    ("lstr", "Low light", -width / 2, "#334155"),
    ("textzoom", "Low resolution", width / 2, "#0891b2"),
]:
    part = (
        e2[e2["dataset_id"].eq(dataset)]
        .set_index("model_id")
        .reindex(MODELS)
    )

    bars = ax.bar(
        x + offset,
        part["delta_wa_pp"],
        width,
        label=label,
        color=color,
    )

    ax.bar_label(bars, fmt="%.1f", fontsize=9)

ax.set_xticks(x, [LABELS[m] for m in MODELS])
ax.set_ylabel("Accuracy loss (percentage points)")
ax.set_title("Paired accuracy degradation")
ax.legend()
ax.margins(y=0.15)

style_axis(ax)
save(fig, "e2_accuracy_loss")


# E3: occlusion severity
ost = pd.read_csv(DATA / "e3_ost_severity.csv")

ost["group"] = (
    ost["severity"].fillna(ost["subset"])
    .astype(str)
    .str.lower()
)

groups = ["weak", "heavy"]

assert set(ost["group"]) == set(groups), ost["group"].unique()

fig, ax = plt.subplots(figsize=(8, 5))

for model in MODELS:
    part = (
        ost[ost["model_id"].eq(model)]
        .set_index("group")
        .reindex(groups)
    )

    ax.plot(
        groups,
        part["wa_pct"],
        marker="o",
        linewidth=2,
        markersize=7,
        color=COLORS[model],
        label=LABELS[model],
    )

ax.set_ylim(0, 100)
ax.set_ylabel("Word accuracy (%)")
ax.set_xlabel("Occlusion group")
ax.set_title("Accuracy by occlusion severity")
ax.legend()

style_axis(ax)
save(fig, "e3_occlusion_severity")


# E3: TextZoom difficulty
tz = pd.read_csv(DATA / "e3_textzoom_severity.csv")

tz["group"] = (
    tz["severity"].fillna(tz["subset"])
    .astype(str)
    .str.lower()
)

tz["variant"] = tz["variant"].str.lower()
groups = ["easy", "medium", "hard"]

assert set(tz["group"]) == set(groups), tz["group"].unique()

for variant in ["hr", "lr"]:
    fig, ax = plt.subplots(figsize=(8, 5))

    for model in MODELS:
        part = (
            tz[
                tz["model_id"].eq(model)
                & tz["variant"].eq(variant)
            ]
            .set_index("group")
            .reindex(groups)
        )

        ax.plot(
            groups,
            part["wa_pct"],
            marker="o",
            linewidth=2,
            markersize=7,
            color=COLORS[model],
            label=LABELS[model],
        )

    ax.set_ylim(0, 100)
    ax.set_ylabel("Word accuracy (%)")
    ax.set_xlabel("Difficulty group")
    ax.set_title(
        f"TextZoom accuracy: {variant.upper()}"
    )
    ax.legend()

    style_axis(ax)
    save(fig, f"e3_textzoom_{variant}")


# E3: TextZoom paired accuracy loss
pairs = pd.read_csv(DATA / "e3_textzoom_paired.csv")
pairs["subset"] = pairs["subset"].str.lower()

fig, ax = plt.subplots(figsize=(8, 5))

for model in MODELS:
    part = (
        pairs[pairs["model_id"].eq(model)]
        .set_index("subset")
        .reindex(groups)
    )

    assert part["delta_wa_pp"].notna().all()

    ax.plot(
        groups,
        part["delta_wa_pp"],
        marker="o",
        linewidth=2,
        markersize=7,
        color=COLORS[model],
        label=LABELS[model],
    )

ax.set_ylabel("Accuracy loss (percentage points)")
ax.set_xlabel("Difficulty group")
ax.set_title("TextZoom degradation by difficulty")
ax.legend()

style_axis(ax)
save(fig, "e3_textzoom_accuracy_loss")

print("\nALL FIGURES GENERATED")
