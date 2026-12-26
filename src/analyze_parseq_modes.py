from pathlib import Path
import json
import hashlib
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/parseq_e5_v1"
OUT = ROOT / "results/analysis_v2/figures"

OUT.mkdir(parents=True, exist_ok=True)

# Verify exported files
audit = json.loads(
    (DATA / "final_audit.json").read_text(
        encoding="utf-8-sig"
    )
)

assert audit["status"] == "ok"

for name, expected in audit["files"].items():
    actual = hashlib.sha256(
        (DATA / name).read_bytes()
    ).hexdigest()

    assert actual == expected, name

print("FILE INTEGRITY: OK")

metrics = pd.read_csv(DATA / "e5_factor_metrics.csv")
transitions = pd.read_csv(DATA / "e5_transitions.csv")
speed = pd.read_csv(DATA / "e5_pilot_speed.csv")

labels = {
    "perspective": "Perspective",
    "occlusion": "Occlusion",
    "low_light": "Low light",
    "low_resolution": "Low resolution",
    "curvature": "Curvature",
    "orientation": "Orientation",
    "artistic": "Artistic text",
    "competing_text": "Competing text",
}

factors = list(labels)

table = metrics.pivot(
    index="factor",
    columns="mode",
    values="wa_pct"
).reindex(
    index=factors,
    columns=["nar", "ar", "ar_refine"]
)

assert table.notna().all().all()

table["AR gain"] = table["ar"] - table["nar"]
table["Refinement gain"] = (
    table["ar_refine"] - table["ar"]
)
table["Total gain"] = (
    table["ar_refine"] - table["nar"]
)

print("\n=== ACCURACY BY FACTOR (%) ===")
print(table.round(2).to_string())

print("\n=== PILOT SPEED ===")
print(speed.round(2).to_string(index=False))

print("\n=== TRANSITIONS BY FACTOR ===")

print(
    transitions[
        transitions["factor"].isin(factors)
    ][[
        "factor", "before", "after",
        "fixed_pct", "spoiled_pct", "net_wa_pp"
    ]].round(2).to_string(index=False)
)

# Visualization
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

fig, axes = plt.subplots(
    1, 2, figsize=(15, 7), sharey=True
)

comparisons = [
    ("nar", "ar", "Sequential decoding"),
    ("ar", "ar_refine", "Additional refinement"),
]

y = np.arange(len(factors))

for ax, (before, after, title) in zip(
    axes, comparisons
):
    part = transitions[
        transitions["before"].eq(before)
        & transitions["after"].eq(after)
    ].set_index("factor").reindex(factors)

    assert part["fixed_pct"].notna().all()

    ax.barh(
        y, part["fixed_pct"],
        color="#059669",
        label="Corrected predictions"
    )

    ax.barh(
        y, -part["spoiled_pct"],
        color="#dc2626",
        label="Spoiled predictions"
    )

    ax.scatter(
        part["net_wa_pp"], y,
        color="#111827",
        marker="D", s=35,
        zorder=5,
        label="Net accuracy gain"
    )

    ax.axvline(0, color="gray", linewidth=1)
    ax.set_title(title)
    ax.set_xlabel("Percentage points")
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)

axes[0].set_yticks(y, list(labels.values()))
axes[0].invert_yaxis()

xmin = -max(transitions["spoiled_pct"].max() * 1.2, 1)
xmax = max(transitions["fixed_pct"].max() * 1.2, 1)

for ax in axes:
    ax.set_xlim(xmin, xmax)

handles, legend_labels = axes[0].get_legend_handles_labels()

fig.legend(
    handles, legend_labels,
    loc="lower center",
    ncol=3
)

fig.suptitle(
    "PARSeq: effects of decoding and refinement",
    fontsize=15
)

fig.tight_layout(rect=[0, 0.08, 1, 0.94])

for ext in ["png", "svg"]:
    fig.savefig(
        OUT / f"e5_decoding_effects.{ext}",
        dpi=200,
        bbox_inches="tight"
    )

plt.close(fig)

print("\nALL E5 ANALYSIS CHECKS PASSED")
