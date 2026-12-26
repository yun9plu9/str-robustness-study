from pathlib import Path
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/benchmark"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

# Measurements recorded during stage 02
benchmark = pd.DataFrame([
    ["crnn", 8, 32, 119.03, 32, 658.76],
    ["trba", 4, 8, 17.26, 64, 389.07],
    ["abinet", 6, 16, 7.10, 64, 215.59],
    ["parseq", 6, 8, 8.59, 64, 278.16],
    ["svtrv2-s", 8, 1, 10.99, 1, 106.71],
], columns=[
    "model_id",
    "cpu_threads",
    "cpu_batch_size",
    "cpu_images_per_sec",
    "gpu_batch_size",
    "gpu_images_per_sec",
])

labels = {
    "crnn": "CRNN",
    "trba": "TRBA",
    "abinet": "ABINet",
    "parseq": "PARSeq",
    "svtrv2-s": "SVTRv2-S",
}

colors = {
    "crnn": "#64748b",
    "trba": "#2563eb",
    "abinet": "#059669",
    "parseq": "#dc2626",
    "svtrv2-s": "#9333ea",
}

quality = pd.read_csv(OUT / "overall_metrics.csv")

df = benchmark.merge(
    quality,
    on="model_id",
    validate="one_to_one",
)

assert len(df) == 5
assert df["n"].eq(33675).all()

df["gpu_cpu_speedup"] = (
    df["gpu_images_per_sec"]
    / df["cpu_images_per_sec"]
)

df["model"] = df["model_id"].map(labels)

df.to_csv(
    OUT / "computational_efficiency.csv",
    index=False,
    encoding="utf-8-sig",
    float_format="%.6f",
)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def save(fig, name):
    fig.tight_layout()

    for ext in ["png", "svg"]:
        fig.savefig(
            FIG / f"{name}.{ext}",
            dpi=200,
            bbox_inches="tight",
        )

    plt.close(fig)
    print(f"Saved: {name}")


# CPU and GPU throughput
for device, title in [
    ("cpu", "CPU throughput"),
    ("gpu", "GPU throughput (Tesla T4)"),
]:
    column = f"{device}_images_per_sec"

    part = df.sort_values(column)

    fig, ax = plt.subplots(figsize=(9, 5))

    bars = ax.barh(
        part["model"],
        part[column],
        color=part["model_id"].map(colors),
    )

    ax.bar_label(
        bars,
        fmt="%.1f",
        padding=5,
    )

    ax.set_xlabel("Images per second")
    ax.set_title(title)
    ax.set_xlim(0, part[column].max() * 1.2)
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)

    save(fig, f"{device}_throughput")


# Accuracy vs GPU throughput
fig, ax = plt.subplots(figsize=(9, 6))

for _, row in df.iterrows():
    x = row["gpu_images_per_sec"]
    y = row["wa_pct"]

    ax.scatter(
        x,
        y,
        s=100,
        color=colors[row["model_id"]],
    )

    ax.annotate(
        row["model"],
        (x, y),
        xytext=(7, 7),
        textcoords="offset points",
    )

ax.set_xlabel("GPU throughput (images per second)")
ax.set_ylabel("Overall word accuracy (%)")
ax.set_title("Accuracy vs computational efficiency")
ax.set_xlim(0, df["gpu_images_per_sec"].max() * 1.2)
ax.set_ylim(0, 100)
ax.grid(alpha=0.2)

save(fig, "accuracy_vs_gpu_speed")

print("\nEFFICIENCY SUMMARY")

print(
    df[[
        "model",
        "wa_pct",
        "cpu_images_per_sec",
        "gpu_images_per_sec",
        "gpu_cpu_speedup",
    ]].round(2).to_string(index=False)
)

print("\nALL CHECKS PASSED")
