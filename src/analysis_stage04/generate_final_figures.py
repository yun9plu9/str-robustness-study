import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "results" / "analysis_stage04"
OUT = BASE / "figures"
DB = BASE / "analysis.sqlite"

OUT.mkdir(parents=True, exist_ok=True)

MODELS = [
    "crnn", "trba", "abinet",
    "parseq", "svtrv2-s",
]

LABELS = {
    "crnn": "CRNN",
    "trba": "TRBA",
    "abinet": "ABINet",
    "parseq": "PARSeq",
    "svtrv2-s": "SVTRv2-S",
}

COLORS = {
    "crnn": "#8C96A0",
    "trba": "#D99A36",
    "abinet": "#3977B8",
    "parseq": "#27866F",
    "svtrv2-s": "#8662AD",
}

FACTORS = {
    "perspective": "Перспектива",
    "occlusion": "Окклюзия",
    "low_light": "Освещение",
    "low_resolution": "Разрешение",
    "curvature": "Кривизна",
    "orientation": "Ориентация",
    "artistic": "Стилизация",
    "competing_text": "Конкурирующий текст",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "grid.alpha": 0.22,
    "legend.frameon": False,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "svg.fonttype": "none",
})

CREATED = []


def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()


def read(relative_path):
    return pd.read_csv(BASE / relative_path)


def ordered(df):
    return df.set_index("model").loc[MODELS]


def save(fig, name, note=None):
    if note:
        fig.text(
            0.02, 0.015,
            note,
            fontsize=9,
            color="#555555",
            va="bottom",
        )

    fig.tight_layout(
        rect=[0, 0.07 if note else 0.02, 1, 0.96]
    )

    for ext in ["png", "svg"]:
        path = OUT / f"{name}.{ext}"

        fig.savefig(
            path,
            dpi=300,
            bbox_inches="tight",
        )

        CREATED.append(path)

    plt.close(fig)

    print("Saved:", name)


def bar_labels(ax, bars, decimals=1):
    ax.bar_label(
        bars,
        fmt=f"%.{decimals}f",
        padding=3,
        fontsize=10,
    )


def ci_errors(center, low, high):
    center = np.asarray(center, dtype=float)
    low = np.asarray(low, dtype=float)
    high = np.asarray(high, dtype=float)

    return np.vstack([
        np.maximum(0, center - low),
        np.maximum(0, high - center),
    ])


db_hash = sha256(DB)

source_files = sorted(BASE.rglob("*.csv"))

source_hashes = {
    str(path.relative_to(BASE)): sha256(path)
    for path in source_files
}

print("=" * 72)
print("STAGE 04.7.3 - FINAL SCIENTIFIC FIGURES")
print("=" * 72)


# ==========================================================
# 1. Overall model metrics
# ==========================================================

metrics = read(
    "statistics/model_confidence_intervals.csv"
)

overall = ordered(
    metrics.loc[metrics["scope"].eq("full")]
)

assert overall["n_images"].eq(33675).all()

fig, axes = plt.subplots(
    1, 3,
    figsize=(15, 5),
)

for ax, metric, title, ymax in zip(
    axes,
    ["wa", "cer", "ned"],
    [
        "Точность слов (WA)",
        "Символьная ошибка (CER)",
        "Нормированная ошибка (NED)",
    ],
    [100, 30, 30],
):
    values = overall[f"{metric}_pct"]

    errors = ci_errors(
        values,
        overall[f"{metric}_ci_low"],
        overall[f"{metric}_ci_high"],
    )

    bars = ax.bar(
        [LABELS[m] for m in MODELS],
        values,
        color=[COLORS[m] for m in MODELS],
        yerr=errors,
        capsize=3,
        width=0.68,
    )

    bar_labels(ax, bars, 2)

    ax.set_title(title)
    ax.set_ylabel("%")
    ax.set_ylim(0, ymax)
    ax.tick_params(axis="x", rotation=30)
    ax.grid(axis="y")

fig.suptitle(
    "Интегральная эффективность моделей",
    fontsize=17,
    fontweight="bold",
)

save(
    fig,
    "01_overall_model_metrics",
    "33 675 изображений. "
    "95%-е доверительные интервалы: "
    "кластерный bootstrap.",
)


# ==========================================================
# 2. Model specialization
# ==========================================================

factor_metrics = metrics.loc[
    metrics["scope"].str.startswith("factor:")
].copy()

factor_metrics["factor"] = (
    factor_metrics["scope"]
    .str.replace("factor:", "", regex=False)
)

matrix = factor_metrics.pivot(
    index="factor",
    columns="model",
    values="wa_pct",
).loc[
    list(FACTORS),
    MODELS,
]

fig, axes = plt.subplots(
    1, 2,
    figsize=(14, 6),
    gridspec_kw={"width_ratios": [1.5, 1]},
)

ax = axes[0]

im = ax.imshow(
    matrix.to_numpy(),
    cmap="YlGnBu",
    vmin=0,
    vmax=100,
    aspect="auto",
)

ax.set_xticks(
    range(len(MODELS)),
    [LABELS[m] for m in MODELS],
    rotation=30,
    ha="right",
)

ax.set_yticks(
    range(len(FACTORS)),
    list(FACTORS.values()),
)

for i in range(len(FACTORS)):
    for j in range(len(MODELS)):
        value = matrix.iloc[i, j]

        ax.text(
            j, i,
            f"{value:.1f}",
            ha="center",
            va="center",
            color="white" if value >= 70 else "#202020",
            fontsize=10,
        )

ax.set_title("WA по визуальным категориям")

fig.colorbar(
    im,
    ax=ax,
    label="WA, %",
    shrink=0.85,
)

ax = axes[1]

delta = (
    matrix["abinet"]
    - matrix["svtrv2-s"]
)

y = np.arange(len(delta))

bars = ax.barh(
    y,
    delta,
    color=[
        COLORS["abinet"] if v >= 0
        else COLORS["svtrv2-s"]
        for v in delta
    ],
)

ax.axvline(0, color="#333333", linewidth=1)

ax.set_yticks(
    y,
    [FACTORS[f] for f in delta.index],
)

ax.invert_yaxis()

ax.set_xlim(
    min(-10, delta.min() - 2),
    max(6, delta.max() + 2),
)

ax.bar_label(
    bars,
    fmt="%+.2f",
    padding=4,
)

ax.set_title("ABINet относительно SVTRv2-S")
ax.set_xlabel("Разница WA, п.п.")
ax.grid(axis="x")

fig.suptitle(
    "Специализация моделей в сложных условиях",
    fontsize=17,
    fontweight="bold",
)

save(
    fig,
    "02_model_specialization",
    "Выборка E1: 22 716 изображений. "
    "Категории могут различаться по составу данных.",
)


# ==========================================================
# 3. Paired degradation
# ==========================================================

degradation = read(
    "degradation/degradation_transitions.csv"
)

fig, axes = plt.subplots(
    1, 2,
    figsize=(13, 5),
)

for ax, dataset, title in zip(
    axes,
    ["LSTR", "TextZoom"],
    [
        "Недостаточное освещение",
        "Низкое разрешение",
    ],
):
    part = ordered(
        degradation.loc[
            degradation["dataset"].eq(dataset)
        ]
    )

    values = part["wa_loss_pct"]

    errors = ci_errors(
        values,
        part["wa_loss_ci_low"],
        part["wa_loss_ci_high"],
    )

    bars = ax.bar(
        [LABELS[m] for m in MODELS],
        values,
        color=[COLORS[m] for m in MODELS],
        yerr=errors,
        capsize=4,
    )

    bar_labels(ax, bars, 2)

    ax.set_ylim(0, 45)
    ax.set_ylabel("Потеря WA, п.п.")
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=25)
    ax.grid(axis="y")

fig.suptitle(
    "Устойчивость к парной деградации изображений",
    fontsize=17,
    fontweight="bold",
)

save(
    fig,
    "03_degradation_robustness",
    "LSTR: 6 588 пар. TextZoom: 4 371 пара. "
    "Меньшая потеря WA соответствует большей устойчивости.",
)


# ==========================================================
# 4. Model complementarity
# ==========================================================

oracle = read(
    "complementarity/oracle_combinations.csv"
)

full_oracle = oracle.loc[
    oracle["scope"].eq("full")
].copy()

best = (
    full_oracle
    .sort_values(
        ["n_models", "oracle_wa_pct", "models"],
        ascending=[True, False, True],
    )
    .drop_duplicates("n_models")
    .sort_values("n_models")
)

assert len(best) == 5

distribution = read(
    "complementarity/correctness_distribution.csv"
)

distribution = distribution.loc[
    distribution["scope"].eq("full")
].sort_values("n_correct_models")

fig, axes = plt.subplots(
    1, 2,
    figsize=(13, 5),
)

ax = axes[0]

ax.plot(
    best["n_models"],
    best["oracle_wa_pct"],
    marker="o",
    linewidth=2.5,
    color=COLORS["parseq"],
)

for _, row in best.iterrows():
    ax.annotate(
        f"{row['oracle_wa_pct']:.2f}%",
        (
            row["n_models"],
            row["oracle_wa_pct"],
        ),
        xytext=(0, 10),
        textcoords="offset points",
        ha="center",
    )

ax.set_ylim(75, 87)
ax.set_xticks(range(1, 6))
ax.set_xlabel("Количество моделей")
ax.set_ylabel("Oracle WA, %")
ax.set_title("Потенциал объединения ответов")
ax.grid()

ax = axes[1]

bars = ax.bar(
    distribution["n_correct_models"],
    distribution["share_pct"],
    color=[
        "#B65B55",
        "#A0AAB4",
        "#8B9DAE",
        "#6C8CA6",
        "#518B9A",
        "#27866F",
    ],
)

bar_labels(ax, bars)

ax.set_xticks(range(6))
ax.set_ylim(
    0,
    distribution["share_pct"].max() + 10,
)

ax.set_xlabel(
    "Число правильно распознавших моделей"
)

ax.set_ylabel("Доля изображений, %")
ax.set_title("Распределение совпадений")
ax.grid(axis="y")

fig.suptitle(
    "Взаимодополняемость моделей",
    fontsize=17,
    fontweight="bold",
)

save(
    fig,
    "04_model_complementarity",
    "Oracle WA предполагает выбор правильного ответа "
    "по известному эталону. Это не точность реального ансамбля.",
)


# ==========================================================
# 5. Character error structure
# ==========================================================

operations = read(
    "errors/edit_operation_summary.csv"
)

operations = operations.loc[
    operations["scope"].eq("e1")
].copy()

operation_aliases = {
    "substitution": "substitutions",
    "replace": "substitutions",
    "deletion": "deletions",
    "delete": "deletions",
    "insertion": "insertions",
    "insert": "insertions",
}

operations["operation"] = (
    operations["operation"]
    .replace(operation_aliases)
)

op_matrix = operations.pivot(
    index="model",
    columns="operation",
    values="per_100_gt_chars",
).loc[MODELS]

op_order = [
    "substitutions",
    "deletions",
    "insertions",
]

op_labels = {
    "substitutions": "Замены",
    "deletions": "Удаления",
    "insertions": "Вставки",
}

op_colors = {
    "substitutions": "#3977B8",
    "deletions": "#D99A36",
    "insertions": "#8662AD",
}

fig, ax = plt.subplots(
    figsize=(10, 5.5)
)

bottom = np.zeros(len(MODELS))

for op in op_order:
    values = op_matrix[op].to_numpy()

    bars = ax.bar(
        [LABELS[m] for m in MODELS],
        values,
        bottom=bottom,
        label=op_labels[op],
        color=op_colors[op],
        width=0.62,
    )

    for bar, value, base in zip(
        bars, values, bottom
    ):
        if value >= 0.7:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                base + value / 2,
                f"{value:.2f}",
                ha="center",
                va="center",
                color="white",
                fontsize=10,
            )

    bottom += values

for i, total in enumerate(bottom):
    ax.text(
        i,
        total + 0.35,
        f"CER: {total:.2f}%",
        ha="center",
        fontsize=10,
    )

ax.set_ylim(0, bottom.max() + 4)
ax.set_ylabel("Ошибок на 100 эталонных символов")
ax.set_title("Структура символьных ошибок моделей")
ax.legend(ncol=3, loc="upper right")
ax.grid(axis="y")

save(
    fig,
    "05_character_error_structure",
    "Выборка E1. Сумма трёх типов операций "
    "соответствует CER. Разбиение зависит "
    "от выбранного оптимального выравнивания.",
)


# ==========================================================
# 6. Decoding and text length
# ==========================================================

length = read(
    "final_statistics/decoding_length_diagnostics.csv"
)

x = np.arange(len(length))

fig, axes = plt.subplots(
    1, 2,
    figsize=(13, 5),
)

ax = axes[0]

bars = ax.bar(
    x,
    length["ar_gain_pp"],
    color=COLORS["parseq"],
    width=0.65,
)

bar_labels(ax, bars, 2)

ax.set_xticks(
    x,
    length["length_group"],
)

ax.set_xlabel("Длина эталонного текста")
ax.set_ylabel("Прирост WA, п.п.")
ax.set_title("Польза авторегрессионного декодирования")
ax.set_ylim(0, length["ar_gain_pp"].max() + 3)
ax.grid(axis="y")

ax = axes[1]

ax.plot(
    x,
    length["recovery_pct"],
    marker="o",
    linewidth=2.5,
    label="Исправленные ошибки NAR",
    color=COLORS["parseq"],
)

ax.plot(
    x,
    length["spoilage_pct"],
    marker="s",
    linewidth=2,
    label="Испорченные правильные ответы NAR",
    color="#B65B55",
)

ax.set_xticks(
    x,
    length["length_group"],
)

ax.set_xlabel("Длина эталонного текста")
ax.set_ylabel("Доля переходов, %")
ax.set_title("Исправление и появление ошибок")
ax.legend()
ax.grid()

fig.suptitle(
    "Зависимость эффекта AR от длины текста",
    fontsize=17,
    fontweight="bold",
)

save(
    fig,
    "06_decoding_text_length",
    "E1. Исправления рассчитаны среди ошибок NAR, "
    "ухудшения — среди правильных ответов NAR. "
    "Группа 13+: 335 изображений.",
)


# ==========================================================
# 7. Unexpected zeros and brightness
# ==========================================================

brightness = read(
    "brightness/brightness_group_metrics.csv"
)

brightness = brightness.loc[
    brightness["feature"].eq("mean_brightness")
]

effects = read(
    "brightness/ar_effect_by_brightness.csv"
).sort_values("brightness_group")

fig, axes = plt.subplots(
    1, 2,
    figsize=(14, 5),
)

ax = axes[0]

mode_colors = {
    "NAR": "#8C96A0",
    "AR": "#3977B8",
    "AR+refinement": "#27866F",
}

for mode in [
    "NAR", "AR", "AR+refinement"
]:
    part = brightness.loc[
        brightness["mode"].eq(mode)
    ].sort_values("group")

    ax.plot(
        part["group"],
        part["unexpected_zero_pct"],
        marker="o",
        linewidth=2,
        linestyle="--"
        if mode == "AR+refinement"
        else "-",
        label=mode,
        color=mode_colors[mode],
    )

ax.set_xticks(range(1, 6))
ax.set_xlabel("Группа яркости")
ax.set_ylabel("Предсказания с ошибочным нулём, %")
ax.set_title("Частота ошибочных нулей")
ax.legend()
ax.grid()

ax = axes[1]

x = effects["brightness_group"].to_numpy()
width = 0.34

for offset, value, low, high, color, label in [
    (
        -width / 2,
        "ar_wa_effect_pp",
        "wa_ci_low",
        "wa_ci_high",
        "#27866F",
        "Прирост WA",
    ),
    (
        width / 2,
        "ar_zero_effect_pp",
        "zero_ci_low",
        "zero_ci_high",
        "#B65B55",
        "Прирост ошибочных нулей",
    ),
]:
    ax.bar(
        x + offset,
        effects[value],
        width=width,
        color=color,
        label=label,
        yerr=ci_errors(
            effects[value],
            effects[low],
            effects[high],
        ),
        capsize=3,
    )

ax.axhline(0, color="#333333", linewidth=0.8)
ax.set_xticks(range(1, 6))
ax.set_xlabel("Группа яркости")
ax.set_ylabel("Изменение, п.п.")
ax.set_title("Положительный и отрицательный эффекты AR")
ax.legend()
ax.grid(axis="y")

fig.suptitle(
    "Поведение PARSeq при крайнем затемнении",
    fontsize=17,
    fontweight="bold",
)

save(
    fig,
    "07_unexpected_zeros_brightness",
    "LSTR: 6 450 тёмных изображений без цифры 0 "
    "в эталоне. Группы от самой тёмной (1) "
    "до наиболее светлой (5), по 1 290 изображений. "
    "Интервалы индивидуальные, 95%.",
)


# ==========================================================
# 8. Punctuation sensitivity
# ==========================================================

punctuation = ordered(
    read(
        "annotation_quality/punctuation_sensitivity.csv"
    )
)

x = np.arange(len(MODELS))
width = 0.34

fig, ax = plt.subplots(
    figsize=(10, 5.5)
)

bars1 = ax.bar(
    x - width / 2,
    punctuation["original_wa_pct"],
    width,
    color="#8C96A0",
    label="Основной протокол",
)

bars2 = ax.bar(
    x + width / 2,
    punctuation["alphanumeric_wa_pct"],
    width,
    color="#3977B8",
    label="Без пунктуации",
)

bar_labels(ax, bars1, 2)
bar_labels(ax, bars2, 2)

ax.set_xticks(
    x,
    [LABELS[m] for m in MODELS],
)

ax.set_ylim(0, 100)
ax.set_ylabel("WA, %")
ax.set_title("Чувствительность точности к пунктуации")
ax.legend()
ax.grid(axis="y")

save(
    fig,
    "08_punctuation_sensitivity",
    "33 643 изображения с непустым буквенно-цифровым "
    "эталоном. Альтернативный протокол используется "
    "только для диагностики.",
)


# ==========================================================
# Final audit
# ==========================================================

print("\n" + "=" * 72)
print("FINAL FIGURE AUDIT")
print("=" * 72)

assert len(CREATED) == 16

for path in CREATED:
    assert path.exists()
    assert path.stat().st_size > 0

assert sha256(DB) == db_hash

for path in source_files:
    key = str(path.relative_to(BASE))

    assert sha256(path) == source_hashes[key]

audit = {
    "stage": "04.7.3",
    "status": "ok",
    "figure_count": 8,
    "png_count": 8,
    "svg_count": 8,
    "database_unchanged": True,
    "source_csv_unchanged": True,
    "additional_inference": False,
    "database_sha256": db_hash,
    "source_csv_hashes": source_hashes,
    "figure_hashes": {
        path.name: sha256(path)
        for path in CREATED
    },
    "limitations": [
        "Figures summarize exploratory analyses.",
        "Oracle performance is not actual ensemble accuracy.",
        "Brightness is not a direct readability measure.",
        "Alternative punctuation scoring does not "
        "replace the primary evaluation protocol.",
    ],
}

(OUT / "final_figures_audit.json").write_text(
    json.dumps(
        audit,
        ensure_ascii=False,
        indent=2,
    ),
    encoding="utf-8",
)

print("Scientific figures: 8")
print("PNG files: 8")
print("SVG files: 8")
print("Database unchanged: PASSED")
print("Source CSV files unchanged: PASSED")
print("Additional inference: NONE")
print("Output:", OUT)

print("\n" + "=" * 72)
print("STAGE 04.7.3 AUDIT PASSED")
print("=" * 72)
