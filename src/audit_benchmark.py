from pathlib import Path
import json
import hashlib
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
from legacy_paths import resolve_historical_path
DATA = ROOT / "results/benchmark"
E5 = ROOT / "results/parseq_modes"
MAIN = ROOT / "results/gpu_full_v2"

MODELS = ["crnn", "trba", "abinet", "parseq", "svtrv2-s"]

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def read(name):
    return pd.read_csv(DATA / name)

# E1
e1 = read("factor_metrics.csv")

assert len(e1) == 40
assert e1["factor"].nunique() == 8
assert set(e1["model_id"]) == set(MODELS)
assert e1.groupby("factor")["n"].nunique().eq(1).all()
assert not e1.duplicated(["model_id", "factor"]).any()

print("E1: OK")

# E2
e2 = read("paired_degradation.csv")

assert len(e2) == 10
assert e2.groupby("model_id")["n_pairs"].sum().eq(10959).all()

assert e2.loc[
    e2["dataset_id"].eq("lstr"), "n_pairs"
].eq(6588).all()

assert e2.loc[
    e2["dataset_id"].eq("textzoom"), "n_pairs"
].eq(4371).all()

transition_columns = [
    "correct_to_correct",
    "correct_to_wrong",
    "wrong_to_correct",
    "wrong_to_wrong",
]

assert e2[transition_columns].sum(axis=1).eq(
    e2["n_pairs"]
).all()

assert np.allclose(
    e2["delta_wa_pp"],
    100 * (
        e2["correct_to_wrong"] -
        e2["wrong_to_correct"]
    ) / e2["n_pairs"],
    atol=1e-5
)

print("E2: OK")

# E3
ost = read("occlusion_severity.csv")
tz = read("textzoom_severity.csv")
tz_pairs = read("textzoom_paired.csv")

assert len(ost) == 10
assert ost["n"].eq(2416).all()

assert len(tz) == 30
assert tz.groupby("model_id")["n"].sum().eq(8742).all()

assert len(tz_pairs) == 15
assert tz_pairs.groupby("model_id")["n_pairs"].sum().eq(4371).all()

print("E3: OK")

# E5
audit = json.loads(
    (E5 / "final_audit.json").read_text(
        encoding="utf-8-sig"
    )
)

assert audit["status"] == "ok"
assert audit["images"] == 33675
assert audit["errors"] == 0

for name, expected in audit["files"].items():
    assert sha(resolve_historical_path(ROOT, E5 / name)) == expected, name

summary = json.loads(
    (E5 / "summary.json").read_text(
        encoding="utf-8-sig"
    )
)

assert summary["new_predictions"] == 67350
assert summary["total_comparable_predictions"] == 101025
assert summary["reference_source"] == "gpu_full_v2"

assert sha(
    E5 / "ar_refine/predictions.jsonl"
) == sha(
    MAIN / "parseq/predictions.jsonl"
)

modes = pd.read_csv(E5 / "factor_metrics.csv")
transitions = pd.read_csv(E5 / "transitions.csv")

assert len(modes) == 27
assert len(transitions) == 27

reference = modes[
    modes["mode"].eq("ar_refine")
    & modes["factor"].ne("overall")
].set_index("factor")

original = e1[
    e1["model_id"].eq("parseq")
].set_index("factor")

reference = reference.reindex(original.index)

for column in ["n", "wa_pct", "cer_pct", "ned_pct"]:
    assert np.allclose(
        reference[column],
        original[column],
        atol=1e-5
    ), column

assert transitions[[
    "wrong_to_wrong",
    "fixed",
    "spoiled",
    "correct_to_correct"
]].sum(axis=1).eq(transitions["n"]).all()

print("E5: OK")

# E8
efficiency = read("computational_efficiency.csv")
overall = read("overall_metrics.csv")

assert len(efficiency) == 5
assert efficiency["n"].eq(33675).all()

assert efficiency["cpu_images_per_sec"].gt(0).all()
assert efficiency["gpu_images_per_sec"].gt(0).all()

assert np.allclose(
    efficiency["gpu_cpu_speedup"],
    efficiency["gpu_images_per_sec"]
    / efficiency["cpu_images_per_sec"],
    atol=1e-5
)

print("E8: OK")

# Original prediction files
passport_path = (
    ROOT / "results/manifests/experiment_reproducibility.json"
)

passport = json.loads(
    passport_path.read_text(encoding="utf-8-sig")
)

for model in MODELS:
    relative = (
        f"results/gpu_full_v2/{model}/predictions.jsonl"
    )

    assert sha(ROOT / relative) == (
        passport["result_files"][relative]["sha256"]
    ), model

print("ORIGINAL PREDICTIONS: OK")

# Figures
figures = DATA / "figures"

png = sorted(figures.glob("*.png"))
svg = sorted(figures.glob("*.svg"))

assert len(png) == 14
assert len(svg) == 14

assert {p.stem for p in png} == {
    p.stem for p in svg
}

assert all(p.stat().st_size > 0 for p in png + svg)

print("FIGURES: OK")

# Final audit
report = {
    "stage": "03",
    "status": "ok",
    "experiments_completed": ["E1", "E2", "E3", "E5", "E8"],
    "original_images": 33675,
    "original_predictions": 168375,
    "additional_predictions": 67350,
    "total_unique_predictions": 235725,
    "paired_images": 10959,
    "figures_png": len(png),
    "figures_svg": len(svg),
    "original_predictions_unchanged": True,
    "statistical_analysis": "stage_04",
    "scientific_interpretation": "stage_04",
    "limitations": [
        "E5 investigates decoding modes within PARSeq only",
        "Dataset factors may contain confounding difficulties",
        "GPU throughput measurements are not single-image latency",
        "Statistical significance has not yet been evaluated"
    ]
}

files = list(DATA.glob("*.csv"))
files += png + svg
files += [
    E5 / "config.json",
    E5 / "summary.json",
    E5 / "final_audit.json",
    E5 / "pilot_report.json",
    E5 / "factor_metrics.csv",
    E5 / "transitions.csv",
]

report["file_hashes"] = {
    p.relative_to(ROOT).as_posix(): sha(p)
    for p in sorted(files)
}

target = DATA / "benchmark_integrity_audit.json"

target.write_text(
    json.dumps(report, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

print("\nTOTAL UNIQUE PREDICTIONS: 235725")
print("FIGURES: 14")
print("AUDIT SAVED:", target.name)
print("STAGE 03 AUDIT PASSED")
