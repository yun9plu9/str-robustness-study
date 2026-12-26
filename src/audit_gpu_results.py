import json
import hashlib
import sys
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pipeline_core import score, aggregate, PROTOCOL

RUN = ROOT / "results/gpu_full_v2"
MANIFEST = ROOT / "results/manifests/samples_main_eligible.jsonl"
MODELS = ["crnn", "trba", "abinet", "parseq", "svtrv2-s"]

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def read_jsonl(path):
    with path.open(encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def digest(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()

print("=== 1. CONFIGURATION ===")

config = read_json(RUN / "config.json")
summary = read_json(RUN / "summary.json")
benchmark = read_json(RUN / "gpu_benchmark.json")

assert config["manifest_sha256"] == sha(MANIFEST)
assert config["protocol"] == PROTOCOL
assert config["core_sha256"] == sha(ROOT / "src/pipeline_core.py")
assert config["adapter_sha256"] == sha(ROOT / "src/adapters_gpu.py")
assert set(config["models"]) == set(MODELS)

config_hash = hashlib.sha256(
    json.dumps(config, sort_keys=True).encode()
).hexdigest()

print("CONFIG_OK")

print("\n=== 2. DATA MANIFEST ===")

rows = read_jsonl(MANIFEST)
expected = {r["record_id"]: r for r in rows}

assert len(rows) == 33675
assert len(expected) == len(rows)

pairs = {}

for row in rows:
    assert row["eligible"]
    assert not row["optional"]

    if row["pair_id"] is not None:
        pairs.setdefault(row["pair_id"], []).append(row)

for pair_id, group in pairs.items():
    assert len(group) == 2, pair_id
    assert len({r["gt_raw"] for r in group}) == 1, pair_id
    assert {r["variant"] for r in group} in (
        {"lit", "dark"}, {"HR", "LR"}
    ), pair_id

print("Images:", len(rows))
print("Pairs:", len(pairs))
print("MANIFEST_OK")

print("\n=== 3. SAVED CHUNKS ===")

chunk_size = config["chunk_size"]
selections = [
    rows[i:i + chunk_size]
    for i in range(0, len(rows), chunk_size)
]

chunk_files = sorted((RUN / "chunks").glob("chunk_*.json"))
assert len(chunk_files) == len(selections) == 132

chunk_records = {name: {} for name in MODELS}

for index, selection in enumerate(selections):
    path = RUN / "chunks" / f"chunk_{index:05d}.json"
    payload = read_json(path)
    predictions = payload["predictions"]

    assert payload["config_hash"] == config_hash, path
    assert payload["sha256"] == digest(predictions), path

    actual = [
        (r["model_id"], r["record_id"])
        for r in predictions
    ]

    required = [
        (name, r["record_id"])
        for name in config["models"]
        for r in selection
    ]

    assert actual == required, path

    for r in predictions:
        records = chunk_records[r["model_id"]]
        assert r["record_id"] not in records
        records[r["record_id"]] = digest(r)

print("Chunks:", len(chunk_files))
print("CHUNKS_OK")

print("\n=== 4. PREDICTIONS AND METRICS ===")

report = {}

for name in MODELS:
    path = RUN / name / "predictions.jsonl"
    predictions = read_jsonl(path)
    ids = [r["record_id"] for r in predictions]

    assert len(predictions) == len(rows)
    assert len(set(ids)) == len(rows)
    assert set(ids) == set(expected)

    for r in predictions:
        original = expected[r["record_id"]]

        assert r["model_id"] == name
        assert r["status"] == "ok"
        assert isinstance(r["pred_raw"], str)

        for key in original:
            assert r[key] == original[key], (name, r["record_id"], key)

        assert digest(r) == chunk_records[name][r["record_id"]]

        recalculated = score(r["gt_raw"], r["pred_raw"])

        for key, value in recalculated.items():
            assert r[key] == value, (name, r["record_id"], key)

    metrics = aggregate(predictions)

    for key in ("wa", "cer", "ned"):
        assert abs(metrics[key] - summary[name][key]) < 1e-10

    assert metrics["n_ok"] == len(rows)
    assert metrics["n_errors"] == 0

    report[name] = {
        "predictions": len(predictions),
        "sha256": sha(path),
        "metrics": metrics,
        "empty_predictions": sum(
            not r["pred_normalized"] for r in predictions
        ),
        "subsets": dict(Counter(
            f"{r['dataset_id']}/{r['subset']}/{r['variant']}"
            for r in predictions
        ))
    }

    print(
        f"{name:10s} | "
        f"OK={len(predictions)} | "
        f"WA={metrics['wa']:.4f} | "
        f"CER={metrics['cer']:.4f} | "
        f"NED={metrics['ned']:.4f}"
    )

print("\n=== 5. GPU PILOT ===")

for name in MODELS:
    result = benchmark[name]
    selected = result["selected"]
    comparison = result["cpu_comparison"]

    assert selected["same_predictions"]
    assert selected["batch_size"] == config["batch_sizes"][name]
    assert comparison is not None
    assert comparison["matched"] == 165

    print(
        f"{name:10s} | "
        f"batch={selected['batch_size']} | "
        f"CPU/GPU differences={comparison['raw_differences']}"
    )

total = sum(r["predictions"] for r in report.values())
assert total == 168375

output = {
    "status": "ok",
    "images": len(rows),
    "pairs": len(pairs),
    "chunks": len(chunk_files),
    "total_predictions": total,
    "config": config,
    "models": report,
    "gpu_benchmark": benchmark
}

target = RUN / "final_audit.json"
target.write_text(
    json.dumps(output, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

print("\nTOTAL_PREDICTIONS:", total)
print("Report:", target)
print("FINAL_AUDIT_OK")
