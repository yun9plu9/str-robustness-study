import hashlib
import json
import math
import sqlite3
from pathlib import Path
from collections import defaultdict, Counter

from rapidfuzz.distance import Levenshtein


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "statistical_analysis"

OUT.mkdir(parents=True, exist_ok=True)

DB_PATH = OUT / "analysis.sqlite"
TEMP_DB = OUT / "analysis_building.sqlite"
AUDIT_PATH = OUT / "data_audit.json"

EXPECTED_SAMPLES = 33675
EXPECTED_PREDICTIONS = 235725
EXPECTED_PAIRS = 10959

PROTOCOL = "ascii_68_case_insensitive_v2"

SOURCES = {
    "crnn": "results/gpu_full_v2/crnn/predictions.jsonl",
    "trba": "results/gpu_full_v2/trba/predictions.jsonl",
    "abinet": "results/gpu_full_v2/abinet/predictions.jsonl",
    "parseq": "results/gpu_full_v2/parseq/predictions.jsonl",
    "svtrv2-s": "results/gpu_full_v2/svtrv2-s/predictions.jsonl",
    "parseq_nar": "results/parseq_modes/nar/predictions.jsonl",
    "parseq_ar": "results/parseq_modes/ar/predictions.jsonl",
}

REFINE_COPY = (
    "results/parseq_modes/ar_refine/predictions.jsonl"
)

MANIFEST = (
    "results/manifests/samples_main_eligible.jsonl"
)

SAMPLE_FIELDS = (
    "record_id",
    "dataset_id",
    "subset",
    "sample_id",
    "pair_id",
    "variant",
    "factor",
    "severity",
    "source_group",
    "gt_raw",
    "image_ref",
    "eligible",
    "optional",
    "exclusion_reason",
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256(path):
    digest = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def read_jsonl(path):
    with path.open("r", encoding="utf-8-sig") as f:
        for line_number, line in enumerate(f, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as exc:
                    raise RuntimeError(
                        f"{path}:{line_number}: invalid JSON"
                    ) from exc


def canonical(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
    )


def sample_signature(row):
    return canonical({
        field: row[field]
        for field in SAMPLE_FIELDS
    })


def sql_value(value):
    if isinstance(value, (dict, list)):
        return canonical(value)
    return value


def heading(text):
    print("\n" + "=" * 78)
    print(text)
    print("=" * 78)


def verify_metrics(row, name):
    rid = row["record_id"]
    gt = row["gt_normalized"]
    pred = row["pred_normalized"]

    require(
        isinstance(gt, str) and isinstance(pred, str),
        f"{name}/{rid}: invalid text type"
    )

    require(
        len(gt) > 0,
        f"{name}/{rid}: empty normalized ground truth"
    )

    distance = Levenshtein.distance(gt, pred)
    exact = int(gt == pred)
    ned = distance / max(len(gt), len(pred))

    require(
        row["gt_length"] == len(gt),
        f"{name}/{rid}: gt_length mismatch"
    )

    require(
        row["exact_match"] == exact,
        f"{name}/{rid}: exact_match mismatch"
    )

    require(
        row["edit_distance"] == distance,
        f"{name}/{rid}: edit_distance mismatch"
    )

    require(
        math.isclose(
            row["ned"],
            ned,
            rel_tol=1e-10,
            abs_tol=1e-12,
        ),
        f"{name}/{rid}: NED mismatch"
    )


heading("STAGE 04.1 - ANALYTICAL DATABASE")

print("Project:", ROOT)
print("Output:", OUT)

heading("1. SOURCE INTEGRITY")

all_paths = [
    *SOURCES.values(),
    REFINE_COPY,
    MANIFEST,
]

hashes_before = {}

for relative_path in all_paths:
    path = ROOT / relative_path

    require(path.is_file(), f"Missing: {path}")

    hashes_before[relative_path] = sha256(path)

    print(
        f"{relative_path}: "
        f"{hashes_before[relative_path][:16]}..."
    )

require(
    hashes_before[SOURCES["parseq"]]
    == hashes_before[REFINE_COPY],
    "PARSeq AR+refine is not an exact copy"
)

print("PARSeq duplicate check: PASSED")

heading("2. LOAD REFERENCE MANIFEST")

manifest_rows = {}

for row in read_jsonl(ROOT / MANIFEST):
    rid = row["record_id"]

    require(
        rid not in manifest_rows,
        f"Duplicate manifest record_id: {rid}"
    )

    require(
        row["eligible"] is True,
        f"Ineligible manifest record: {rid}"
    )

    manifest_rows[rid] = row

require(
    len(manifest_rows) == EXPECTED_SAMPLES,
    "Unexpected manifest size"
)

manifest_ids = set(manifest_rows)

print("Manifest samples:", len(manifest_rows))

heading("3. CREATE DATABASE")

if TEMP_DB.exists():
    TEMP_DB.unlink()

conn = sqlite3.connect(TEMP_DB)

conn.execute("PRAGMA foreign_keys = ON")

conn.executescript("""
CREATE TABLE samples (
    record_id TEXT PRIMARY KEY,
    dataset_id TEXT NOT NULL,
    subset TEXT,
    sample_id TEXT NOT NULL,
    pair_id TEXT,
    variant TEXT NOT NULL,
    factor TEXT NOT NULL,
    severity TEXT,
    source_group TEXT,
    gt_raw TEXT NOT NULL,
    gt_normalized TEXT NOT NULL,
    gt_length INTEGER NOT NULL CHECK (gt_length > 0),
    image_ref TEXT NOT NULL,
    eligible INTEGER NOT NULL CHECK (eligible = 1),
    optional INTEGER NOT NULL,
    exclusion_reason TEXT
);

CREATE TABLE predictions (
    record_id TEXT NOT NULL,
    predictor TEXT NOT NULL,
    model_id TEXT NOT NULL,
    decoding TEXT,
    decode_ar INTEGER,
    refine_iters INTEGER,
    pred_raw TEXT NOT NULL,
    pred_normalized TEXT NOT NULL,
    exact_match INTEGER NOT NULL CHECK (
        exact_match IN (0, 1)
    ),
    edit_distance INTEGER NOT NULL CHECK (
        edit_distance >= 0
    ),
    ned REAL NOT NULL CHECK (
        ned >= 0 AND ned <= 1
    ),
    status TEXT NOT NULL,
    run_id TEXT NOT NULL,
    protocol TEXT NOT NULL,
    manifest_sha256 TEXT NOT NULL,
    device TEXT,
    precision TEXT,
    batch_size INTEGER,
    PRIMARY KEY (record_id, predictor),
    FOREIGN KEY (record_id)
        REFERENCES samples(record_id)
);

CREATE TABLE degradation_pairs (
    pair_id TEXT PRIMARY KEY,
    dataset_id TEXT NOT NULL,
    factor TEXT NOT NULL,
    severity TEXT,
    record_id_a TEXT NOT NULL,
    record_id_b TEXT NOT NULL,
    variant_a TEXT NOT NULL,
    variant_b TEXT NOT NULL,
    FOREIGN KEY (record_id_a)
        REFERENCES samples(record_id),
    FOREIGN KEY (record_id_b)
        REFERENCES samples(record_id)
);

CREATE TABLE metadata (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
""")

reference = {}
manifest_signatures = {
    rid: sample_signature(row)
    for rid, row in manifest_rows.items()
}

metrics = {}

heading("4. LOAD AND VALIDATE PREDICTIONS")

for name, relative_path in SOURCES.items():
    seen = set()
    correct = 0
    total_edits = 0
    total_chars = 0
    total_ned = 0.0

    prediction_rows = []

    for row in read_jsonl(ROOT / relative_path):
        rid = row["record_id"]

        require(
            rid not in seen,
            f"{name}: duplicate record_id {rid}"
        )

        require(
            rid in manifest_ids,
            f"{name}: unknown record_id {rid}"
        )

        seen.add(rid)

        require(
            row["status"] == "ok",
            f"{name}/{rid}: invalid status"
        )

        require(
            row["protocol"] == PROTOCOL,
            f"{name}/{rid}: protocol mismatch"
        )

        require(
            row["manifest_sha256"]
            == hashes_before[MANIFEST],
            f"{name}/{rid}: manifest hash mismatch"
        )

        require(
            sample_signature(row)
            == manifest_signatures[rid],
            f"{name}/{rid}: manifest metadata mismatch"
        )

        expected_model = (
            "parseq"
            if name.startswith("parseq")
            else name
        )

        require(
            row["model_id"] == expected_model,
            f"{name}/{rid}: model_id mismatch"
        )

        if name == "parseq_nar":
            require(
                row["decoding"] == "nar"
                and row["decode_ar"] is False
                and row["refine_iters"] == 0,
                f"{name}/{rid}: decoding mismatch"
            )

        if name == "parseq_ar":
            require(
                row["decoding"] == "ar"
                and row["decode_ar"] is True
                and row["refine_iters"] == 0,
                f"{name}/{rid}: decoding mismatch"
            )

        verify_metrics(row, name)

        gt = row["gt_normalized"]

        if name == "crnn":
            reference[rid] = row

            sample_values = (
                rid,
                row["dataset_id"],
                row["subset"],
                row["sample_id"],
                row["pair_id"],
                row["variant"],
                row["factor"],
                sql_value(row["severity"]),
                sql_value(row["source_group"]),
                row["gt_raw"],
                gt,
                row["gt_length"],
                canonical(row["image_ref"]),
                int(row["eligible"]),
                int(row["optional"]),
                row["exclusion_reason"],
            )

            conn.execute(
                "INSERT INTO samples VALUES ("
                + ",".join(["?"] * 16)
                + ")",
                sample_values,
            )

        else:
            require(
                gt == reference[rid]["gt_normalized"],
                f"{name}/{rid}: normalized GT mismatch"
            )

        decoding = row.get("decoding")
        decode_ar = row.get("decode_ar")
        refine_iters = row.get("refine_iters")

        if name == "parseq":
            decoding = "ar_refine"
            decode_ar = True
            refine_iters = 1

        prediction_rows.append((
            rid,
            name,
            row["model_id"],
            decoding,
            decode_ar,
            refine_iters,
            row["pred_raw"],
            row["pred_normalized"],
            row["exact_match"],
            row["edit_distance"],
            row["ned"],
            row["status"],
            row["run_id"],
            row["protocol"],
            row["manifest_sha256"],
            row["device"],
            row["precision"],
            row["batch_size"],
        ))

        correct += row["exact_match"]
        total_edits += row["edit_distance"]
        total_chars += row["gt_length"]
        total_ned += row["ned"]

    require(
        seen == manifest_ids,
        f"{name}: incomplete sample coverage"
    )

    conn.executemany(
        "INSERT INTO predictions VALUES ("
        + ",".join(["?"] * 18)
        + ")",
        prediction_rows,
    )

    n = len(seen)

    metrics[name] = {
        "n": n,
        "correct": correct,
        "wa_pct": 100 * correct / n,
        "cer_pct": 100 * total_edits / total_chars,
        "ned_pct": 100 * total_ned / n,
    }

    print(
        f"{name:15s} "
        f"N={n:6d} "
        f"WA={metrics[name]['wa_pct']:7.3f}% "
        f"CER={metrics[name]['cer_pct']:7.3f}% "
        f"NED={metrics[name]['ned_pct']:7.3f}%"
    )

heading("5. VALIDATE DEGRADATION PAIRS")

pair_groups = defaultdict(list)

for row in reference.values():
    if row["pair_id"] is not None:
        pair_groups[row["pair_id"]].append(row)

pair_counts = Counter()
variant_counts = Counter()

for pair_id, rows in sorted(pair_groups.items()):
    require(
        len(rows) == 2,
        f"Pair {pair_id}: expected exactly two records"
    )

    a, b = sorted(
        rows,
        key=lambda r: r["variant"],
    )

    for field in (
        "dataset_id",
        "factor",
        "severity",
        "gt_normalized",
    ):
        require(
            a[field] == b[field],
            f"Pair {pair_id}: {field} mismatch"
        )

    require(
        a["variant"] != b["variant"],
        f"Pair {pair_id}: identical variants"
    )

    conn.execute(
        """
        INSERT INTO degradation_pairs
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            pair_id,
            a["dataset_id"],
            a["factor"],
            sql_value(a["severity"]),
            a["record_id"],
            b["record_id"],
            a["variant"],
            b["variant"],
        ),
    )

    pair_counts[a["dataset_id"]] += 1

    variant_counts[
        f"{a['dataset_id']}: "
        f"{a['variant']} / {b['variant']}"
    ] += 1

require(
    len(pair_groups) == EXPECTED_PAIRS,
    "Unexpected number of degradation pairs"
)

for name, count in sorted(pair_counts.items()):
    print(f"{name}: {count} pairs")

print("Total pairs:", len(pair_groups))

print("\nPair variants:")

for name, count in sorted(variant_counts.items()):
    print(f"{name}: {count}")

heading("6. CREATE ANALYTICAL INDEXES")

conn.executescript("""
CREATE INDEX idx_samples_factor
    ON samples(factor);

CREATE INDEX idx_samples_dataset
    ON samples(dataset_id, subset);

CREATE INDEX idx_samples_pair
    ON samples(pair_id);

CREATE INDEX idx_predictions_predictor
    ON predictions(predictor);

CREATE INDEX idx_predictions_correct
    ON predictions(predictor, exact_match);
""")

conn.executemany(
    "INSERT INTO metadata VALUES (?, ?)",
    [
        ("stage", "04.1"),
        ("protocol", PROTOCOL),
        ("source_hashes", canonical(hashes_before)),
        ("predictors", canonical(list(SOURCES))),
        ("parseq_standard_mode", "ar_refine"),
    ],
)

heading("7. DATABASE INTEGRITY")

sample_count = conn.execute(
    "SELECT COUNT(*) FROM samples"
).fetchone()[0]

prediction_count = conn.execute(
    "SELECT COUNT(*) FROM predictions"
).fetchone()[0]

pair_count = conn.execute(
    "SELECT COUNT(*) FROM degradation_pairs"
).fetchone()[0]

incomplete_samples = conn.execute("""
    SELECT COUNT(*)
    FROM (
        SELECT s.record_id
        FROM samples s
        LEFT JOIN predictions p
            ON s.record_id = p.record_id
        GROUP BY s.record_id
        HAVING COUNT(p.predictor) != 7
    )
""").fetchone()[0]

require(
    sample_count == EXPECTED_SAMPLES,
    "Sample count mismatch"
)

require(
    prediction_count == EXPECTED_PREDICTIONS,
    "Prediction count mismatch"
)

require(
    pair_count == EXPECTED_PAIRS,
    "Pair count mismatch"
)

require(
    incomplete_samples == 0,
    "Incomplete prediction coverage"
)

require(
    conn.execute(
        "PRAGMA integrity_check"
    ).fetchone()[0] == "ok",
    "SQLite integrity check failed"
)

require(
    not conn.execute(
        "PRAGMA foreign_key_check"
    ).fetchall(),
    "Foreign key check failed"
)

print("Samples:", sample_count)
print("Predictions:", prediction_count)
print("Pairs:", pair_count)
print("Incomplete samples:", incomplete_samples)
print("SQLite integrity: PASSED")
print("Foreign keys: PASSED")

heading("8. DATASET AND FACTOR STRUCTURE")

for row in conn.execute("""
    SELECT
        dataset_id,
        factor,
        variant,
        COUNT(*)
    FROM samples
    GROUP BY dataset_id, factor, variant
    ORDER BY dataset_id, factor, variant
"""):
    print(" | ".join(map(str, row)))

heading("9. VERIFY ORIGINAL FILES UNCHANGED")

for relative_path, original_hash in hashes_before.items():
    require(
        sha256(ROOT / relative_path) == original_hash,
        f"Source file changed: {relative_path}"
    )

print("All source files unchanged: PASSED")

conn.commit()
conn.close()

TEMP_DB.replace(DB_PATH)

audit = {
    "stage": "04.1",
    "status": "ok",
    "samples": sample_count,
    "predictions": prediction_count,
    "degradation_pairs": pair_count,
    "incomplete_samples": incomplete_samples,
    "predictors": list(SOURCES),
    "metrics": metrics,
    "pair_counts": dict(pair_counts),
    "pair_variants": dict(variant_counts),
    "source_hashes": hashes_before,
    "original_files_unchanged": True,
    "duplicate_parseq_removed": True,
    "metrics_independently_recomputed": True,
    "database_sha256": sha256(DB_PATH),
}

AUDIT_PATH.write_text(
    json.dumps(
        audit,
        ensure_ascii=False,
        indent=2,
    ),
    encoding="utf-8",
)

heading("STAGE 04.1 DATA AUDIT PASSED")

print("Database:", DB_PATH)
print("Database size:", round(
    DB_PATH.stat().st_size / 1024**2, 2
), "MiB")
print("Audit:", AUDIT_PATH)
