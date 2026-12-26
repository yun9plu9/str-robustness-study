import json
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DB = ROOT / "results" / "statistical_analysis" / "analysis.sqlite"

conn = sqlite3.connect(
    DB.as_uri() + "?mode=ro",
    uri=True,
)

print("=" * 70)
print("DATASET IMAGE REFERENCES")
print("=" * 70)

rows = conn.execute("""
    SELECT dataset_id, subset, variant, image_ref
    FROM samples
    GROUP BY dataset_id, subset, variant
    ORDER BY dataset_id, subset, variant
""").fetchall()

for dataset, subset, variant, ref in rows:
    print(f"\n{dataset} | {subset} | {variant}")

    try:
        print(json.dumps(
            json.loads(ref),
            ensure_ascii=False,
            indent=2,
        ))
    except (ValueError, TypeError):
        print(ref)

print("\n" + "=" * 70)
print("LSTR ZERO ERROR EXAMPLES")
print("=" * 70)

rows = conn.execute("""
    SELECT
        s.record_id,
        s.pair_id,
        s.gt_raw,
        s.image_ref,
        p.pred_raw
    FROM samples s
    JOIN predictions p
        ON s.record_id = p.record_id
    WHERE s.dataset_id = 'LSTR'
      AND s.variant = 'dark'
      AND p.predictor = 'parseq'
      AND instr(s.gt_normalized, '0') = 0
      AND instr(p.pred_normalized, '0') > 0
    ORDER BY p.edit_distance DESC, s.record_id
    LIMIT 10
""").fetchall()

for record_id, pair_id, gt, ref, pred in rows:
    print(f"\nRecord: {record_id}")
    print(f"Pair: {pair_id}")
    print(f"GT: {gt!r}")
    print(f"Prediction: {pred!r}")
    print(f"Image: {ref}")

conn.close()

print("\n" + "=" * 70)
print("PROJECT DIRECTORIES")
print("=" * 70)

for path in sorted(ROOT.iterdir()):
    if path.is_dir() and not path.name.startswith("."):
        print(path)

print("\n" + "=" * 70)
print("DATASET DIRECTORIES")
print("=" * 70)

names = {"openocr", "lstr", "textzoom", "union14m"}

for path in ROOT.iterdir():
    if not path.is_dir():
        continue

    if path.name.startswith("."):
        continue

    if path.name.lower() in {
        "results", "src", "research", "models",
        "checkpoints", "venv", "outputs"
    }:
        continue

    candidates = [path]

    for child in path.iterdir():
        if child.is_dir():
            candidates.append(child)

            for nested in child.iterdir():
                if nested.is_dir():
                    candidates.append(nested)

    for candidate in candidates:
        if candidate.name.lower() in names:
            print(candidate)

            for child in sorted(candidate.iterdir())[:20]:
                print("   ", child.name)

print("\n" + "=" * 70)
print("IMAGE LOADING LIBRARIES")
print("=" * 70)

for module in ["lmdb", "PIL", "matplotlib"]:
    try:
        imported = __import__(module)
        print(
            module,
            getattr(imported, "__version__", "OK")
        )
    except ImportError:
        print(module, "NOT INSTALLED")

print("\nIMAGE REFERENCE DIAGNOSTICS COMPLETED")
