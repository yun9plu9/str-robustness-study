import hashlib
import io
import json
from pathlib import Path
from collections import Counter, defaultdict

import lmdb
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets"
OUTPUT = ROOT / "results" / "manifests" / "dataset_audit.json"

reports = []
hashes = defaultdict(list)


def check_label(label, stats):
    if not isinstance(label, str):
        stats["invalid_labels"] += 1
        return

    if not label.strip():
        stats["empty_labels"] += 1

    if any(not (
        "a" <= c <= "z"
        or "A" <= c <= "Z"
        or "0" <= c <= "9"
    ) for c in label):
        stats["labels_outside_alphabet"] += 1


def check_image(raw, ref, stats):
    if raw is None:
        stats["missing_images"] += 1
        return

    try:
        with Image.open(io.BytesIO(raw)) as image:
            image.load()
            if image.width <= 0 or image.height <= 0:
                raise ValueError("Invalid image dimensions")

        stats["valid_images"] += 1

        digest = hashlib.sha256(raw).hexdigest()
        hashes[digest].append(ref)

    except Exception:
        stats["corrupted_images"] += 1


def new_stats():
    return Counter({
        "samples": 0,
        "valid_images": 0,
        "missing_images": 0,
        "corrupted_images": 0,
        "missing_labels": 0,
        "invalid_labels": 0,
        "empty_labels": 0,
        "labels_outside_alphabet": 0,
        "duplicate_ids": 0,
        "incomplete_pairs": 0,
    })


def save_report(name, stats):
    report = {"dataset": name, **dict(stats)}
    reports.append(report)
    print(json.dumps(report, ensure_ascii=False), flush=True)


def audit_lmdb(db):
    name = db.parent.relative_to(DATA).as_posix()
    paired = name.startswith("TextZoom/")
    stats = new_stats()

    env = lmdb.open(
        str(db.parent),
        readonly=True,
        lock=False,
        readahead=False
    )

    try:
        with env.begin() as txn:
            count = int(txn.get(b"num-samples"))
            stats["samples"] = count
            stats["database_entries"] = txn.stat()["entries"]

            prefixes = (
                ("image_lr", "image_hr")
                if paired else ("image",)
            )

            for i in range(1, count + 1):
                suffix = f"{i:09d}"

                label = txn.get(
                    f"label-{suffix}".encode()
                )

                if label is None:
                    stats["missing_labels"] += 1
                else:
                    try:
                        check_label(
                            label.decode("utf-8"), stats
                        )
                    except UnicodeDecodeError:
                        stats["invalid_labels"] += 1

                pair_ok = True

                for prefix in prefixes:
                    key = f"{prefix}-{suffix}"
                    raw = txn.get(key.encode())

                    before = stats["valid_images"]

                    check_image(
                        raw, f"{name}/{key}", stats
                    )

                    if stats["valid_images"] == before:
                        pair_ok = False

                if paired and not pair_ok:
                    stats["incomplete_pairs"] += 1

    finally:
        env.close()

    save_report(name, stats)


def audit_lstr(path):
    name = f"LSTR/{path.stem}"
    stats = new_stats()
    seen_ids = set()
    paired = path.stem == "test"

    with path.open(encoding="utf-8-sig") as file:
        for line in file:
            if not line.strip():
                continue

            row = json.loads(line)
            stats["samples"] += 1

            sample_id = row["id"]

            if sample_id in seen_ids:
                stats["duplicate_ids"] += 1

            seen_ids.add(sample_id)

            if "label" not in row:
                stats["missing_labels"] += 1
            else:
                check_label(row["label"], stats)

            fields = (
                ("low_light", "well_lit")
                if paired else ("low_light",)
            )

            pair_ok = True

            for field in fields:
                relative = row.get(field)
                image_path = (
                    path.parent / relative
                    if relative else None
                )

                raw = (
                    image_path.read_bytes()
                    if image_path and image_path.is_file()
                    else None
                )

                before = stats["valid_images"]

                check_image(
                    raw,
                    f"{name}/{sample_id}/{field}",
                    stats
                )

                if stats["valid_images"] == before:
                    pair_ok = False

            if paired and not pair_ok:
                stats["incomplete_pairs"] += 1

    save_report(name, stats)


def main():
    print("=== FULL DATASET AUDIT ===", flush=True)

    for db in sorted(DATA.rglob("data.mdb")):
        audit_lmdb(db)

    for path in sorted((DATA / "LSTR").glob("*.jsonl")):
        audit_lstr(path)

    duplicates = [
        {"sha256": digest, "images": refs}
        for digest, refs in hashes.items()
        if len(refs) > 1
    ]

    result = {
        "datasets": reports,
        "duplicate_groups": len(duplicates),
        "duplicate_extra_images": sum(
            len(group["images"]) - 1
            for group in duplicates
        ),
        "duplicates": duplicates,
    }

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    OUTPUT.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    print("\n=== DUPLICATES ===")
    print("Duplicate groups:", len(duplicates))
    print("Extra identical images:",
          result["duplicate_extra_images"])

    print("\nReport saved:", OUTPUT)


if __name__ == "__main__":
    main()
