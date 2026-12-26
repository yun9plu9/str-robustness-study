import json
import random
import string
import subprocess
import sys
from collections import Counter

from pipeline_core import (
    ROOT, OUT, group, normalize,
    write_jsonl, dump, sha
)

from adapters import MODELS

def read_jsonl(path):
    with path.open(encoding="utf-8-sig") as f:
        return [
            json.loads(line)
            for line in f if line.strip()
        ]

def prepare_pilot():
    main = read_jsonl(
        OUT / "samples_main_eligible.jsonl"
    )

    pilot = read_jsonl(
        OUT / "samples_pilot.jsonl"
    )

    selected = {
        r["record_id"] for r in pilot
    }

    groups = list(group(main).values())

    rng = random.Random(42)
    rng.shuffle(groups)

    added = Counter()

    for char in ("'", "-", "%", ".", "$", "!"):
        existing = {
            r["pair_id"] or r["record_id"]
            for r in pilot
            if char in normalize(r["gt_raw"])
        }

        needed = max(0, 3 - len(existing))

        for g in groups:
            if needed == 0:
                break

            if char not in normalize(g[0]["gt_raw"]):
                continue

            if any(
                r["record_id"] in selected
                for r in g
            ):
                continue

            pilot.extend(g)

            selected.update(
                r["record_id"] for r in g
            )

            added[char] += len(g)
            needed -= 1

    group(pilot)

    path = OUT / "samples_pilot_extended.jsonl"
    write_jsonl(path, pilot)

    report = {
        "images": len(pilot),
        "additional_images": dict(added),
        "manifest_sha256": sha(path),
        "character_coverage": {
            c: sum(
                c in normalize(r["gt_raw"])
                for r in pilot
            )
            for c in string.punctuation
        }
    }

    dump(
        OUT / "pilot_extended_summary.json",
        report
    )

    print(
        "PILOT_READY:",
        len(pilot),
        "images",
        flush=True
    )

    return path

def main():
    manifest = prepare_pilot()
    run_id = "pilot_v2_t6_b1"

    reports = {}

    for name in MODELS:
        command = [
            sys.executable,
            "-X", "utf8",
            str(ROOT / "src/evaluate.py"),
            "--model", name,
            "--manifest", str(manifest),
            "--run-id", run_id,
            "--threads", "6",
            "--batch-size", "1",
        ]

        subprocess.run(
            command,
            cwd=ROOT,
            check=True
        )

        path = (
            ROOT / "results/predictions"
            / run_id / name / "metrics.json"
        )

        reports[name] = json.loads(
            path.read_text(encoding="utf-8")
        )

    output = ROOT / "results/metrics"
    output.mkdir(parents=True, exist_ok=True)

    dump(
        output / f"{run_id}.json",
        reports
    )

    print("\n=== PILOT SUMMARY ===")

    for name, report in reports.items():
        m = report["overall"]

        print(
            f"{name:10s} "
            f"OK={m['n_ok']}/{m['n_expected']} "
            f"WA={m['wa']:.4f} "
            f"CER={m['cer']:.4f} "
            f"NED={m['ned']:.4f} "
            f"time={report['session_seconds']:.2f}s"
        )

    print("ALL_MODELS_PILOT_OK")

if __name__ == "__main__":
    main()
