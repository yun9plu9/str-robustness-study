import argparse
import hashlib
import json
import random
import statistics
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import torch

from pipeline_core import ROOT, OUT, ImageReader, dump
from adapters import MODELS, load_adapter

BENCH = ROOT / "results" / "benchmarks" / "cpu_threads"
BENCH.mkdir(parents=True, exist_ok=True)

THREADS = (2, 4, 6, 8, 12)
REPEATS = 3
SAMPLE_SIZE = 32


def read_jsonl(path):
    with path.open(encoding="utf-8-sig") as f:
        return [
            json.loads(line)
            for line in f if line.strip()
        ]


def fingerprint(labels):
    raw = json.dumps(
        labels,
        ensure_ascii=False
    ).encode("utf-8")

    return hashlib.sha256(raw).hexdigest()


def select_samples():
    rows = read_jsonl(
        OUT / "samples_pilot_extended.jsonl"
    )

    rng = random.Random(42)

    return rng.sample(
        rows,
        min(SAMPLE_SIZE, len(rows))
    )


def log_event(event):
    event["timestamp"] = datetime.now().isoformat()

    with (BENCH / "events.jsonl").open(
        "a", encoding="utf-8"
    ) as f:
        f.write(
            json.dumps(event, ensure_ascii=False) + "\n"
        )
        f.flush()


def worker(model_name, threads):
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(42)

    rows = select_samples()

    with ImageReader() as reader:
        images = [reader.read(r) for r in rows]

    adapter = load_adapter(model_name)

    # Warm-up
    for image in images[:5]:
        adapter.predict([image])

    durations = []
    hashes = []

    for repeat in range(REPEATS):
        labels = []

        start = time.perf_counter()

        for image in images:
            prediction, _ = adapter.predict([image])
            labels.extend(prediction)

        elapsed = time.perf_counter() - start

        if len(labels) != len(images):
            raise RuntimeError("Prediction count mismatch")

        durations.append(elapsed)
        hashes.append(fingerprint(labels))

        print(
            f"{model_name} | threads={threads} | "
            f"repeat={repeat + 1}/{REPEATS} | "
            f"{len(images) / elapsed:.2f} img/s",
            flush=True
        )

        log_event({
            "event": "repeat_complete",
            "model": model_name,
            "threads": threads,
            "repeat": repeat + 1,
            "seconds": elapsed,
            "prediction_hash": hashes[-1]
        })

    median_seconds = statistics.median(durations)

    report = {
        "model": model_name,
        "threads": threads,
        "batch_size": 1,
        "images": len(images),
        "repeats": REPEATS,
        "durations_s": durations,
        "median_seconds": median_seconds,
        "images_per_second": len(images) / median_seconds,
        "ms_per_image": median_seconds / len(images) * 1000,
        "prediction_hashes": hashes,
        "repeat_consistent": len(set(hashes)) == 1,
        "prediction_hash": hashes[0],
        "record_ids": [r["record_id"] for r in rows],
        "torch_version": str(torch.__version__)
    }

    dump(
        BENCH / f"{model_name}_t{threads}.json",
        report
    )


def orchestrate():
    results = []

    for model_name in MODELS:
        for threads in THREADS:
            path = BENCH / f"{model_name}_t{threads}.json"

            print(
                f"\n=== {model_name}: {threads} threads ===",
                flush=True
            )

            log_event({
                "event": "configuration_start",
                "model": model_name,
                "threads": threads
            })

            command = [
                sys.executable,
                "-X", "utf8",
                str(Path(__file__).resolve()),
                "--model", model_name,
                "--threads", str(threads)
            ]

            completed = subprocess.run(
                command,
                cwd=ROOT
            )

            if completed.returncode != 0:
                log_event({
                    "event": "configuration_error",
                    "model": model_name,
                    "threads": threads,
                    "returncode": completed.returncode
                })

                print("CONFIGURATION_FAILED", flush=True)
                continue

            report = json.loads(
                path.read_text(encoding="utf-8")
            )

            results.append(report)

            log_event({
                "event": "configuration_complete",
                "model": model_name,
                "threads": threads
            })

            # Short pause between configurations
            time.sleep(3)

    summary = {}

    print("\n=== CPU THREAD BENCHMARK SUMMARY ===")

    for model_name in MODELS:
        model_results = [
            r for r in results
            if r["model"] == model_name
        ]

        baseline = next(
            (
                r for r in model_results
                if r["threads"] == 6
            ),
            None
        )

        if baseline is None:
            print(f"{model_name}: NO BASELINE")
            continue

        valid = []

        print(f"\n{model_name}")

        for r in model_results:
            consistent = (
                r["repeat_consistent"]
                and baseline["repeat_consistent"]
                and r["prediction_hash"]
                == baseline["prediction_hash"]
            )

            r["matches_t6"] = consistent

            if consistent:
                valid.append(r)

            print(
                f"  threads={r['threads']:2d} | "
                f"{r['images_per_second']:7.2f} img/s | "
                f"{r['ms_per_image']:7.2f} ms/img | "
                f"same_predictions={consistent}"
            )

        if not valid:
            print("  NO CONSISTENT CONFIGURATION")
            continue

        best = max(
            valid,
            key=lambda r: r["images_per_second"]
        )

        speedup = (
            best["images_per_second"]
            / baseline["images_per_second"]
        )

        estimated_hours = (
            33675
            / best["images_per_second"]
            / 3600
        )

        summary[model_name] = {
            "best_threads": best["threads"],
            "images_per_second": best["images_per_second"],
            "speedup_vs_t6": speedup,
            "estimated_full_hours": estimated_hours
        }

        print(
            f"  BEST: {best['threads']} threads | "
            f"speedup={speedup:.2f}x | "
            f"estimated={estimated_hours:.2f} h"
        )

    dump(BENCH / "all_results.json", results)
    dump(BENCH / "best_threads.json", summary)

    total_hours = sum(
        r["estimated_full_hours"]
        for r in summary.values()
    )

    print(
        f"\nESTIMATED_TOTAL_HOURS: {total_hours:.2f}"
    )

    if len(results) == len(MODELS) * len(THREADS) \
            and len(summary) == len(MODELS):
        print("THREAD_BENCHMARK_OK")
    else:
        print("THREAD_BENCHMARK_INCOMPLETE")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--threads", type=int)

    args = parser.parse_args()

    try:
        if args.model:
            worker(args.model, args.threads)
        else:
            orchestrate()

    except Exception:
        log_event({
            "event": "fatal_error",
            "model": args.model,
            "threads": args.threads,
            "traceback": traceback.format_exc()
        })
        raise
