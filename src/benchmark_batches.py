import argparse
import hashlib
import json
import random
import statistics
import subprocess
import sys
import time
import traceback
import ctypes
from ctypes import wintypes
from datetime import datetime
from pathlib import Path

import torch

from pipeline_core import ROOT, OUT, ImageReader, dump
from adapters import MODELS, load_adapter

BENCH = ROOT / "results/benchmarks/cpu_batches"
BENCH.mkdir(parents=True, exist_ok=True)

THREADS = {
    "crnn": 8,
    "trba": 4,
    "abinet": 6,
    "parseq": 6,
    "svtrv2-s": 8,
}

BATCHES = (1, 2, 4, 8, 16, 32)
REPEATS = 3
SAMPLE_SIZE = 64
FULL_SIZE = 33675


class ProcessMemoryCounters(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def memory_mb():
    counters = ProcessMemoryCounters()
    counters.cb = ctypes.sizeof(counters)

    kernel32 = ctypes.windll.kernel32
    psapi = ctypes.windll.psapi

    kernel32.GetCurrentProcess.restype = wintypes.HANDLE

    psapi.GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(ProcessMemoryCounters),
        wintypes.DWORD
    ]

    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL

    ok = psapi.GetProcessMemoryInfo(
        kernel32.GetCurrentProcess(),
        ctypes.byref(counters),
        counters.cb
    )

    if not ok:
        raise ctypes.WinError()

    return {
        "rss_mb": counters.WorkingSetSize / 1024**2,
        "peak_rss_mb": counters.PeakWorkingSetSize / 1024**2,
    }


def read_jsonl(path):
    with Path(path).open(encoding="utf-8-sig") as f:
        return [
            json.loads(line)
            for line in f if line.strip()
        ]


def fingerprint(labels):
    return hashlib.sha256(
        json.dumps(
            labels, ensure_ascii=False
        ).encode("utf-8")
    ).hexdigest()


def log_event(event):
    event["timestamp"] = datetime.now().isoformat()

    with (BENCH / "events.jsonl").open(
        "a", encoding="utf-8"
    ) as f:
        f.write(
            json.dumps(event, ensure_ascii=False) + "\n"
        )
        f.flush()


def select_samples():
    rows = read_jsonl(
        OUT / "samples_pilot_extended.jsonl"
    )

    return random.Random(42).sample(
        rows, SAMPLE_SIZE
    )


def predict_all(adapter, images, batch_size):
    labels = []

    for offset in range(0, len(images), batch_size):
        batch = images[offset:offset + batch_size]

        predictions, _ = adapter.predict(batch)

        if len(predictions) != len(batch):
            raise RuntimeError(
                "Prediction count mismatch"
            )

        if not all(
            isinstance(p, str) for p in predictions
        ):
            raise TypeError("Invalid prediction")

        labels.extend(predictions)

    return labels


def worker(model_name, batch_size):
    threads = THREADS[model_name]

    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(42)

    rows = select_samples()

    with ImageReader() as reader:
        images = [reader.read(r) for r in rows]

    adapter = load_adapter(model_name)

    # Warm up with the actual batch size.
    for _ in range(3):
        adapter.predict(images[:batch_size])

    durations = []
    hashes = []
    all_labels = []

    for repeat in range(REPEATS):
        start = time.perf_counter()

        labels = predict_all(
            adapter, images, batch_size
        )

        elapsed = time.perf_counter() - start

        durations.append(elapsed)
        hashes.append(fingerprint(labels))
        all_labels.append(labels)

        mem = memory_mb()

        print(
            f"{model_name} | "
            f"threads={threads} | "
            f"batch={batch_size} | "
            f"repeat={repeat + 1}/{REPEATS} | "
            f"{len(images) / elapsed:.2f} img/s | "
            f"peak RAM={mem['peak_rss_mb']:.0f} MB",
            flush=True
        )

        log_event({
            "event": "repeat_complete",
            "model": model_name,
            "threads": threads,
            "batch_size": batch_size,
            "repeat": repeat + 1,
            "seconds": elapsed,
            "prediction_hash": hashes[-1],
            **mem
        })

    median_seconds = statistics.median(durations)

    report = {
        "model": model_name,
        "threads": threads,
        "batch_size": batch_size,
        "images": len(images),
        "repeats": REPEATS,
        "durations_s": durations,
        "median_seconds": median_seconds,
        "images_per_second": len(images) / median_seconds,
        "ms_per_image": median_seconds / len(images) * 1000,
        "repeat_consistent": len(set(hashes)) == 1,
        "prediction_hashes": hashes,
        "prediction_hash": hashes[0],
        "record_ids": [r["record_id"] for r in rows],
        "predictions": all_labels[0],
        "torch_version": str(torch.__version__),
        **memory_mb()
    }

    dump(
        BENCH / f"{model_name}_b{batch_size}.json",
        report
    )


def orchestrate():
    results = []
    failures = []

    for model_name in MODELS:
        batches = (
            (1,) if model_name == "svtrv2-s"
            else BATCHES
        )

        for batch_size in batches:
            print(
                f"\n=== {model_name}: "
                f"batch={batch_size} ===",
                flush=True
            )

            log_event({
                "event": "configuration_start",
                "model": model_name,
                "batch_size": batch_size
            })

            command = [
                sys.executable,
                "-X", "utf8",
                str(Path(__file__).resolve()),
                "--model", model_name,
                "--batch-size", str(batch_size)
            ]

            completed = subprocess.run(
                command, cwd=ROOT
            )

            if completed.returncode != 0:
                failure = {
                    "event": "configuration_error",
                    "model": model_name,
                    "batch_size": batch_size,
                    "returncode": completed.returncode
                }

                failures.append(failure)
                log_event(failure)

                print(
                    "CONFIGURATION_FAILED",
                    flush=True
                )

                continue

            path = (
                BENCH / f"{model_name}_b{batch_size}.json"
            )

            report = json.loads(
                path.read_text(encoding="utf-8")
            )

            results.append(report)

            log_event({
                "event": "configuration_complete",
                "model": model_name,
                "batch_size": batch_size
            })

            time.sleep(3)

    summary = {}

    print("\n=== CPU BATCH BENCHMARK SUMMARY ===")

    for model_name in MODELS:
        model_results = [
            r for r in results
            if r["model"] == model_name
        ]

        baseline = next(
            (
                r for r in model_results
                if r["batch_size"] == 1
            ),
            None
        )

        if baseline is None:
            print(f"{model_name}: NO BASELINE")
            continue

        print(f"\n{model_name}")

        valid = []

        for r in model_results:
            same_order = (
                r["record_ids"]
                == baseline["record_ids"]
            )

            differences = sum(
                a != b for a, b in zip(
                    r["predictions"],
                    baseline["predictions"]
                )
            )

            consistent = (
                same_order
                and r["repeat_consistent"]
                and baseline["repeat_consistent"]
                and r["prediction_hash"]
                == baseline["prediction_hash"]
            )

            r["matches_batch1"] = consistent
            r["different_predictions"] = differences

            if consistent:
                valid.append(r)

            print(
                f"  batch={r['batch_size']:2d} | "
                f"{r['images_per_second']:7.2f} img/s | "
                f"RAM={r['peak_rss_mb']:7.0f} MB | "
                f"same_predictions={consistent} | "
                f"differences={differences}"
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
            FULL_SIZE
            / best["images_per_second"]
            / 3600
        )

        summary[model_name] = {
            "threads": THREADS[model_name],
            "batch_size": best["batch_size"],
            "images_per_second": best["images_per_second"],
            "peak_rss_mb": best["peak_rss_mb"],
            "speedup_vs_batch1": speedup,
            "estimated_full_hours": estimated_hours
        }

        print(
            f"  BEST: threads={THREADS[model_name]} | "
            f"batch={best['batch_size']} | "
            f"speedup={speedup:.2f}x | "
            f"estimated={estimated_hours:.2f} h"
        )

    dump(BENCH / "all_results.json", results)
    dump(BENCH / "best_configurations.json", summary)
    dump(BENCH / "failures.json", failures)

    total_hours = sum(
        r["estimated_full_hours"]
        for r in summary.values()
    )

    if len(summary) == len(MODELS):
        print(
            f"\nESTIMATED_TOTAL_HOURS: {total_hours:.2f}"
        )
    else:
        print(
            f"\nPARTIAL_ESTIMATE_HOURS: {total_hours:.2f}"
        )

    expected = 4 * len(BATCHES) + 1

    if (
        len(results) == expected
        and len(summary) == len(MODELS)
    ):
        print("BATCH_BENCHMARK_OK")
    else:
        print("BATCH_BENCHMARK_INCOMPLETE")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--batch-size", type=int)

    args = parser.parse_args()

    try:
        if args.model:
            worker(args.model, args.batch_size)
        else:
            orchestrate()

    except Exception:
        log_event({
            "event": "fatal_error",
            "model": args.model,
            "batch_size": args.batch_size,
            "traceback": traceback.format_exc()
        })
        raise
