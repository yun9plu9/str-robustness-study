import argparse
import json
import platform
import time
from pathlib import Path
from collections import defaultdict

import torch
from parseq_modes import MODES, set_mode

from pipeline_core import (
    ROOT, OUT, PROTOCOL,
    ImageReader, PredictionStore,
    aggregate, paired_metrics, sha, dump
)

from adapters import (
    MODELS, load_adapter, checkpoint_path
)

def read_jsonl(path):
    with Path(path).open(encoding="utf-8-sig") as f:
        return [
            json.loads(line)
            for line in f if line.strip()
        ]

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=1)

    parser.add_argument("--mode", choices=MODES, required=True)
    args = parser.parse_args()
    if args.model != "parseq":
        parser.error("Only PARSeq is supported")

    if args.threads < 1 or args.batch_size < 1:
        raise ValueError("Invalid execution settings")

    if args.model == "svtrv2-s" and args.batch_size != 1:
        raise ValueError(
            "SVTR reference run requires batch size 1"
        )

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(42)

    manifest = Path(args.manifest).resolve()
    rows = read_jsonl(manifest)

    output = (
        ROOT / "results" / "predictions"
        / args.run_id / args.mode
    )

    output.mkdir(parents=True, exist_ok=True)

    config = {
        "run_id": args.run_id,
        "model_id": args.model,
        "checkpoint_hash": sha(
            checkpoint_path(args.model)
        ),
        "manifest_sha256": sha(manifest),
        "protocol": PROTOCOL,
        "decoding": args.mode,
        "decode_ar": MODES[args.mode][0],
        "refine_iters": MODES[args.mode][1],
        "mode_module_sha256": sha(
            ROOT / "src/parseq_modes.py"
        ),
        "threads": args.threads,
        "batch_size": args.batch_size,
        "device": "cpu",
        "torch_version": str(torch.__version__),
        "python_version": platform.python_version(),
        "adapter_sha256": sha(
            ROOT / "src/adapters.py"
        ),
        "core_sha256": sha(
            ROOT / "src/pipeline_core.py"
        ),
    }

    print(
        f"\nMODEL: {args.model} | "
        f"images={len(rows)} | "
        f"threads={args.threads} | "
        f"batch={args.batch_size}",
        flush=True
    )

    t0 = time.perf_counter()
    adapter = load_adapter(args.model)
    print('DECODING MODE:', set_mode(adapter, args.mode))
    load_seconds = time.perf_counter() - t0

    print(
        f"MODEL_LOADED: {load_seconds:.2f}s",
        flush=True
    )

    with ImageReader() as reader:
        # Warm-up outside measured predictions.
        warmup = reader.read(rows[0])

        for _ in range(3):
            adapter.predict([warmup])

        with PredictionStore(
            output / "predictions.sqlite",
            config,
            rows
        ) as store:

            pending = store.pending()
            completed = len(rows) - len(pending)

            start = time.perf_counter()

            for offset in range(
                0, len(pending), args.batch_size
            ):
                batch_rows = pending[
                    offset:offset + args.batch_size
                ]

                t_read = time.perf_counter()

                images = [
                    reader.read(r)
                    for r in batch_rows
                ]

                read_seconds = (
                    time.perf_counter() - t_read
                )

                labels, timing = adapter.predict(images)

                if len(labels) != len(batch_rows):
                    raise RuntimeError(
                        "Prediction count mismatch"
                    )

                n = len(batch_rows)

                for r, label in zip(batch_rows, labels):
                    if not isinstance(label, str):
                        raise TypeError("Invalid prediction")

                    store.record(
                        r["record_id"],
                        pred_raw=label,
                        timing={
                            **{
                                k: v / n
                                for k, v in timing.items()
                            },
                            "image_read_s": read_seconds / n,
                            "batch_size_actual": n,
                        }
                    )

                completed += n

                if (
                    completed % 25 == 0
                    or completed == len(rows)
                ):
                    print(
                        f"{args.model}: "
                        f"{completed}/{len(rows)}",
                        flush=True
                    )

            run_seconds = time.perf_counter() - start

            overall = store.export(
                output / "predictions.jsonl"
            )

    predictions = read_jsonl(
        output / "predictions.jsonl"
    )

    strata = defaultdict(list)

    for r in predictions:
        key = "/".join([
            r["dataset_id"],
            r["subset"],
            r["variant"]
        ])

        strata[key].append(r)

    paired = defaultdict(list)

    for r in predictions:
        if r["pair_id"]:
            key = "/".join([
                r["dataset_id"],
                r["subset"]
            ])

            paired[key].append(r)

    punctuation = [
        r for r in predictions
        if any(
            c in __import__("string").punctuation
            for c in r["gt_normalized"]
        )
    ]

    report = {
        "config": config,
        "overall": overall,
        "by_subset_variant": {
            k: aggregate(v)
            for k, v in sorted(strata.items())
        },
        "paired": {
            k: paired_metrics(v)
            for k, v in sorted(paired.items())
        },
        "punctuation_subset": aggregate(punctuation),
        "load_seconds": load_seconds,
        "session_seconds": run_seconds,
    }

    dump(output / "metrics.json", report)

    print(
        "EVALUATION_OK:",
        args.model,
        json.dumps(overall),
        flush=True
    )

if __name__ == "__main__":
    main()
