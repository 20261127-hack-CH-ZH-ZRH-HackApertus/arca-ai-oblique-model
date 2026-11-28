"""Fit a native Apertus adapter and score its paired frozen baseline on unseen products."""

import argparse
import hashlib
import json
import math
import os
import tempfile
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

from .progress import Progress


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "dataset", "derived", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--status-file", type=Path, help="dedicated private aggregate progress JSON for this run")
    parser.add_argument("--arm", choices=("original", "augmented"), required=True)
    parser.add_argument("--method", choices=("rows", "lora"), required=True)
    parser.add_argument("--device", choices=("cuda", "mps", "cpu"), default="cuda")
    parser.add_argument("--max-pixels", type=int, default=262144)
    parser.add_argument("--max-fit", type=int)
    parser.add_argument("--max-holdout", type=int)
    parser.add_argument("--batch-size", type=int, default=1, help="images per inference prefill")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--l2", type=float, default=0.01, help="penalty for fitted output token rows")
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--alpha", type=float, default=16)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--accumulate", type=int, default=8, help="images per attention adapter update")
    args = parser.parse_args()
    if args.epochs is None:
        args.epochs = 40 if args.method == "rows" else 1
    if args.learning_rate is None:
        args.learning_rate = 0.0003 if args.method == "rows" else 0.0001
    if args.max_pixels < 16384 or min(args.batch_size, args.epochs, args.rank, args.layers, args.accumulate) < 1:
        parser.error("invalid image budget or training counts")
    if any(n is not None and n < 1 for n in (args.max_fit, args.max_holdout)):
        parser.error("sample limits must be positive")
    if not all(math.isfinite(n) and n > 0 for n in (args.learning_rate, args.alpha)) or not 0 <= args.l2 < math.inf:
        parser.error("invalid learning rate, regularization or LoRA scale")
    if os.path.lexists(args.out) or not args.out.parent.is_dir():
        parser.error("--out must be a new directory inside an existing private output parent")
    if args.status_file is not None and args.status_file.resolve().is_relative_to(args.out.resolve()):
        parser.error("--status-file must live outside the new run directory")
    return args


def run(args, work, progress):
    import torch
    from . import data, lora, protocol, rows

    start = perf_counter()
    torch.manual_seed(args.seed)
    args.adapter = work / "adapter.safetensors"
    fit, held = data.load_partitions(args.dataset, args.derived, args.arm, args.max_fit, args.max_holdout)
    progress.update("loading_model", 0, 1)
    model, processor, ids = rows.load_runtime(args.checkpoint, args.device)
    if args.device == "cuda":
        if model.lm_head.weight.dtype != torch.bfloat16 or not torch.cuda.is_bf16_supported():
            raise ValueError("native CUDA fitting expects a BF16 model and compatible GPU")
        torch.cuda.reset_peak_memory_stats()

    def extract(records, phase):
        return rows.extract(records, args.dataset, model, processor, args.max_pixels, args.batch_size, progress, phase)

    def score(states):
        with torch.no_grad():
            decisions = protocol.predictions_from_logits(protocol.decision_logits(model, states, ids))
        return data.evaluate(held, {r["image_id"]: p for r, p in zip(held, decisions, strict=True)})

    valid_states = extract(held, "validation_prefill")
    frozen = score(valid_states)
    training_start = perf_counter()
    if args.method == "rows":
        delta = rows.fit_rows(model, ids, extract(fit, "fit_prefill"), fit, args.epochs, args.learning_rate, args.l2, progress)
        progress.update("saving_adapter", 0, 1)
        rows.save_adapter(args.adapter, delta, ids, args.checkpoint, args.max_pixels)
        rows.apply_adapter(model, processor, ids, args.checkpoint, args.adapter)
        parameters = delta.numel()
    else:
        parameters = lora.train(args, model, processor, ids, args.dataset, fit, progress)
        lora.load_lora(model, processor, ids, args.adapter, args.max_pixels, args.checkpoint)
    fit_end = perf_counter()
    # Updating attention changes every visual state; a head-only update leaves the cached states valid.
    if args.method == "lora":
        valid_states = extract(held, "postfit_prefill")
    progress.update("evaluating", 0, 1)
    adapted = score(valid_states)
    progress.update("evaluating", 1, 1)
    with args.adapter.open("rb") as source:
        adapter_sha = hashlib.file_digest(source, "sha256").hexdigest()
    report = {
        "schema_version": 1, "kind": "native_apertus_holdout", "arm": args.arm,
        "checkpoint_sha256": rows.checkpoint_fingerprint(args.checkpoint),
        "adapter_sha256": adapter_sha, "protocol_sha256": rows.protocol_fingerprint(ids),
        "trained_parameters": parameters, "adapter_bytes": args.adapter.stat().st_size,
        "settings": {k: value for k, value in vars(args).items() if not isinstance(value, Path)},
        "packages": {n: version(n) for n in ("torch", "torchvision", "transformers", "Pillow", "safetensors")},
        "split": {"method": "sha256(product_id)%5", "fitting_records": len(fit), "holdout_images": len(held),
                  "holdout_products": len({r["product_id"] for r in held}),
                  "holdout_ids_sha256": hashlib.sha256("\n".join(sorted(r["image_id"] for r in held)).encode()).hexdigest()},
        "frozen": frozen, "fitted": adapted,
        "elapsed_seconds": {"fit_and_merge": fit_end - training_start, "total": perf_counter() - start},
        "peak_cuda_bytes": torch.cuda.max_memory_allocated() if args.device == "cuda" else None,
    }
    (work / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    args = parse_args()
    progress = Progress(getattr(args, "status_file", None))
    try:
        progress.update("preparing_data", 0, 1)
        with tempfile.TemporaryDirectory(dir=args.out.parent, prefix=".oblique-fit-") as tmp:
            work = Path(tmp) / "completed"
            work.mkdir(mode=0o700)
            run(args, work, progress)
            progress.update("publishing", 0, 1)
            if os.path.lexists(args.out):
                raise FileExistsError(args.out)
            # A competing successful publisher leaves a nonempty directory, which rename cannot replace.
            work.rename(args.out)
        progress.update("completed", 1, 1)
    except BaseException as exc:
        try:
            progress.fail()
        except (OSError, ValueError) as failure:
            exc.add_note(f"Could not write training failure progress ({type(failure).__name__})")
        raise
    print("Published native adapter and holdout report to", args.out)


if __name__ == "__main__":
    main()
