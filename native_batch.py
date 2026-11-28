"""Predict a Galaxus split with native Apertus batches or assemble private Kaggle output."""

import argparse
import csv
import json
import os
import tempfile
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

from batch import FIELDS, publish, read_csv, read_photos, read_predictions
from contract import CLASSES
from native.named_checkpoint import SNAPSHOTS


def official_predictor(args):
    from native.predictor import load_predictor
    return load_predictor(args.checkpoint, args.adapter, args.device, model_id=args.model_id)


def split_images(args):
    if args.split == "holdout":
        if args.manifest or args.dataset is None or args.derived is None:
            raise ValueError("holdout requires --dataset and --derived")
        from train import partitions, verify_bytes
        _, _, held = partitions(args.dataset, args.derived, max_holdout=args.max_holdout)
        verify_bytes([], held)
        return [(row["image_id"], row["path"]) for row in held]
    if args.dataset or args.derived or args.max_holdout is not None or args.manifest is None:
        raise ValueError("dev and final each require --manifest and always run the complete split")
    return [(row.image_id, row.image) for row in read_photos(args.manifest, args.split).values()]


def classify_batch(classifier, images, with_heads):
    import torch
    from native.protocol import OFFSETS, decision_logits, image_states

    with torch.inference_mode():
        hidden = image_states(images, classifier.model, classifier.processor, classifier.max_pixels)
        logits = decision_logits(classifier.model, hidden, classifier.ids).float()
        if logits.shape != (len(images), sum(map(len, CLASSES.values()))):
            raise ValueError("classifier returned an unexpected logit shape")
        logits = logits.cpu()
    if not torch.isfinite(logits).all():
        raise ValueError("native classifier returned non-finite logits")
    results = [({}, {}) for _ in images]
    for field, classes in CLASSES.items():
        scores = logits[:, OFFSETS[field]]
        winners = scores.argmax(dim=1).tolist()
        probabilities = scores.softmax(dim=1).tolist() if with_heads else None
        for index, (labels, heads) in enumerate(results):
            labels[field] = classes[winners[index]]
            if probabilities is not None:
                heads[field] = dict(zip(classes, probabilities[index], strict=True))
    return results


@contextmanager
def staged_outputs(outputs):
    """Stage privately, publish secondary files first, and use the primary CSV as the commit marker."""
    resolved = [path.resolve() for path in outputs]
    if len(set(resolved)) != len(outputs) or any(os.path.lexists(path) for path in outputs):
        raise ValueError("choose distinct, new output files")
    if any(not path.parent.is_dir() for path in outputs):
        raise ValueError("output directories must already exist")
    with ExitStack() as cleanup:
        streams = []
        for output in outputs:
            stream = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="",
                                                 dir=output.parent, prefix=".oblique-native-", delete=False)
            cleanup.callback(Path(stream.name).unlink, missing_ok=True)
            streams.append(cleanup.enter_context(stream))
        yield streams
        with ExitStack() as rollback:
            for stream, output in reversed(list(zip(streams, outputs, strict=True))):
                stream.close()
                os.link(stream.name, output)
                rollback.callback(output.unlink, missing_ok=True)
            rollback.pop_all()


def predict(args, loader=official_predictor):
    from PIL import Image

    if args.batch_size < 1:
        raise ValueError("batch size must be positive")
    outputs = [args.out] if args.heads_out is None else [args.out, args.heads_out]
    with staged_outputs(outputs) as streams:
        records = split_images(args)
        start = time.monotonic()
        classifier = loader(args)
        writer = csv.DictWriter(streams[0], fieldnames=FIELDS)
        writer.writeheader()
        for at in range(0, len(records), args.batch_size):
            block = records[at:at + args.batch_size]
            with ExitStack() as handles:
                images = [handles.enter_context(Image.open(path)) for _, path in block]
                decisions = classify_batch(classifier, images, len(streams) == 2)
            for (image_id, _), (labels, heads) in zip(block, decisions, strict=True):
                writer.writerow({"image_id": image_id, **labels})
                if len(streams) == 2:
                    record = {"image_id": image_id, "labels": labels, "heads": heads}
                    streams[1].write(json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")
    elapsed = time.monotonic() - start
    return {"split": args.split, "image_count": len(records), "batch_size": args.batch_size,
            "max_pixels": classifier.max_pixels, "device": args.device,
            "seconds_including_load": elapsed, "images_per_second_including_load": len(records) / elapsed}


def assemble(args):
    sample = read_predictions(args.sample)
    manifest = args.dev_manifest or (args.sample.resolve(strict=True).parent / "dev.csv")
    dev_ids = {r["image_id"] for r in read_csv(manifest, ("image_id",))}
    if not dev_ids < sample.keys():
        raise ValueError("official dev IDs must be a proper subset of sample IDs")
    final_ids = sample.keys() - dev_ids
    dev = read_predictions(args.dev_predictions)
    if dev.keys() != dev_ids:
        raise ValueError("dev predictions must cover exactly the official dev IDs")
    if args.dev_only:
        final = {key: sample[key] for key in final_ids}
    else:
        final = read_predictions(args.final_predictions)
        if final.keys() != final_ids:
            raise ValueError("final predictions must cover exactly the sample IDs outside dev")
    publish(args.output, sample, {**dev, **final})
    return {"mode": "dev_only_final_placeholders" if args.dev_only else "final_predictions",
            "dev_rows": len(dev), "final_rows": len(final), "total_rows": len(sample)}


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="action", required=True)
    infer = commands.add_parser("predict", help="load the checkpoint and adapter once, then classify image batches")
    infer.add_argument("--split", required=True, choices=("dev", "final", "holdout"))
    infer.add_argument("--manifest", type=Path)
    infer.add_argument("--dataset", type=Path)
    infer.add_argument("--derived", type=Path)
    infer.add_argument("--max-holdout", type=int)
    for flag in ("checkpoint", "adapter", "out"):
        infer.add_argument("--" + flag, type=Path, required=True)
    infer.add_argument("--heads-out", type=Path)
    infer.add_argument("--model-id", choices=tuple(SNAPSHOTS),
                       default="swiss-ai/Apertus-v1.5-8B")
    infer.add_argument("--device", choices=("cuda", "cpu", "mps"), default="cuda")
    infer.add_argument("--batch-size", type=int, default=16)
    join = commands.add_parser("assemble", help="validate per-split predictions and write the complete sample order")
    for flag in ("sample", "dev-predictions", "output"):
        join.add_argument("--" + flag, type=Path, required=True)
    join.add_argument("--dev-manifest", type=Path, help="official dev manifest (default: dev.csv beside sample)")
    final = join.add_mutually_exclusive_group(required=True)
    final.add_argument("--final-predictions", type=Path)
    final.add_argument("--dev-only", action="store_true", help="retain organizer-provided final placeholders")
    return cli


def main():
    cli = parser()
    args = cli.parse_args()
    try:
        result = predict(args) if args.action == "predict" else assemble(args)
    except (ImportError, ValueError, OSError, RuntimeError, KeyError, csv.Error) as error:
        cli.exit(2, f"error: {error}\n")
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
