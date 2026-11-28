"""Read the shared, product-separated Galaxus release for native Apertus training."""

import csv
from collections.abc import Mapping
from pathlib import Path

from contract import CLASSES
from train import image_path as checked_path
from train import metrics, partitions, verify_bytes


def local_image(dataset, image_path):
    root = Path(dataset).resolve(strict=True)
    return checked_path(root, root, {"image_path": image_path})


def _training_row(record, parents):
    row = {**parents[record["parent_image_id"]], **record}
    # Keep the fit labels and their sample weights independent of evaluation provenance.
    if record["transform"] != "identity":
        for field in CLASSES:
            row[field] = record["targets"].get(field, "")
            row[field + "_source"] = "derived"
            row[field + "_relevant"] = "true" if field in record["targets"] else "false"
    return row


def load_partitions(dataset, derived, arm, max_fit=None, max_holdout=None):
    if arm not in {"original", "augmented"}:
        raise ValueError("arm must be original or augmented")
    root = Path(dataset).resolve(strict=True)
    original, augmented, held = partitions(root, Path(derived), max_fit, max_holdout)
    fit = original if arm == "original" else augmented
    verify_bytes(fit, held)
    parent_ids = {r["parent_image_id"] for r in (*fit, *held)}
    with (root / "train.csv").open(encoding="utf-8-sig", newline="") as source:
        parents = {r["image_id"]: r for r in csv.DictReader(source) if r["image_id"] in parent_ids}
    return [_training_row(r, parents) for r in fit], [_training_row(r, parents) for r in held]


def evaluate(rows, predictions):
    if any(row["transform"] != "identity" for row in rows):
        raise ValueError("evaluation requires original held-out photos")
    ids = [row["image_id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("evaluation requires unique image identifiers")
    if isinstance(predictions, Mapping):
        if set(ids) != predictions.keys():
            raise ValueError("prediction identifiers must match the holdout exactly")
        predictions = [predictions[i] for i in ids]
    return metrics(rows, predictions)
