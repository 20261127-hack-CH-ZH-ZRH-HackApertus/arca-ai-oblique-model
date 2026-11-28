"""Train two visual probes on the Galaxus derived release and score one held-out product split."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from contract import CLASSES, scored_label
from features import extract, save_probe, scores

MIRROR = {
    "front_angle_left": "front_angle_right", "front_angle_right": "front_angle_left",
    "back_angle_left": "back_angle_right", "back_angle_right": "back_angle_left",
    "left_side": "right_side", "right_side": "left_side",
}


def digest(value):
    return hashlib.sha256(value.encode("utf-8")).digest()


def read_manifest(file):
    with file.open(encoding="utf-8") as source:
        rows = [json.loads(line) for line in source]
    ids = [row["image_id"] for row in rows]
    if not rows or any(not isinstance(i, str) or not i for i in ids) or len(ids) != len(set(ids)):
        raise ValueError(f"{file.name} requires unique, nonempty image identifiers")
    return rows


def image_path(dataset, folder, row):
    relative = Path(row["image_path"])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("image must have a dataset-relative path")
    path = (dataset / relative).resolve(strict=True)
    if not path.is_relative_to(folder) or not path.is_file():
        raise ValueError("image is outside its release directory")
    return path


def check_original(row, source, holdout, dataset):
    product = source["product_id"]
    target = {k: label for k in CLASSES if (label := scored_label(source, k)) is not None}
    if (row["product_id"] != product or not product or row["image_id"] != row["parent_image_id"]
            or row["transform"] != "identity" or row["image_path"] != source["image_path"]
            or row["targets"] != target or row["weights"] != dict.fromkeys(target, 1.0)):
        raise ValueError("original manifest row disagrees with the human/relevant source targets")
    if (int.from_bytes(digest(product), "big") % 5 == 0) != holdout:
        raise ValueError("product assigned to the wrong partition")
    row["path"] = image_path(dataset, dataset / "train_images", row)


def check_augmented(rows, originals, official, dataset, derived):
    parents = {row["image_id"]: row for row in originals}
    mirrors = {row["parent_image_id"] for row in rows if row["transform"] == "horizontal_flip"}
    identities, variants = set(), set()
    for row in rows:
        parent_id = row["parent_image_id"]
        parent = parents.get(parent_id)
        if (parent is None or row["product_id"] != parent["product_id"]
                or row.get("parent_sha256") != parent.get("image_sha256")):
            raise ValueError("augmentation must refer to an original fit image and product")
        targets = parent["targets"]
        if row["transform"] == "identity":
            weights = {**parent["weights"]}
            if parent_id in mirrors:
                weights["perspective"] = 0.5
            if (row["image_id"] != parent_id or row["image_path"] != parent["image_path"]
                    or row["targets"] != targets or row["weights"] != weights):
                raise ValueError("augmented arm has an inconsistent original or supervised weight")
            identities.add(parent_id)
            row["path"] = parent["path"]
        elif row["transform"] == "horizontal_flip":
            if (parent_id in variants or row["image_id"] in official
                    or targets.get("text_classification") != "none" or targets.get("text_language") != "none"
                    or targets.get("perspective") not in MIRROR
                    or row["targets"] != {"perspective": MIRROR[targets["perspective"]]}
                    or row["weights"] != {"perspective": 0.5}):
                raise ValueError("mirror requires a text-free parent, a swapped perspective and half weight")
            variants.add(parent_id)
            row["path"] = image_path(dataset, derived / "images", row)
        else:
            raise ValueError("unrecognized training transform")
    if identities != parents.keys() or len(variants) != len(mirrors):
        raise ValueError("augmented arm does not preserve every fit original")


def partitions(dataset, derived, max_fit=None, max_holdout=None):
    dataset = dataset.resolve(strict=True)
    derived = derived.resolve(strict=True)
    if not derived.is_relative_to(dataset):
        raise ValueError("derived release must be located inside its dataset")
    with (dataset / "train.csv").open(encoding="utf-8-sig", newline="") as source:
        by_id = {}
        for row in csv.DictReader(source):
            if not row["image_id"] or row["image_id"] in by_id:
                raise ValueError("train.csv requires unique nonempty image identifiers")
            by_id[row["image_id"]] = row
    original, augmented, holdout = [read_manifest(derived / (name + ".jsonl"))
                                     for name in ("fit-original", "fit-augmented", "holdout")]
    for rows, held in ((original, False), (holdout, True)):
        for row in rows:
            if row["image_id"] not in by_id:
                raise ValueError("original manifest must be sourced from train.csv")
            check_original(row, by_id[row["image_id"]], held, dataset)
    check_augmented(augmented, original, by_id, dataset, derived)
    if {r["image_id"] for r in holdout} != {
        k for k, row in by_id.items() if int.from_bytes(digest(row["product_id"]), "big") % 5 == 0
    }:
        raise ValueError("derived holdout does not cover the entire canonical product split")
    if any(limit is not None and limit < 1 for limit in (max_fit, max_holdout)):
        raise ValueError("sampling limits must be positive")
    original = sorted(original, key=lambda row: digest(row["image_id"]))[:max_fit]
    selected = {r["image_id"] for r in original}
    augmented = sorted((r for r in augmented if r["parent_image_id"] in selected),
                       key=lambda r: (digest(r["parent_image_id"]), r["transform"] != "identity"))
    holdout = sorted(holdout, key=lambda row: digest(row["image_id"]))[:max_holdout]
    return original, augmented, holdout


def verify_bytes(fit, holdout):
    def sha(row):
        with row["path"].open("rb") as source:
            value = hashlib.file_digest(source, "sha256").digest()
        recorded = row.get("image_sha256")
        if recorded is not None and recorded != value.hex():
            raise ValueError("image bytes differ from the derived release checksum")
        return value

    excluded = {sha(row) for row in holdout}
    if any(sha(row) in excluded for row in fit):
        raise ValueError("fit and holdout share image bytes")


def fit_probe(rows, vectors, device):
    probe = {}
    for field, classes in CLASSES.items():
        subset = [row for row in rows if field in row["targets"]]
        if not subset:
            raise ValueError(f"no supervised fit examples for {field}")
        x = np.stack([vectors[row["path"]] for row in subset])
        x = np.column_stack([x, np.ones(len(subset))])
        labels = [classes.index(row["targets"][field]) for row in subset]
        y = np.eye(len(classes))[labels]
        weights = np.sqrt([row["weights"][field] for row in subset])[:, None]
        x, y = x * weights, y * weights
        penalty = np.eye(x.shape[1])
        penalty[-1, -1] = 0.0
        if device == "cuda":
            import torch
            if not torch.cuda.is_available():
                raise ValueError("CUDA was requested but PyTorch cannot access a CUDA device")
            dx, dy, regularizer = [torch.as_tensor(a, device="cuda") for a in (x, y, penalty)]
            coef = torch.linalg.solve(dx.T @ dx + regularizer, dx.T @ dy).cpu().numpy()
        else:
            coef = np.linalg.solve(x.T @ x + penalty, x.T @ y)
        probe[field] = (coef, np.bincount(labels, minlength=len(classes)) > 0)
    return probe


def metrics(holdout, predictions):
    if len(holdout) != len(predictions):
        raise ValueError("one prediction per holdout row required")
    for row in predictions:
        if set(row) != set(CLASSES) or any(row[field] not in classes for field, classes in CLASSES.items()):
            raise ValueError("invalid six-head prediction")
    by_dimension = {}
    total_support = 0
    total_weighted = 0.0
    for field, classes in CLASSES.items():
        matrix = np.zeros((len(classes), len(classes)), dtype=int)
        for row, pred in zip(holdout, predictions, strict=True):
            if field in row["targets"]:
                matrix[classes.index(row["targets"][field]), classes.index(pred[field])] += 1
        actual, denominator = matrix.sum(axis=1), matrix.sum(axis=1) + matrix.sum(axis=0)
        support = int(actual.sum())
        active = denominator > 0
        f1 = 2 * matrix.diagonal()[active] / denominator[active]
        weighted = float(actual[active] @ f1)
        by_dimension[field] = {"support": support, "macro_f1": float(f1.mean()) if support else None,
                               "weighted_f1": weighted / support if support else None}
        total_weighted += weighted
        total_support += support
    if not total_support:
        raise ValueError("holdout contains no human/relevant labels")
    macro = [entry["macro_f1"] for entry in by_dimension.values() if entry["support"]]
    return {"macro_f1": float(np.mean(macro)), "weighted_f1": total_weighted / total_support,
            "scored_cells": total_support, "by_dimension": by_dimension}


def run(dataset, derived, out, max_fit=None, max_holdout=None, device="cpu"):
    if device not in {"cuda", "cpu"}:
        raise ValueError("expected cpu or cuda")
    if out.exists():
        raise ValueError("choose a fresh output directory for this run")
    original, augmented, held = partitions(dataset, derived, max_fit, max_holdout)
    verify_bytes(augmented, held)
    vectors = {}
    for row in [*augmented, *held]:
        if row["path"] not in vectors:
            with Image.open(row["path"]) as image:
                vectors[row["path"]] = extract(image)
    queries = np.stack([vectors[row["path"]] for row in held])
    holdout_fingerprint = digest("\n".join(sorted(r["image_id"] for r in held))).hex()
    report = {"schema_version": 1, "kind": "paired_visual_probe", "model": "oblique-rgb-ridge",
              "stage": "visual_evidence_only", "device": device, "split": {
                  "method": "sha256(product_id)%5", "fit_original_images": len(original),
                  "fit_variant_images": len(augmented) - len(original), "holdout_images": len(held),
                  "holdout_products": len({r["product_id"] for r in held}), "holdout_ids_sha256": holdout_fingerprint},
              "arms": {}}
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temporary:
        staging = Path(temporary) / "run"
        staging.mkdir()
        for name, rows, filename in (("original", original, "original.npz"), ("augmented", augmented, "probe.npz")):
            probe = fit_probe(rows, vectors, device)
            choices = {field: np.argmax(scores(probe, field, queries), axis=1) for field in CLASSES}
            predictions = [{f: CLASSES[f][choices[f][i]] for f in CLASSES} for i in range(len(held))]
            report["arms"][name] = {"fit_images": len(rows), **metrics(held, predictions)}
            save_probe(probe, staging / filename)
        report["delta_macro_f1"] = report["arms"]["augmented"]["macro_f1"] - report["arms"]["original"]["macro_f1"]
        (staging / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        os.rename(staging, out)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("dataset", "derived", "out"):
        parser.add_argument("--" + flag, required=True, type=Path)
    parser.add_argument("--max-fit", type=int)
    parser.add_argument("--max-holdout", type=int)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    report = run(**vars(parser.parse_args()))
    print(json.dumps(report, allow_nan=False))
