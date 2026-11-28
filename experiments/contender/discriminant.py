"""Blend a pooled within-class Gaussian discriminant and the fitted native answer rows."""

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

import torch

from contract import CLASSES
from native import data, protocol, rows

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fit_head import _bias_direction, _grouped_indices, fit_ridge_head
from run import load_cache


def discriminant(x, records, field, direction, shrinkage):
    labels = CLASSES[field]
    idx = [i for i, r in enumerate(records) if field in r["targets"]]
    x = x[idx]
    y = torch.tensor([labels.index(records[i]["targets"][field]) for i in idx])
    if not idx:
        raise ValueError(f"no eligible labels for {field}")
    count = torch.bincount(y, minlength=len(labels)).float()
    mean = x.mean(0)
    centered = x - mean
    centers = torch.zeros(len(labels), x.shape[1]).index_add_(0, y, centered) / count[:, None].clamp_min(1)
    within = centered - centers[y]
    # Solve (pooled covariance + isotropic shrinkage I) W = class centroids.
    strength = (shrinkage * within.square().sum() / within.shape[1]).clamp_min(1e-6)
    if len(within) < within.shape[1]:
        gram = within @ within.T
        gram.diagonal().add_(strength)
        inverse = torch.cholesky_solve(within @ centers.T, torch.linalg.cholesky(gram))
        coef = (centers.T - within.T @ inverse) * (len(x) / strength)
    else:
        gram = within.T @ within
        gram.diagonal().add_(strength)
        coef = torch.cholesky_solve(centers.T, torch.linalg.cholesky(gram)) * len(x)
    # Convert affine Gaussian scores to the native bias-free LM head using its prompt direction.
    intercept = -mean @ coef - 0.5 * (centers * coef.T).sum(1)
    intercept[count == 0] = -1000
    likelihood = coef.T + intercept[:, None] * direction
    priors = (count.clamp_min(1) / len(x)).log()[:, None] * direction
    return likelihood, priors, count > 0


def normalize(head, features, active):
    # Match the two classifiers' units with a training-only RMS computed on observed classes.
    centered = head - head[active].mean(0)
    scale = (features @ centered[active].T).square().mean().sqrt().clamp_min(1e-6)
    return centered / scale


@torch.no_grad()
def fit(x, records, base, ridge_params):
    fit_idx, valid_idx = _grouped_indices(records, 2048, 512)
    tx, vx = x[fit_idx].float(), x[valid_idx].float()
    train, valid = [records[i] for i in fit_idx], [records[i] for i in valid_idx]
    direction = _bias_direction(tx)
    native = base.float() + fit_ridge_head(tx, train, base, **ridge_params)
    selected = {}
    for field, span in protocol.OFFSETS.items():
        # Store only the chosen settings. Validation examples never enter either covariance.
        best = None
        for shrink in (0.3, 2.0):
            likelihood, priors, active = discriminant(tx, train, field, direction, shrink)
            linear = normalize(native[span], tx, active)
            for prior in (0., 1.):
                gaussian = normalize(likelihood + prior * priors, tx, active)
                for blend in (0., 0.35, 0.7, 1.):
                    candidate = (1. - blend) * linear + blend * gaussian
                    pred = (vx.to(base.dtype) @ candidate.to(base.dtype).T).argmax(-1).tolist()
                    labels = CLASSES[field]
                    counts = torch.zeros(len(labels), len(labels))
                    for row, j in zip(valid, pred, strict=True):
                        if field in row["targets"]:
                            counts[labels.index(row["targets"][field]), j] += 1
                    denom = counts.sum(0) + counts.sum(1)
                    score = float((2 * counts.diagonal()[denom > 0] / denom[denom > 0]).mean())
                    if best is None or (score, -blend) > (best["macro_f1"], -best["blend"]):
                        best = dict(macro_f1=score, shrink=shrink, prior=prior, blend=blend)
        selected[field] = best
    x = x.float()
    native = base.float() + fit_ridge_head(x, records, base, **ridge_params)
    direction = _bias_direction(x)
    result = native.clone()
    for field, span in protocol.OFFSETS.items():
        config = selected[field]
        blend = config["blend"]
        if blend:
            likelihood, priors, active = discriminant(x, records, field, direction, config["shrink"])
            gaussian = normalize(likelihood + config["prior"] * priors, x, active)
            result[span] = 12 * ((1 - blend) * normalize(native[span], x, active) + blend * gaussian)
    return result - base.float(), selected


if __name__ == "__main__":
    from datetime import datetime, timezone
    from time import perf_counter
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("cache", "baseline", "checkpoint", "out"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    start = perf_counter()
    records, x, ids, base, pixels = load_cache(args.cache, "fit")
    baseline = json.loads((args.baseline / "report.json").read_text())
    params = {key: baseline["selection"]["winner"][key] for key in ("ridge", "balance")}
    delta, config = fit(x, records, base, params)
    if os.path.lexists(args.out):
        raise FileExistsError(args.out)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as temp:
        staging = Path(temp) / "complete"
        staging.mkdir(mode=0o700)
        artifact = staging / "adapter.safetensors"
        rows.save_adapter(artifact, delta.contiguous(), ids, args.checkpoint, pixels)
        frozen_at = datetime.now(timezone.utc).isoformat()
        held, vx, valid_ids, valid_base, valid_pixels = load_cache(args.cache, "holdout")
        if not(torch.equal(valid_ids, ids) and torch.equal(valid_base, base) and valid_pixels == pixels):
            raise ValueError("inconsistent holdout protocol")
        if {r["product_id"] for r in records} & {r["product_id"] for r in held}:
            raise ValueError("training and holdout share products")
        weight = (base.float() + delta).to(base.dtype)
        score = data.evaluate(held, protocol.predictions_from_logits(vx.to(base.dtype) @ weight.T))
        report = dict(method="pooled_gaussian_native_linear_blend", fit_images=len(records), holdout_images=len(held),
                      holdout_products=len({r["product_id"] for r in held}), inner_selections=config,
                      frozen_at_utc=frozen_at, adapter_sha256=hashlib.sha256(artifact.read_bytes()).hexdigest(),
                      holdout_ids_sha256=hashlib.sha256("\n".join(sorted(r["image_id"] for r in held)).encode()).hexdigest(),
                      fitted=score, elapsed_seconds=perf_counter()-start)
        (staging / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
        staging.rename(args.out)
    print(json.dumps(report), flush=True)
