"""Fit the six native Apertus answer-token heads on cached training states."""

import hashlib
import math

import torch

from contract import CLASSES
from native.protocol import predictions_from_logits
from train import metrics


def _bias_direction(states):
    # The final prompt token supplies a shared direction even though the LM head has no bias.
    mean = states.mean(0)
    mean_square = mean.dot(mean)
    if mean_square <= torch.finfo(states.dtype).tiny:
        return torch.zeros_like(mean)
    direction = mean / mean_square
    # With nearly centered states, a large multiplier would amplify tiny shifts at prediction.
    if (states @ direction).square().mean() > 100:
        return torch.zeros_like(mean)
    return direction


def _fit_field(states, direction, rows, field, classes, ridge, balance):
    indices = [i for i, row in enumerate(rows) if field in row["targets"]]
    if not indices:
        raise ValueError(f"no eligible training examples for {field}")
    x = states[indices]
    values = torch.tensor([classes.index(rows[i]["targets"][field]) for i in indices], device=x.device)
    weights = x.new_tensor([rows[i]["weights"][field] for i in indices])
    if not torch.isfinite(weights).all() or (weights <= 0).any():
        raise ValueError(f"invalid training weights for {field}")
    targets = torch.nn.functional.one_hot(values, len(classes)).to(x)
    counts = weights @ targets
    weights = weights * counts[values].pow(-balance)
    weights = weights / weights.mean()

    # Remove the unpenalized bias coordinate by weighted least squares, then fold it
    # back into ordinary native token rows. This identity also holds for unseen states.
    bias = x @ direction
    denominator = (weights * bias.square()).sum().clamp_min(torch.finfo(x.dtype).tiny)
    averaging = (weights * bias) / denominator
    x_mean, y_mean = averaging @ x, averaging @ targets
    root_weight = weights.sqrt().unsqueeze(1)
    design = (x - bias[:, None] * x_mean) * root_weight
    response = (targets - bias[:, None] * y_mean) * root_weight

    dual = design.shape[0] < design.shape[1]
    gram = design @ design.T if dual else design.T @ design
    # Normalize to the average squared length of an eligible residual training state.
    strength = (ridge * gram.diagonal().sum() / len(design)).clamp_min(torch.finfo(x.dtype).eps)
    gram.diagonal().add_(strength)
    rhs = response if dual else design.T @ response
    coef = torch.cholesky_solve(rhs, torch.linalg.cholesky(gram))
    if dual:
        coef = design.T @ coef
    return (coef + direction[:, None] * (y_mean - x_mean @ coef)).T


@torch.no_grad()
def fit_ridge_head(features, rows, original, *, ridge=0.1, balance=0.5, logit_scale=12.0):
    """Return a float32 native LM-head delta on the features' device, in contract order.

    Each dimension uses only its eligible training labels. A balance exponent of zero
    keeps the original weights, and one equalizes each observed class's total weight.
    logit_scale sets a common scoring unit and leaves within-head argmax unchanged.
    """
    if not (math.isfinite(ridge) and ridge > 0 and 0 <= balance <= 1
            and math.isfinite(logit_scale) and logit_scale > 0):
        raise ValueError("invalid ridge penalty, balance exponent or logit scale")
    if features.ndim != 2 or not len(rows) or len(features) != len(rows):
        raise ValueError("expected a two-dimensional state matrix with one row per training example")
    expected = (sum(map(len, CLASSES.values())), features.shape[1])
    if original.shape != expected or not torch.isfinite(original).all() or not torch.isfinite(features).all():
        raise ValueError("incompatible native answer rows or non-finite states")
    states = features.detach().float()
    direction = _bias_direction(states)
    fitted = torch.cat([_fit_field(states, direction, rows, field, classes, ridge, balance)
                        for field, classes in CLASSES.items()])
    return fitted.mul_(logit_scale).sub_(original.detach().to(fitted))


def _grouped_indices(rows, max_fit, max_valid):
    # Link products sharing image bytes or a source image, including augmented variants.
    parents = {}

    def root(group):
        parents.setdefault(group, group)
        while parents[group] != group:
            parents[group] = parents[parents[group]]
            group = parents[group]
        return group

    seen = {}
    for row in rows:
        product = root(row["product_id"])
        for key, value in (("image", row.get("parent_image_id")), ("sha", row.get("image_sha256")),
                           ("sha", row.get("parent_sha256"))):
            if value:
                other = root(seen.setdefault((key, value), product))
                parents[max(product, other)] = min(product, other)
                product = min(product, other)
    groups = {root(row["product_id"]) for row in rows}
    if len(groups) < 2:
        raise ValueError("selection requires at least two independent training products")
    def order(identifier):
        return hashlib.sha256(("contender-ridge-v1/" + identifier).encode()).digest()

    valid_groups = set(sorted(groups, key=order)[::5])
    fit, valid = [], []
    for i in sorted(range(len(rows)), key=lambda i: order(rows[i]["image_id"])):
        row = rows[i]
        if root(row["product_id"]) not in valid_groups:
            fit.append(i)
        elif row.get("transform", "identity") == "identity":
            valid.append(i)
    return fit[:max_fit], valid[:max_valid]


@torch.no_grad()
def select_ridge_head(features, rows, original, *, ridges=(0.03, 0.3), balances=(0.0, 0.5),
                      max_fit=1536, max_valid=384, logit_scale=12.0):
    """Select by inner training-product mean macro F1; refit the winner on every supplied row."""
    if not ridges or not balances or any(n is not None and n < 1 for n in (max_fit, max_valid)):
        raise ValueError("selection requires candidate values and positive sample limits")
    fit, valid = _grouped_indices(rows, max_fit, max_valid)
    if not valid or not fit:
        raise ValueError("selection requires fit rows and original validation images")
    train_x, valid_x = features[fit], features[valid].float()
    train_rows, valid_rows = [rows[i] for i in fit], [rows[i] for i in valid]
    base = original.detach().to(valid_x)
    trials = []
    for ridge in ridges:
        for balance in balances:
            delta = fit_ridge_head(train_x, train_rows, base, ridge=ridge, balance=balance, logit_scale=logit_scale)
            # Match the native row merge precision before scoring the candidate.
            head = (base + delta).to(original.dtype).float()
            logits = valid_x @ head.T
            score = metrics(valid_rows, predictions_from_logits(logits))
            trials.append({"ridge": ridge, "balance": balance, "macro_f1": score["macro_f1"],
                           "weighted_f1": score["weighted_f1"]})
    best = max(trials, key=lambda trial: trial["macro_f1"])
    delta = fit_ridge_head(features, rows, original, ridge=best["ridge"], balance=best["balance"],
                           logit_scale=logit_scale)
    return delta, {"inner_fit_rows": len(fit), "inner_validation_rows": len(valid),
                   "refit_rows": len(rows), "winner": best, "trials": trials}
