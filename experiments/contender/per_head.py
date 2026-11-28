"""Select native answer-row ridge penalties and smoothed class scales on training products."""

import argparse
from pathlib import Path

import torch

from contract import CLASSES
from fit_head import _bias_direction, _fit_field, _grouped_indices
from native.protocol import OFFSETS, predictions_from_logits
from train import metrics
import run as runner


def prior_scale(records, field, labels, power, ref):
    counts = dict.fromkeys(labels, 4.0)
    for row in records:
        if field in row["targets"]:
            counts[row["targets"][field]] += row["weights"][field]
    values = ref.new_tensor(list(counts.values()))
    return (values / values.max()).pow(-power).unsqueeze(1)


def macro_f1(target, prediction, n_classes):
    matrix = torch.bincount(target * n_classes + prediction, minlength=n_classes**2).view(n_classes, n_classes)
    denom = matrix.sum(0) + matrix.sum(1)
    active = denom > 0
    return (2 * matrix.diag()[active] / denom[active]).mean().item()


@torch.no_grad()
def select_per_head(features, records, original):
    # One inner split serves every hyperparameter. The frozen outer holdout is read by the caller after saving.
    inner_fit, inner_val = _grouped_indices(records, 2048, 1024)
    if not inner_fit or not inner_val:
        raise ValueError("per-field selection requires separate fitting and validation products")
    fit = [records[i] for i in inner_fit]
    valid = [records[i] for i in inner_val]
    x, valid_x = features[inner_fit].float(), features[inner_val].to(original.dtype)
    all_x = features.float()
    direction, full_direction = _bias_direction(x), _bias_direction(all_x)
    choices, fitted = {}, []
    for field, labels in CLASSES.items():
        eligible = [i for i, row in enumerate(valid) if field in row["targets"]]
        if not eligible:
            raise ValueError(f"no eligible validation examples for {field}")
        target = torch.tensor([labels.index(valid[i]["targets"][field]) for i in eligible], device=x.device)
        trials = []
        # Start with the pilot's setting; the selection margin favors it when evidence is weak.
        for ridge, balance in ((0.03, 0.), (0.03, 0.5), (0.3, 0.), (0.3, 0.5)):
            head = _fit_field(x, direction, fit, field, labels, ridge, balance)
            for power in (0., 0.25, 0.5):
                weight = (12. * head * prior_scale(fit, field, labels, power, head)).to(original.dtype)
                logits = valid_x[eligible] @ weight.T
                value = macro_f1(target, logits.argmax(1), len(labels))
                trials.append({"ridge": ridge, "balance": balance, "prior_power": power, "macro_f1": value})
        best = max(trials, key=lambda trial: trial["macro_f1"])
        if best["macro_f1"] - trials[0]["macro_f1"] < 0.005:
            best = trials[0]
        # Recompute both coefficients and training prevalence using all fit products.
        head = _fit_field(all_x, full_direction, records, field, labels, best["ridge"], best["balance"])
        fitted.append(12. * head * prior_scale(records, field, labels, best["prior_power"], head))
        choices[field] = {"inner_support": len(eligible), "winner": best, "trials": trials}
    delta = torch.cat(fitted) - original.float()
    return delta, {"variant": "per_field_ridge_smoothed_priors", "inner_fit_rows": len(fit),
                   "inner_validation_rows": len(valid), "refit_rows": len(records), "fields": choices,
                   "selection_margin": 0.005, "prior_pseudocount": 4.0}


def logistic_design(features, rank=512):
    """Whiten the training subspace and keep an explicit coordinate for the shared prompt."""
    x = features.float()
    mean, direction = x.mean(0), _bias_direction(x)
    bias = x @ direction
    centered = x - bias[:, None] * mean
    rank = min(rank, *centered.shape)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(2026)
        _, singular, basis = torch.pca_lowrank(centered, q=rank, center=False, niter=2)
    ridge = (0.03 * centered.square().sum() / len(x)).clamp_min(1e-6)
    projection = basis * (len(x) / (singular.square() + ridge)).sqrt()
    design = torch.cat((centered @ projection, bias[:, None]), dim=1)
    return design, projection, mean, direction


def native_weight(fitted, projection, mean, direction):
    slopes = fitted[:, :-1] @ projection.T
    return slopes + (fitted[:, -1] - slopes @ mean)[:, None] * direction


def logistic_fit(design, records, initial, penalty, balance):
    objective_fields = []
    for field, classes in CLASSES.items():
        eligible = [i for i, row in enumerate(records) if field in row["targets"]]
        idx = torch.tensor(eligible)
        target = torch.tensor([classes.index(records[i]["targets"][field]) for i in eligible])
        sample_weight = design.new_tensor([records[i]["weights"][field] for i in eligible])
        counts = torch.bincount(target, weights=sample_weight, minlength=len(classes))
        sample_weight *= counts[target].pow(-balance)
        objective_fields.append((OFFSETS[field], idx, target, sample_weight / sample_weight.sum()))
    weight = initial.detach().clone().requires_grad_()
    optimizer = torch.optim.LBFGS([weight], lr=1., max_iter=32, history_size=8,
                                  tolerance_grad=1e-5, line_search_fn="strong_wolfe")

    def step():
        optimizer.zero_grad()
        logits = design @ weight.T
        losses = [torch.nn.functional.cross_entropy(logits[idx, span], y, reduction="none") @ w
                  for span, idx, y, w in objective_fields]
        loss = (torch.stack(losses).sum() + 0.5 * penalty * weight[:, :-1].square().sum()) / len(losses)
        if not torch.isfinite(loss):
            raise ValueError("nonfinite logistic training objective")
        loss.backward()
        return loss

    optimizer.step(step)
    return weight.detach()


def logistic_start(design, records):
    direction = torch.zeros(design.shape[1])
    direction[-1] = 1.
    return 4.0 * torch.cat([_fit_field(design, direction, records, field, labels, 0.03, 0.)
                            for field, labels in CLASSES.items()])


def select_logistic(features, records, original):
    split_fit, split_val = _grouped_indices(records, 2048, 1024)
    fit, val = [records[i] for i in split_fit], [records[i] for i in split_val]
    z, projection, mean, direction = logistic_design(features[split_fit])
    initial = logistic_start(z, fit)
    trials = []
    for penalty in (0.01, 0.08):
        for balance in (0., 0.4):
            coef = logistic_fit(z, fit, initial, penalty, balance)
            head = native_weight(coef, projection, mean, direction).to(original.dtype)
            logits = features[split_val].to(original.dtype) @ head.T
            values = metrics(val, predictions_from_logits(logits))
            trials.append({"penalty": penalty, "balance": balance, "macro_f1": values["macro_f1"],
                           "weighted_f1": values["weighted_f1"]})
    winner = max(trials, key=lambda trial: trial["macro_f1"])
    full, projection, mean, direction = logistic_design(features)
    coef = logistic_fit(full, records, logistic_start(full, records), winner["penalty"], winner["balance"])
    return (native_weight(coef, projection, mean, direction) - original.float(),
            {"variant": "regularized_multiclass_logistic", "inner_fit_rows": len(fit),
             "inner_validation_rows": len(val), "refit_rows": len(records),
             "retained_rank": projection.shape[1], "winner": winner, "trials": trials})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("cache", "checkpoint", "out"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--method", choices=("per-field", "logistic"), default="per-field")
    args = parser.parse_args()
    selector, name = ((select_logistic, "native_apertus_regularized_logistic") if args.method == "logistic"
                      else (select_per_head, "native_apertus_per_field_ridge"))
    runner.run(args, selector=selector, method=name)
