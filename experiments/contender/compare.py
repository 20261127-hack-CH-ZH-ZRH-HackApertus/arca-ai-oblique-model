"""Compare two native output-row adapters on one private, product-held-out training cache."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from contract import CLASSES
from native import data, protocol, rows

# The training scripts are also deployed as siblings in the private worker's code directory.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run import load_cache


def validate_holdout(records, states, token_ids, base, pixels):
    width = sum(map(len, CLASSES.values()))
    if (not records or states.ndim != 2 or base.shape != (width, states.shape[1])
            or token_ids.shape != (width,) or token_ids.dtype != torch.int64
            or token_ids.unique().numel() != width or (token_ids < 0).any()
            or states.dtype != torch.bfloat16 or base.dtype != torch.bfloat16 or pixels < 16384
            or not torch.isfinite(states).all() or not torch.isfinite(base).all()):
        raise ValueError("invalid native BF16 holdout states or answer-token rows")
    indexes = {}
    for i, row in enumerate(records):
        image, product = row["image_id"], row["product_id"]
        fold = int.from_bytes(hashlib.sha256(product.encode()).digest(), "big") % 5
        if (not image or not product or image in indexes or fold != 0 or row["transform"] != "identity"
                or row["parent_image_id"] != image
                or any(field not in CLASSES or label not in CLASSES[field] for field, label in row["targets"].items())):
            raise ValueError("expected unique original records from the canonical labelled training holdout")
        indexes[image] = i
    return indexes


def checkpoint_rows(checkpoint, token_ids):
    """Read only the native answer rows from the staged output-layer shard."""
    config = json.loads((checkpoint / "config.json").read_text())
    if config.get("model_type") != "apertus1p5":
        raise ValueError("expected a native Apertus v1.5 checkpoint")
    index = checkpoint / "model.safetensors.index.json"
    name = "lm_head.weight"
    shard = json.loads(index.read_text())["weight_map"][name] if index.is_file() else "model.safetensors"
    if Path(shard).name != shard:
        raise ValueError("invalid checkpoint shard name")
    with safe_open(checkpoint / shard, framework="pt") as source:
        head = source.get_slice(name)
        return torch.cat([head[i:i + 1] for i in token_ids.tolist()])


def select_holdout(cache, subset_cache):
    records, states, ids, base, pixels = load_cache(cache, "holdout")
    indexes = validate_holdout(records, states, ids, base, pixels)
    if subset_cache is not None:
        subset, subset_states, subset_ids, subset_base, subset_pixels = load_cache(subset_cache, "holdout")
        validate_holdout(subset, subset_states, subset_ids, subset_base, subset_pixels)
        if subset_pixels != pixels or not torch.equal(ids, subset_ids) or not torch.equal(base, subset_base):
            raise ValueError("requested subset comes from a different native model or input protocol")
        chosen = []
        for row in subset:
            index = indexes.get(row["image_id"])
            if index is None or records[index] != row:
                raise ValueError("requested holdout is not an exact record subset of the main cache")
            chosen.append(index)
        states, records = states[chosen], subset
    return records, states, ids, base, pixels


def predict_adapter(path, states, base, checkpoint_sha, protocol_sha, pixels):
    with safe_open(path, framework="pt") as source:
        meta = source.metadata() or {}
        if (meta.get("format") != "galaxus-native-token-rows-v1" or meta.get("checkpoint") != checkpoint_sha
                or meta.get("protocol") != protocol_sha or meta.get("max_pixels") != str(pixels)
                or set(source.keys()) != {"delta"}):
            raise ValueError("adapter checkpoint, answer-token protocol, type or image area mismatch")
        delta = source.get_tensor("delta")
    if delta.dtype != torch.float32 or delta.shape != base.shape or not torch.isfinite(delta).all():
        raise ValueError("invalid native output-row adapter shape, precision or values")
    merged = (base.float() + delta).to(torch.bfloat16)
    if not torch.isfinite(merged).all():
        raise ValueError("non-finite merged BF16 answer rows")
    logits = torch.nn.functional.linear(states, merged)
    if not torch.isfinite(logits).all():
        raise ValueError("non-finite BF16 answer logits")
    return protocol.predictions_from_logits(logits)


def bootstrap_difference(records, baseline, candidate, replicates, seed):
    """Resample products in pairs, allowing the scored class set to change at each draw."""
    products = {p: i for i, p in enumerate(sorted({r["product_id"] for r in records}))}
    width = sum(map(len, CLASSES.values()))
    # Each product contributes true positives and the sum of true and predicted class supports.
    counts = np.zeros((len(products), 2, 2, width), dtype=np.int32)
    for row, before, after in zip(records, baseline, candidate, strict=True):
        product = products[row["product_id"]]
        for field, truth in row["targets"].items():
            start = protocol.OFFSETS[field].start
            actual = start + CLASSES[field].index(truth)
            for j, outputs in enumerate((before, after)):
                guess = start + CLASSES[field].index(outputs[field])
                counts[product, j, 0, actual] += int(guess == actual)
                counts[product, j, 1, actual] += 1
                counts[product, j, 1, guess] += 1
    rng = np.random.default_rng(seed)
    differences = []
    for _ in range(replicates):
        sample = rng.integers(len(products), size=len(products))
        tp, denom = counts[sample].sum(axis=0).transpose(1, 0, 2)
        eligible = denom > 0
        f1 = np.divide(2 * tp, denom, where=eligible, out=np.zeros_like(tp, dtype=float))
        field_scores = []
        for span in protocol.OFFSETS.values():
            active = eligible[:, span].sum(axis=1)
            if active.all():
                field_scores.append(f1[:, span].sum(axis=1) / active)
        if field_scores:
            means = np.mean(field_scores, axis=0)
            differences.append(means[1] - means[0])
    if not differences:
        raise ValueError("no bootstrap replicate contains a scored cell")
    return {"unit": "product", "requested_replicates": replicates, "scored_replicates": len(differences),
            "seed": seed, "percentile_95_interval": np.quantile(differences, [.025, .975]).tolist()}


@torch.no_grad()
def compare(args):
    if args.bootstrap < 0 or args.seed < 0:
        raise ValueError("bootstrap count and seed must be nonnegative")
    held, states, ids, base, pixels = select_holdout(args.cache, args.subset_cache)
    if not torch.equal(base, checkpoint_rows(args.checkpoint, ids)):
        raise ValueError("cached base answer rows differ from the staged checkpoint")
    checkpoint_sha, protocol_sha = rows.checkpoint_fingerprint(args.checkpoint), rows.protocol_fingerprint(ids)
    report = {"kind": "paired_native_training_holdout", "checkpoint_sha256": checkpoint_sha,
              "protocol_sha256": protocol_sha, "max_pixels": pixels, "holdout_images": len(held),
              "holdout_products": len({r["product_id"] for r in held}), "holdout_ids_sha256": hashlib.sha256(
                  "\n".join(sorted(r["image_id"] for r in held)).encode()).hexdigest()}
    predictions = []
    for name, path in (("baseline", args.baseline), ("candidate", args.candidate)):
        predicted = predict_adapter(path, states, base, checkpoint_sha, protocol_sha, pixels)
        with path.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
        report[name] = {"adapter_sha256": digest, **data.evaluate(held, predicted)}
        predictions.append(predicted)
    report["candidate_minus_baseline"] = {key: report["candidate"][key] - report["baseline"][key]
                                          for key in ("macro_f1", "weighted_f1")}
    if args.bootstrap:
        report["macro_f1_bootstrap"] = bootstrap_difference(held, *predictions, args.bootstrap, args.seed)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("cache", "checkpoint", "baseline", "candidate"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--subset-cache", type=Path, help="select identical held-out records listed by this cache")
    parser.add_argument("--bootstrap", type=int, default=500, help="paired product replicates; zero disables")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out", type=Path, help="also write aggregate JSON to a new private report path")
    args = parser.parse_args()
    output = json.dumps(compare(args), allow_nan=False, indent=2)
    if args.out is not None:
        rows.publish(args.out, lambda target: target.write_text(output + "\n"))
    print(output, flush=True)
