"""Fit a native answer-row adapter on cached development-train states and score held-out products."""

import argparse
import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import torch
from safetensors import safe_open
from torch.nn.functional import linear

from native import data, protocol, rows
from fit_head import select_ridge_head


def load_cache(directory, split):
    raw = (directory / (split + ".json")).read_bytes()
    records = json.loads(raw)
    with safe_open(directory / (split + ".safetensors"), framework="pt") as source:
        meta = source.metadata()
        states, ids, base = (source.get_tensor(k) for k in ("states", "token_ids", "base"))
    if (hashlib.sha256(raw).hexdigest() != meta["manifest_sha256"] or len(records) != len(states)
            or rows.protocol_fingerprint(ids) != meta["protocol"]):
        raise ValueError("feature cache does not match the verified split or protocol")
    return records, states, ids, base, int(meta["max_pixels"])


def run(args, *, selector=select_ridge_head, method="native_apertus_class_weighted_ridge"):
    start = perf_counter()
    fit, features, ids, base, pixels = load_cache(args.cache, "fit")
    delta, selection = selector(features, fit, base)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        staging = Path(tmp) / "completed"
        staging.mkdir(mode=0o700)
        adapter = staging / "adapter.safetensors"
        rows.save_adapter(adapter, delta.cpu(), ids, args.checkpoint, pixels)
        frozen_at = datetime.now(timezone.utc).isoformat()
        held, states, val_ids, val_base, val_pixels = load_cache(args.cache, "holdout")
        if not torch.equal(ids, val_ids) or not torch.equal(base, val_base) or pixels != val_pixels:
            raise ValueError("fit and held-out states come from different native protocols or weights")
        if {r["product_id"] for r in held} & {r["product_id"] for r in fit}:
            raise ValueError("product leaked from training into validation")
        with safe_open(adapter, framework="pt") as artifact:
            merged = (base.float() + artifact.get_tensor("delta")).to(base.dtype)
            checkpoint_sha = artifact.metadata()["checkpoint"]
        def score(weight):
            logits = linear(states.to(weight.dtype), weight)
            return data.evaluate(held, protocol.predictions_from_logits(logits))
        report = {
            "method": method, "max_pixels": pixels,
            "checkpoint_sha256": checkpoint_sha, "protocol_sha256": rows.protocol_fingerprint(ids),
            "adapter_sha256": hashlib.sha256(adapter.read_bytes()).hexdigest(), "frozen_at_utc": frozen_at,
            "fit_images": len(fit), "holdout_images": len(held),
            "holdout_products": len({r["product_id"] for r in held}),
            "holdout_ids_sha256": hashlib.sha256("\n".join(sorted(r["image_id"] for r in held)).encode()).hexdigest(),
            "selection": selection, "frozen": score(base), "fitted": score(merged),
            "elapsed_seconds": perf_counter() - start,
        }
        (staging / "report.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
        if os.path.lexists(args.out):
            raise FileExistsError(args.out)
        staging.rename(args.out)
        print(json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("cache", "checkpoint", "out"):
        parser.add_argument("--" + flag, type=Path, required=True)
    run(parser.parse_args())
