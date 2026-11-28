"""Refit the locked native ridge on all labelled training photos and audit a second validation fold."""

import argparse
import hashlib
import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import torch

from compare import checkpoint_rows
from contract import CLASSES
from fit_head import _grouped_indices, fit_ridge_head
from native import data, protocol, rows
from run import load_cache


LOCKED = {"ridge": 0.3, "balance": 0.5, "logit_scale": 12.0}
ROTATION = "refit-originals-rotation-2/"


def id_hash(records):
    return hashlib.sha256("\n".join(sorted(r["image_id"] for r in records)).encode()).hexdigest()


def validate(records, held):
    for r in records:
        fold = int.from_bytes(hashlib.sha256(r["product_id"].encode()).digest(), "big") % 5
        if ((fold == 0) != held or not r["product_id"] or r["transform"] != "identity"
                or r["image_id"] != r["parent_image_id"] or not r["image_sha256"]
                or r["weights"] != dict.fromkeys(r["targets"], 1.0)
                or any(k not in CLASSES or v not in CLASSES[k] for k, v in r["targets"].items())):
            raise ValueError("expected verified, human-labelled original training records in the canonical split")


def rotation(records):
    # A new salted product order gives a second fold, while the existing splitter joins all duplicate products.
    salted = [{**r, "product_id": ROTATION + r["product_id"]} for r in records]
    fit, held = _grouped_indices(salted, None, None)
    if len(set(fit) | set(held)) != len(records) or len(fit) + len(held) != len(records):
        raise ValueError("rotated fold does not partition all training photos")
    for key in ("product_id", "image_id", "image_sha256"):
        if {records[i][key] for i in fit} & {records[i][key] for i in held}:
            raise ValueError("rotated validation shares a product or image with fitting")
    return fit, held


def refit(args):
    start = perf_counter()
    original, x, ids, base, px = load_cache(args.cache, "fit")
    held, hx, h_ids, h_base, h_px = load_cache(args.cache, "holdout")
    validate(original, False)
    validate(held, True)
    params = json.loads(args.selection_report.read_text())
    winner = params["selection"]["winner"]
    if (params["fit_images"] != len(original) or params["holdout_ids_sha256"] != id_hash(held)
            or any(winner[k] != LOCKED[k] for k in ("ridge", "balance"))
            or params["checkpoint_sha256"] != rows.checkpoint_fingerprint(args.checkpoint)
            or not torch.equal(base, checkpoint_rows(args.checkpoint, ids))):
        raise ValueError("locked settings or verified frozen checkpoint disagree with the selected original run")
    if (not torch.equal(ids, h_ids) or not torch.equal(base, h_base) or px != h_px
            or len(original) != 9487 or len(held) != 2382 or x.dtype != torch.bfloat16 or hx.dtype != x.dtype):
        raise ValueError("required the complete, compatible 9487+2382 original training cache")
    records, states = original + held, torch.cat([x, hx])
    if len({r["image_id"] for r in records}) != len(records):
        raise ValueError("all-training rows contain duplicate image IDs")
    fit_idx, held_idx = rotation(records)
    second_fit, second_held = [records[i] for i in fit_idx], [records[i] for i in held_idx]
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        work = Path(tmp) / "completed"
        work.mkdir(mode=0o700)
        delta = fit_ridge_head(states, records, base, **LOCKED)
        output = work / "adapter.safetensors"
        rows.save_adapter(output, delta.cpu(), ids, args.checkpoint, px)
        frozen_at = datetime.now(timezone.utc).isoformat()
        # The entirely separate model below never receives the new validation photos during fitting.
        fold_delta = fit_ridge_head(states[fit_idx], second_fit, base, **LOCKED)
        weight = (base.float() + fold_delta).to(base.dtype)
        decisions = protocol.predictions_from_logits(states[held_idx] @ weight.T)
        report = {
            "method": "native_apertus_locked_all_training_ridge", "settings": LOCKED,
            "checkpoint_sha256": params["checkpoint_sha256"], "protocol_sha256": rows.protocol_fingerprint(ids),
            "max_pixels": px, "adapter_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
            "adapter_bytes": output.stat().st_size, "frozen_at_utc": frozen_at,
            "original_train_parts": {"fit": len(original), "former_holdout": len(held)},
            "fit_images": len(records), "fit_products": len({r["product_id"] for r in records}),
            "fit_ids_sha256": id_hash(records), "source_selection_adapter_sha256": params["adapter_sha256"],
            "production_holdout_score": None,
            "validation_rotation": {"salt": ROTATION, "fit_images": len(fit_idx), "fit_ids_sha256": id_hash(second_fit),
                                    "holdout_images": len(held_idx), "holdout_ids_sha256": id_hash(second_held),
                                    "holdout_products": len({r["product_id"] for r in second_held}),
                                    "scored_fold_model": data.evaluate(second_held, decisions)},
            "elapsed_seconds": perf_counter() - start,
        }
        (work / "report.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
        if args.out.exists():
            raise FileExistsError(args.out)
        work.rename(args.out)
        print(json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("cache", "checkpoint", "selection-report", "out"):
        parser.add_argument("--" + flag, type=Path, required=True)
    refit(parser.parse_args())
