"""Cache verified horizontal-flip states and join them to a completed native training cache."""

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from native import data, rows


FIELDS = ("image_id", "parent_image_id", "product_id", "transform", "image_sha256", "targets", "weights")


def compact(record):
    return {key: record[key] for key in FIELDS}


def encode(value):
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False).encode()


def capture(args, work):
    augmented, holdout = data.load_partitions(args.dataset, args.derived, "augmented")
    flips = [record for record in augmented if record["transform"] == "horizontal_flip"]
    if len(flips) != args.expected_flips:
        raise ValueError(f"expected {args.expected_flips} verified training flips, found {len(flips)}")
    if limit := os.environ.get("OBLIQUE_CUDA_LIMIT_GIB"):
        capacity = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(float(limit) * 1024**3 / capacity)
    model, processor, ids = rows.load_runtime(args.checkpoint, "cuda")
    base = model.lm_head.weight.index_select(0, ids.to(model.device)).detach().cpu()
    states = rows.extract(flips, args.dataset, model, processor, args.max_pixels, args.batch_size)
    # The order is exactly the native loader's. Preserve only the fields needed for a checked join.
    reference = {"fit": [compact(r) for r in augmented], "holdout": [compact(r) for r in holdout],
                 "parent_hashes": {r["image_id"]: r["parent_sha256"] for r in flips}}
    raw = encode(reference)
    (work / "reference.json").write_bytes(raw)
    metadata = {"reference_sha256": hashlib.sha256(raw).hexdigest(), "max_pixels": str(args.max_pixels),
                "protocol": rows.protocol_fingerprint(ids)}
    save_file({"states": states.contiguous(), "token_ids": ids, "base": base},
              work / "flips.safetensors", metadata=metadata)
    print(f"Captured {len(states)} native flip states from {len(augmented)} verified fit records.")


def join(reference, fit, holdout, features, flipped, allow_subset=False):
    expected = [r for r in reference["fit"] if r["transform"] == "identity"]
    original = [{**r, "weights": dict.fromkeys(r["targets"], 1.0)} for r in expected]
    selected_original = original[:len(fit)] if allow_subset else original
    selected_held = reference["holdout"][:len(holdout)] if allow_subset else reference["holdout"]
    if fit != selected_original or holdout != selected_held:
        raise ValueError("original cache differs from the verified fit/holdout release")
    if {r["product_id"] for r in fit} & {r["product_id"] for r in holdout}:
        raise ValueError("fit and holdout have a shared product")
    by_id = {r["image_id"]: i for i, r in enumerate(fit)}
    mirrors = [r for r in reference["fit"] if r["transform"] == "horizontal_flip"]
    if len(mirrors) != len(flipped) or len(features) != len(fit):
        raise ValueError("cached state counts do not match verified rows")
    flip_index = {r["image_id"]: i for i, r in enumerate(mirrors)}
    records, state_rows = [], []
    for row in reference["fit"]:
        parent = row["parent_image_id"]
        if parent not in by_id:
            if allow_subset:
                continue
            raise ValueError("missing original parent")
        if row["transform"] == "horizontal_flip":
            if reference["parent_hashes"][row["image_id"]] != fit[by_id[parent]]["image_sha256"]:
                raise ValueError("cached mirror parent checksum differs")
            state = flipped[flip_index[row["image_id"]]]
        else:
            state = features[by_id[parent]]
        records.append(row)
        state_rows.append(state)
    return records, torch.stack(state_rows)


def merge(args, work):
    from run import load_cache

    fit, features, ids, base, pixels = load_cache(args.original, "fit")
    held, _, held_ids, held_base, held_pixels = load_cache(args.original, "holdout")
    raw = (args.mirrors / "reference.json").read_bytes()
    with safe_open(args.mirrors / "flips.safetensors", framework="pt") as source:
        meta = source.metadata()
        if (meta["reference_sha256"] != hashlib.sha256(raw).hexdigest()
                or meta["protocol"] != rows.protocol_fingerprint(ids)
                or int(meta["max_pixels"]) != pixels or held_pixels != pixels
                or not torch.equal(source.get_tensor("token_ids"), ids) or not torch.equal(held_ids, ids)
                or not torch.equal(source.get_tensor("base"), base) or not torch.equal(held_base, base)):
            raise ValueError("mirror reference, protocol, pixel budget or native weights differ")
        flipped = source.get_tensor("states")
    if features.dtype != flipped.dtype or features.shape[1:] != flipped.shape[1:]:
        raise ValueError("native state widths or dtypes differ")
    records, states = join(json.loads(raw), fit, held, features, flipped, args.allow_subset)
    manifest = encode(records)
    metadata = {"manifest_sha256": hashlib.sha256(manifest).hexdigest(), "max_pixels": str(pixels),
                "protocol": rows.protocol_fingerprint(ids)}
    (work / "fit.json").write_bytes(manifest)
    save_file({"states": states, "token_ids": ids, "base": base}, work / "fit.safetensors", metadata=metadata)
    for name in ("holdout.json", "holdout.safetensors"):
        shutil.copyfile(args.original / name, work / name)
    print(f"Joined {len(fit)} originals with {len(records) - len(fit)} flips; preserved {len(held)} held rows.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    gpu = commands.add_parser("capture")
    for flag in ("dataset", "derived", "checkpoint", "out"):
        gpu.add_argument("--" + flag, type=Path, required=True)
    gpu.add_argument("--expected-flips", type=int, default=404)
    gpu.add_argument("--max-pixels", type=int, default=65536)
    gpu.add_argument("--batch-size", type=int, default=8)
    cpu = commands.add_parser("merge")
    for flag in ("original", "mirrors", "out"):
        cpu.add_argument("--" + flag, type=Path, required=True)
    cpu.add_argument("--allow-subset", action="store_true", help="allow canonical capped fit and holdout prefixes")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        work = Path(tmp) / "cache"
        work.mkdir(mode=0o700)
        (capture if args.command == "capture" else merge)(args, work)
        work.rename(args.out)


if __name__ == "__main__":
    main()
