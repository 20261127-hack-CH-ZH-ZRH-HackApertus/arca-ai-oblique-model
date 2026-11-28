"""Project a matched pair of native holdout receipts into the catalogue's training summary."""

import argparse
from contextlib import contextmanager, ExitStack
import json
import math
import os
from pathlib import Path
import re
import secrets
import stat

from contract import CLASSES
from .named_checkpoint import SNAPSHOTS


# Composite digests come from a measured native run against this official conversion.
# A snapshot with known Git objects still needs its own measured protocol and composite.
MEASURED = {
    "swiss-ai/Apertus-v1.5-8B": (
        "3b9f74b85572c52584f53c8bc56639d4516fcc12",
        "9ce6bcb0adfd339f347b01414d8a55a4a7d22da4518805299871dd6017df7674",
        "1ca94fd68b73f074050085553c3f3bf0a163e1e6143213801980c0505545d084",
    ),
}
SHA256 = re.compile("[0-9a-f]{64}")
MAX_RECEIPT_BYTES = 128 * 1024


def require(condition, message):
    if not condition:
        raise ValueError(message)


def integer(value, minimum=1):
    require(type(value) is int and minimum <= value <= 2**63 - 1, "invalid count in native receipt")
    return value


def number(value, lower=0, upper=1):
    require(type(value) in {int, float} and lower <= value <= upper and math.isfinite(value),
            "invalid numeric value in native receipt")
    return value


def sha(value):
    require(isinstance(value, str) and SHA256.fullmatch(value), "invalid SHA-256 fingerprint")


def metrics(block, images):
    heads = block["by_dimension"]
    require(set(heads) == set(CLASSES), "native results require precisely six dimensions")
    supports = {}
    macro = []
    weighted = []
    for field in CLASSES:
        head = heads[field]
        support = integer(head["support"])
        require(support <= images, "scored images exceed holdout size")
        supports[field] = support
        macro.append(number(head["macro_f1"]))
        weighted.append(number(head["weighted_f1"]) * support)
    total = sum(supports.values())
    require(total == integer(block["scored_cells"]), "scored cell count differs from head supports")
    for key, expected in (("macro_f1", math.fsum(macro) / len(macro)),
                          ("weighted_f1", math.fsum(weighted) / total)):
        require(math.isclose(number(block[key]), expected, abs_tol=1e-12, rel_tol=1e-12),
                f"{key} disagrees with per-dimension metrics")
    return supports


def validate(report, arm, checkpoint, protocol):
    require(type(report["schema_version"]) is int and report["schema_version"] == 1
            and report["kind"] == "native_apertus_holdout", "expected native holdout receipt v1")
    settings, split = report["settings"], report["split"]
    require(report["arm"] == settings["arm"] == arm, "input arm differs from its assigned position")
    require(report["checkpoint_sha256"] == checkpoint and report["protocol_sha256"] == protocol,
            "native receipt does not match the pinned checkpoint and protocol")
    sha(report["adapter_sha256"])
    sha(split["holdout_ids_sha256"])
    require(split["method"] == "sha256(product_id)%5", "unexpected holdout split")
    images = integer(split["holdout_images"])
    require(integer(split["holdout_products"]) <= images, "holdout product count exceeds images")
    integer(split["fitting_records"])
    integer(report["trained_parameters"])
    integer(report["adapter_bytes"])
    require(settings["method"] in {"rows", "lora"} and settings["device"] in {"cpu", "cuda", "mps"},
            "unrecognized native training method or device")
    for count in ("max_pixels", "batch_size", "epochs", "rank", "layers", "accumulate"):
        integer(settings[count])
    integer(settings["seed"], minimum=0)
    for count in ("max_fit", "max_holdout"):
        if settings[count] is not None:
            integer(settings[count])
    for name in ("alpha", "learning_rate", "l2"):
        value = number(settings[name], upper=1e15)
        require(name == "l2" or value > 0, "learning rate and adapter scale must be positive")
    if settings["device"] == "cuda":
        integer(report["peak_cuda_bytes"])
    else:
        require(report["peak_cuda_bytes"] is None, "CUDA memory recorded for a non-CUDA run")
    timings = report["elapsed_seconds"]
    fit_time = number(timings["fit_and_merge"], upper=1e15)
    require(0 < fit_time <= number(timings["total"], upper=1e15), "invalid elapsed training times")
    require(metrics(report["frozen"], images) == metrics(report["fitted"], images),
            "frozen and fitted scores cover different labels")


def paired_summary(original, augmented, model_id, base_revision):
    identity = MEASURED.get(model_id)
    require(identity and identity[0] == base_revision == SNAPSHOTS[model_id][0],
            "no measured native identity for the specified model and base revision")
    for name, report in (("original", original), ("augmented", augmented)):
        validate(report, name, identity[1], identity[2])
    for key in ("frozen", "trained_parameters", "packages"):
        require(original[key] == augmented[key], f"paired runs disagree on {key}")
    for key, omitted in (("settings", {"arm", "status_file"}), ("split", {"fitting_records"})):
        before, after = [{k: v for k, v in r[key].items() if k not in omitted} for r in (original, augmented)]
        require(before == after, f"paired runs disagree on {key}")
    clean_records = original["split"]["fitting_records"]
    require(clean_records <= augmented["split"]["fitting_records"] <= 2 * clean_records,
            "augmented arm falls outside the original-plus-one-mirror fit budget")
    winner = max((original, augmented), key=lambda report: report["fitted"]["macro_f1"])
    fitted, split = winner["fitted"], winner["split"]
    return {
        "scope": "training_holdout", "model": model_id, "revision": winner["adapter_sha256"],
        "device": winner["settings"]["device"], "fit_images": split["fitting_records"],
        "validation_images": split["holdout_images"], "validation_products": split["holdout_products"],
        "mean_macro_f1": fitted["macro_f1"],
        "per_head_macro_f1": {field: fitted["by_dimension"][field]["macro_f1"] for field in CLASSES},
        "fit_seconds": winner["elapsed_seconds"]["fit_and_merge"], "evaluation_seconds": None,
    }


@contextmanager
def parent_fd(path):
    path = Path(path).absolute()
    require(bool(path.name) and ".." not in path.parts, "expected a file with no parent traversal")
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    directory = os.open(path.anchor, flags)
    try:
        for component in path.parent.parts[1:]:
            child = os.open(component, flags, dir_fd=directory)
            os.close(directory)
            directory = child
        yield directory, path.name
    finally:
        os.close(directory)


def distinct_keys(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), "duplicate JSON key in receipt")
    return result


def read_report(directory, name):
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
    with os.fdopen(fd, "rb") as source:
        info = os.fstat(source.fileno())
        require(stat.S_ISREG(info.st_mode) and info.st_size <= MAX_RECEIPT_BYTES, "expected a small regular receipt")
        raw = source.read(MAX_RECEIPT_BYTES + 1)
    require(len(raw) <= MAX_RECEIPT_BYTES, "oversized receipt")
    def invalid_number(token):
        raise ValueError(f"nonfinite number in receipt: {token}")
    return json.loads(raw, object_pairs_hook=distinct_keys, parse_constant=invalid_number), (info.st_dev, info.st_ino)


def inspect_output(directory, name, inputs):
    try:
        info = os.stat(name, dir_fd=directory, follow_symlinks=False)
    except FileNotFoundError:
        return
    require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and (info.st_dev, info.st_ino) not in inputs,
            "output must be a dedicated regular file distinct from both inputs")


def export(original, augmented, model_id, base_revision, output):
    with ExitStack() as stack:
        source = [read_report(*stack.enter_context(parent_fd(path))) for path in (original, augmented)]
        reports, identities = zip(*source, strict=True)
        require(identities[0] != identities[1], "original and augmented inputs refer to the same file")
        try:
            summary = paired_summary(*reports, model_id, base_revision)
        except (KeyError, TypeError, AttributeError, OverflowError) as exc:
            raise ValueError("incomplete or malformed native receipt") from exc
        directory, name = stack.enter_context(parent_fd(output))
        inspect_output(directory, name, identities)
        temporary = ".oblique-report-" + secrets.token_hex(16)
        fd = os.open(temporary, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600, dir_fd=directory)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as target:
                json.dump(summary, target, indent=2, allow_nan=False)
                target.write("\n")
                target.flush()
                os.fsync(target.fileno())
            inspect_output(directory, name, identities)
            os.replace(temporary, name, src_dir_fd=directory, dst_dir_fd=directory)
        finally:
            try:
                os.unlink(temporary, dir_fd=directory)
            except FileNotFoundError:
                pass
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "augmented", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--base-revision", required=True)
    try:
        export(**vars(parser.parse_args()))
    except (OSError, ValueError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    main()
