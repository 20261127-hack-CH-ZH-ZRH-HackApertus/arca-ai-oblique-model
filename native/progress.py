"""Private aggregate progress for one native training process."""

import json
import math
import os
import tempfile
from pathlib import Path
from time import monotonic, time


PHASES = frozenset({
    "preparing_data", "loading_model", "validation_prefill", "fit_prefill", "fitting", "saving_adapter",
    "postfit_prefill", "evaluating", "publishing", "completed", "failed",
})
FIELDS = {"phase", "step", "total_steps", "elapsed_seconds", "updated_at"}


def validate_progress(value):
    if not isinstance(value, dict) or value.keys() != FIELDS:
        raise ValueError("invalid native progress fields")
    if not isinstance(value["phase"], str) or value["phase"] not in PHASES:
        raise ValueError("invalid native progress phase")
    for key in ("step", "total_steps", "updated_at"):
        if type(value[key]) is not int or not 0 <= value[key] <= 2**53 - 1:
            raise ValueError("invalid native progress counter")
    if not 0 <= value["step"] <= value["total_steps"] or value["total_steps"] < 1:
        raise ValueError("invalid native progress interval")
    if value["phase"] == "completed" and value["step"] != value["total_steps"]:
        raise ValueError("incomplete native run marked completed")
    elapsed = value["elapsed_seconds"]
    if type(elapsed) not in (int, float) or not 0 <= elapsed <= 2**53 - 1 or not math.isfinite(elapsed):
        raise ValueError("invalid native elapsed time")
    return value


def _unique(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("duplicate progress field")
        obj[key] = value
    return obj


def read_progress(path):
    with Path(path).open("rb") as source:
        data = source.read(1025)
    if len(data) > 1024:
        raise ValueError("oversized native progress record")
    try:
        return validate_progress(json.loads(data, object_pairs_hook=_unique))
    except (UnicodeDecodeError, RecursionError) as exc:
        raise ValueError("invalid native progress record") from exc


class Progress:
    def __init__(self, path):
        self.path = Path(path) if path is not None else None
        self.start = monotonic()
        self.step = 0
        self.total = 1

    def update(self, phase, step, total_steps):
        if self.path is None:
            return
        record = validate_progress({"phase": phase, "step": step, "total_steps": total_steps,
                                    "elapsed_seconds": round(monotonic() - self.start, 3), "updated_at": int(time())})
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        staged = None
        try:
            with tempfile.NamedTemporaryFile(dir=self.path.parent, mode="w", encoding="utf-8", delete=False) as temp:
                staged = Path(temp.name)
                temp.write(json.dumps(record, separators=(",", ":")) + "\n")
            os.replace(staged, self.path)
        finally:
            if staged is not None:
                staged.unlink(missing_ok=True)
        self.step, self.total = step, total_steps

    def fail(self):
        self.update("failed", self.step, self.total)
