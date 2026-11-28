"""Visual evidence from colour, layout and edges with six masked ridge regressions."""

import json
from pathlib import Path

import numpy as np
from PIL import Image

from contract import CLASSES


FORMAT = "oblique-rgb-ridge-v1"
FEATURE_COUNT = 6 * 6 * 3 + 4 * 4 * 2 + 8 * 3 + 1
VOCABULARY = json.dumps({k: list(v) for k, v in CLASSES.items()}, sort_keys=True)


def extract(image):
    width, height = image.size
    if not width or not height or width * height > 16_000_000:
        raise ValueError("expected an image with at most 16 million pixels")
    scale = 32 / max(width, height)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    rgba = image.convert("RGBA").resize(size, Image.Resampling.BOX)
    canvas = Image.new("RGBA", (32, 32), "white")
    canvas.alpha_composite(rgba, ((32 - size[0]) // 2, (32 - size[1]) // 2))
    rgb = canvas.convert("RGB")
    pixels = np.asarray(rgb, dtype=np.float64) / 255
    grid = np.asarray(rgb.resize((6, 6), Image.Resampling.BOX), dtype=np.float64) / 255
    gray = pixels @ np.array([0.299, 0.587, 0.114])
    gradients = [np.abs(np.diff(gray, axis=i, prepend=gray.take([0], axis=i)))
                 .reshape(4, 8, 4, 8).mean(axis=(1, 3)) for i in (0, 1)]
    histograms = [np.histogram(channel, bins=8, range=(0, 1))[0] / channel.size
                  for channel in pixels.transpose(2, 0, 1)]
    aspect = (width - height) / max(width, height)
    return np.concatenate([grid.ravel(), *(g.ravel() for g in gradients), *histograms, [aspect]])


def save_probe(probe, path):
    arrays = {"format": np.array(FORMAT), "vocabulary": np.array(VOCABULARY)}
    for field, (weights, active) in probe.items():
        arrays[field] = weights
        arrays[field + "_active"] = active
    np.savez_compressed(path, **arrays)


def load_probe(path):
    with np.load(Path(path), allow_pickle=False) as saved:
        if str(saved["format"]) != FORMAT or str(saved["vocabulary"]) != VOCABULARY:
            raise ValueError("incompatible visual evidence model or vocabulary")
        probe = {}
        for field, classes in CLASSES.items():
            weights = saved[field]
            active = saved[field + "_active"]
            if (weights.shape != (FEATURE_COUNT + 1, len(classes)) or not np.isfinite(weights).all()
                    or active.shape != (len(classes),) or active.dtype != np.bool_ or not active.any()):
                raise ValueError(f"invalid evidence model for {field}")
            probe[field] = (weights, active)
    return probe


def scores(probe, field, features):
    weights, active = probe[field]
    output = features @ weights[:-1] + weights[-1]
    return np.where(active, output, -np.inf)


def evidence(probe, image):
    vector = extract(image)
    ranked = {}
    for field, classes in CLASSES.items():
        values = scores(probe, field, vector)
        indices = np.argsort(-values, kind="stable")[:3]
        ranked[field] = [{"label": classes[i], "score": round(float(values[i]), 5)}
                         for i in indices if np.isfinite(values[i])]
    return ranked
