"""Run native.train while preserving the verified training splits' frozen states privately."""

import hashlib
import json
import os
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from native import rows, train
from native.protocol import answer_ids


def main():
    cache = Path(os.environ["OBLIQUE_STATE_CACHE"])
    cache.mkdir(mode=0o700, parents=True, exist_ok=False)
    if limit := os.environ.get("OBLIQUE_CUDA_LIMIT_GIB"):
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(float(limit) * 1024**3 / total)
    extract = rows.extract

    def preserve(records, dataset, model, processor, max_pixels, batch_size, progress, phase):
        states = extract(records, dataset, model, processor, max_pixels, batch_size, progress, phase)
        if phase not in {"validation_prefill", "fit_prefill"}:
            return states
        token_ids = answer_ids(processor, model.lm_head.out_features)
        base = model.lm_head.weight.index_select(0, token_ids.to(model.device)).detach().cpu()
        fields = ("image_id", "parent_image_id", "product_id", "transform", "image_sha256", "targets", "weights")
        manifest = [{k: r[k] for k in fields if k in r} for r in records]
        encoded = json.dumps(manifest, separators=(",", ":"), ensure_ascii=False).encode()
        name = "fit" if phase == "fit_prefill" else "holdout"
        rows.publish(cache / (name + ".json"), lambda p: p.write_bytes(encoded))
        metadata = {"manifest_sha256": hashlib.sha256(encoded).hexdigest(), "max_pixels": str(max_pixels),
                    "protocol": rows.protocol_fingerprint(token_ids)}
        tensors = {"states": states.contiguous(), "token_ids": token_ids, "base": base}
        rows.publish(cache / (name + ".safetensors"), lambda p: save_file(tensors, p, metadata=metadata))
        return states

    with patch.object(rows, "extract", preserve):
        train.main()


if __name__ == "__main__":
    main()
