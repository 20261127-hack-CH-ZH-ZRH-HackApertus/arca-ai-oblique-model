"""Verify a staged native checkpoint against the Swiss AI conversion's Git and LFS objects."""

import hashlib
from pathlib import Path


# Git tree entries of the two Swiss AI conversion revisions, including LFS pointer blob IDs.
COMMON_BLOBS = {
    "chat_template.jinja": "68e1f0d137a0ecbe8b12415d47fc48b58ea11ffb",
    "generation_config.json": "03f863248858c7a86747dec945dad7c751b66f71",
    "processor_config.json": "77de53d6b13120f761a574ad7289cb0a15588584",
    "special_tokens_map.json": "a782b2f1cdab4d0bacb2dc0f85d02c4b1e31f0bd",  # gitleaks:allow Public Swiss AI Git blob object ID.
    "tokenizer_config.json": "6d25132cef332366ba086bd97f682d3df3918812",  # gitleaks:allow Public Swiss AI Git blob object ID.
}
COMMON_LFS = {
    "model-vision_tokenizer-model.safetensors": (872649920, "87769b6a350ebb15b603538a4fa12a635f1eb0b7"),
    "model-wavtokenizer-model.safetensors": (50015164, "b23eacfde10ab4eb319a635d2871ff712d3b5379"),
    "tokenizer.json": (44028400, "694bf4f56e4b5c2b27b1f9dc98fe2cc1c092f799"),
}

SNAPSHOTS = {
    "swiss-ai/Apertus-v1.5-8B": (
        "3b9f74b85572c52584f53c8bc56639d4516fcc12",
        {
            "config.json": "fdcbe475bee4d022f73ba09586c6dc3ed99b46c2",
            "model.safetensors.index.json": "4926955360c415d5d97d17973269179278c3092f",
            **COMMON_BLOBS,
        },
        {
            "model-apertus-model-00001-of-00004.safetensors": (4026725622, "f4753676ed9b3aa2c3837276c3e3ebb4865f93cf"),
            "model-apertus-model-00002-of-00004.safetensors": (4701918018, "aaf18633520f5974c48de1f2b92504271c4103cf"),
            "model-apertus-model-00003-of-00004.safetensors": (3791726250, "f938b97351b9f21296f0ed6ec15f0f24f616ac85"),
            "model-apertus-model-00004-of-00004.safetensors": (4697854302, "cfd26689b23f3c2460baea4c66dceb3a5489fd4b"),
            **COMMON_LFS,
        },
    ),
    "swiss-ai/Apertus-v1.5-70B": (
        "d17c94bd367c1a9757eadcda634e560a5a8a77f6",
        {
            "config.json": "d0dd61984d395f6b10a9cafd26e4f1ed4892ba33",
            "model.safetensors.index.json": "99844bf6b7dfb7614f746a9a2b9712939a3b6e66",
            **COMMON_BLOBS,
        },
        {
            "model-apertus-model-00001-of-00003.safetensors": (49846174608, "bfcdfef0ee7f31e07d4b0cfbe3ba693ab406af6a"),
            "model-apertus-model-00002-of-00003.safetensors": (47144990704, "1e5a192f73508ce87cdada78020d14603672908c"),
            "model-apertus-model-00003-of-00003.safetensors": (46431689632, "2f178fec0829e72357ad0616574f7c6ac7073795"),
            **COMMON_LFS,
        },
    ),
}


def git_blob(content):
    header = f"blob {len(content)}\0".encode("ascii")
    return hashlib.sha1(header + content, usedforsecurity=False).hexdigest()


def lfs_pointer_blob(path, size):
    with path.open("rb") as source:
        checksum = hashlib.file_digest(source, "sha256").hexdigest()
    pointer = f"version https://git-lfs.github.com/spec/v1\noid sha256:{checksum}\nsize {size}\n"
    return git_blob(pointer.encode("ascii"))


def verify_checkpoint(checkpoint, model_id):
    if model_id not in SNAPSHOTS:
        raise ValueError("model ID must name a supported Swiss AI Apertus v1.5 checkpoint")
    root = Path(checkpoint).resolve(strict=True)
    revision, blobs, large_files = SNAPSHOTS[model_id]
    expected = set(blobs) | set(large_files)
    # Transformers may select a standalone model.safetensors before the sharded index,
    # or discover additional processor configuration. Only the pinned assets may be loaded.
    for entry in root.iterdir():
        if (entry.name not in expected and not entry.name.startswith(".")
                and entry.name not in {"assets", "LICENSE.txt"} and entry.suffix.lower() not in {".md", ".pdf"}):
            raise ValueError(f"unexpected checkpoint asset for {model_id}@{revision}: {entry.name}")
    for name, blob in blobs.items():
        path = root / name
        if not path.is_file() or path.stat().st_size > 1024 * 1024 or git_blob(path.read_bytes()) != blob:
            raise ValueError(f"{name} differs from {model_id}@{revision}")
    for name, (size, blob) in large_files.items():
        path = root / name
        if not path.is_file() or path.stat().st_size != size or lfs_pointer_blob(path, size) != blob:
            raise ValueError(f"{name} differs from {model_id}@{revision}")
