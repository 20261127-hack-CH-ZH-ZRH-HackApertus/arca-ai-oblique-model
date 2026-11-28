# ARCA for Galaxus

**Team** ARCA ( Oblique Model ) · **Challenge** Six-field product image classification.

The attached [technical report](technical_report.md) and pitch deck describe ARCA. The competition classifier, its reproducible training code, test fixtures and measured aggregate results are in `src/oblique/`. Dataset construction is in `src/galaxus-dataset/`. All required project source for the following commands is present in this repository.

## Reproduce the classifier

Install Python 3.12 and uv. Obtain the official Galaxus release through your participant account. Set `DATASET` to its **absolute private directory**, `RUNS` to an empty private directory, and `CHECKPOINT` to the authorised local Transformers snapshot of `swiss-ai/Apertus-v1.5-8B` at `3b9f74b85572c52584f53c8bc56639d4516fcc12`. Download the snapshot to private storage using the official Hugging Face client. Runtime loads the local snapshot offline. For an 8B run, use a CUDA GPU supporting BF16 and a compatible NVIDIA driver.

```sh
umask 077
cd src/oblique
uv sync --locked
uv pip install --python .venv/bin/python -r native-requirements.txt
uv run --script ../galaxus-dataset/prepare.py "$DATASET"
.venv/bin/python -B -m native.train --device cuda --method rows --arm original \
  --checkpoint "$CHECKPOINT" --dataset "$DATASET" --derived "$DATASET/derived/oblique-v1" \
  --out "$RUNS/original" --batch-size 8 --max-pixels 65536 --seed 2026
```

The fitter scores the frozen and fitted model on the same untouched products. Repeat with `--arm augmented` and a new `--out` to compare mirrors. Add `--max-fit 384 --max-holdout 160` to both commands to exercise the bounded pilot size. Aggregate receipts describe each run's actual rows, hyperparameters, timing, holdout identity and adapter digest. For reproduction of a selected run, use its settings and check the holdout digest. The dataset builder writes private training views and manifests under `derived/oblique-v1/` and an aggregate `reports/dataset-comparison.json`.

## Reproduce the selected 3,072-original ridge adapter

The native ridge experiment fits the same 41 answer-token rows from frozen Apertus states. It chooses the penalty and class balancing on a product-grouped validation split inside the fitting population, then refits on all 3,072 fitting originals. The fit receipt reports 512 held-out originals. To reproduce that adapter from `src/oblique/`, create new private output paths under `RUNS`. The cache contains training rows and model states and belongs in private storage.

```sh
PYTHONPATH="$PWD" OBLIQUE_STATE_CACHE="$RUNS/selected-states" .venv/bin/python -B experiments/contender/cache_train.py \
  --device cuda --method rows --arm original --checkpoint "$CHECKPOINT" --dataset "$DATASET" \
  --derived "$DATASET/derived/oblique-v1" --out "$RUNS/selected-reference" \
  --max-fit 3072 --max-holdout 512 --batch-size 8 --max-pixels 65536 --seed 2026
PYTHONPATH="$PWD" .venv/bin/python -B experiments/contender/run.py \
  --cache "$RUNS/selected-states" --checkpoint "$CHECKPOINT" --out "$RUNS/selected-ridge"
export ADAPTER="$RUNS/selected-ridge/adapter.safetensors"
```

The [3,072-original fitting receipt](src/oblique/experiments/contender/ridge-3072.json) records the inner split, selected penalty (0.3), class-weight exponent (0.5), six per-field scores and adapter SHA-256 `cc275db4de69a82ac9df460c6ce6ae96eaba4e4d337f051c13a681e67fbe8e57`. The competition submission using that adapter scored **0.68568 on Kaggle public dev**. Check a published adapter before inference.

```sh
printf '%s  %s\n' cc275db4de69a82ac9df460c6ce6ae96eaba4e4d337f051c13a681e67fbe8e57 "$ADAPTER" | sha256sum --check
```

### Compare training size and mirror augmentation

For the 384-original baseline, repeat the two selected-adapter commands above with fresh output and cache directories and the flags `--max-fit 384 --max-holdout 160`. Set `PILOT_ADAPTER` to its fitted `adapter.safetensors`. Generate a common cache for all 2,382 held-out originals with the same native checkpoint and image budget, keeping private records and states inside `RUNS`.

```sh
export PYTHONPATH="$PWD"
OBLIQUE_STATE_CACHE="$RUNS/full-holdout" .venv/bin/python -B experiments/contender/cache_train.py \
  --device cuda --method rows --arm original --checkpoint "$CHECKPOINT" --dataset "$DATASET" \
  --derived "$DATASET/derived/oblique-v1" --out "$RUNS/full-holdout-reference" \
  --max-fit 3072 --max-holdout 2382 --batch-size 8 --max-pixels 65536 --seed 2026
.venv/bin/python -B experiments/contender/compare.py --cache "$RUNS/full-holdout" \
  --checkpoint "$CHECKPOINT" --baseline "$PILOT_ADAPTER" --candidate "$ADAPTER" \
  --bootstrap 1000 --seed 2026 --out "$RUNS/size-comparison.json"
.venv/bin/python -B experiments/contender/augment_cache.py capture --dataset "$DATASET" \
  --derived "$DATASET/derived/oblique-v1" --checkpoint "$CHECKPOINT" --out "$RUNS/mirror-states"
.venv/bin/python -B experiments/contender/augment_cache.py merge --original "$RUNS/selected-states" \
  --mirrors "$RUNS/mirror-states" --allow-subset --out "$RUNS/augmented-states"
.venv/bin/python -B experiments/contender/run.py --cache "$RUNS/augmented-states" \
  --checkpoint "$CHECKPOINT" --out "$RUNS/augmented-ridge"
.venv/bin/python -B experiments/contender/compare.py --cache "$RUNS/full-holdout" \
  --checkpoint "$CHECKPOINT" --baseline "$ADAPTER" --candidate "$RUNS/augmented-ridge/adapter.safetensors" \
  --bootstrap 1000 --seed 2026 --out "$RUNS/mirror-comparison.json"
```

The merged fitting set contains 3,072 originals and 140 eligible mirrors. The [training-size](src/oblique/experiments/contender/ridge-384-vs-3072.json) and [augmentation](src/oblique/experiments/contender/ridge-3072-flip-comparison.json) comparisons describe the product-grouped holdout and paired bootstrap.

## Classify dev and final

Run this from `src/oblique` after fitting. The organiser supplies the final manifest and decryption instructions. Set `FINAL_MANIFEST` to the path of the authorised final manifest. Keep each split's official image directory beside its manifest, with the image paths the organiser supplies. Use the selected adapter for both inferences.

```sh
.venv/bin/python -B native_batch.py predict --split dev --manifest "$DATASET/dev.csv" \
  --checkpoint "$CHECKPOINT" --adapter "$ADAPTER" --out "$RUNS/dev.csv"
.venv/bin/python -B native_batch.py predict --split final --manifest "$FINAL_MANIFEST" \
  --checkpoint "$CHECKPOINT" --adapter "$ADAPTER" --out "$RUNS/final.csv"
.venv/bin/python -B native_batch.py assemble --sample "$DATASET/sample_submission.csv" \
  --dev-predictions "$RUNS/dev.csv" --final-predictions "$RUNS/final.csv" --output "$RUNS/submission.csv"
```

## Optional endpoint

To use a self-hosted OpenAI-compatible Apertus service, set the organiser variables `LLM_NAME` (the official Apertus identifier), `LLM_BASE_URL` (the service's private TLS origin ending in `/v1`), and `LLM_API_KEY`. Set a separate random `OBLIQUE_API_KEY` of at least 16 characters to authenticate callers. From `src/oblique`, launch the Oblique gateway using the variables below. The native competition path above uses the fitted adapter directly.

```sh
export APERTUS_MODEL="$LLM_NAME" APERTUS_BASE_URL="$LLM_BASE_URL" APERTUS_API_KEY="$LLM_API_KEY"
.venv/bin/uvicorn app:app --host 127.0.0.1 --port 8080 --no-access-log
```

Use `POST /v1/classify` with a bearer Oblique credential and JSON containing a base64-encoded image under `image_base64`. The response includes the six labels and an image digest. For tests without weights, run `.venv/bin/python -B -m unittest test_batch test_service test_training test_native_batch native.test_data native.test_named_checkpoint native.test_progress`.

To exercise training and prediction on a tiny, randomly initialised CPU model, stage the public processor `swiss-ai/tiny-processor-apertus1p5` at revision `d47e9654542de60bee98915d7be2bece43c76c1e`. Set `TINY_PROCESSOR` to this directory and `TEST_WORK` to an existing, empty private scratch directory. Install the pinned native requirements above, then run both fixture suites.

```sh
HF_HUB_OFFLINE=1 .venv/bin/python -B test_native.py --processor "$TINY_PROCESSOR" --work-dir "$TEST_WORK"
HF_HUB_OFFLINE=1 .venv/bin/python -B test_native_batch.py --processor "$TINY_PROCESSOR" --work-dir "$TEST_WORK"
```

## Provenance and hand-in

The [release manifest](entry-manifest.json) lists the exact source commits and the SHA-256 of each file. The report adapts the Hack Apertus Zürich technical-report template from the organiser's revision `69fee9ad161fadb6a274c00c1791c31d2bce293d`, credited at the end of the report under CC BY 4.0. The organiser's source template includes its [Apache License, Version 2.0](docs/template-LICENSE.txt). The team approved public release of the competition source and the selected adapter. Kaggle data access and the authorised base checkpoint have separate terms.

The archive overlays the organiser's pinned repository. Create the public challenge entry using the organiser's **Use this template** action, then apply the reviewed files. The technical report records the competition and publication receipts available at hand-in.
