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

## Reproduce the 9,487-original ridge adapter

The 8B classifier fits 41 answer-token rows from frozen Apertus states. On a product-grouped split inside the 9,487 fitting originals, the ridge fitter selected a penalty of 0.3 and a class-weight exponent of 0.5. It refitted on all 9,487 originals. The [canonical holdout receipt](src/oblique/experiments/contender/ridge-9487.json) records **0.748167 mean macro F1** on 2,382 separate originals. Kaggle submission **59053735** scored **0.74541 on public dev**. From `src/oblique/`, create new private output directories under `RUNS`. The cache contains training rows and frozen model states and belongs in private storage.

```sh
export PYTHONPATH="$PWD"
OBLIQUE_STATE_CACHE="$RUNS/full-states" .venv/bin/python -B experiments/contender/cache_train.py \
  --device cuda --method rows --arm original --checkpoint "$CHECKPOINT" --dataset "$DATASET" \
  --derived "$DATASET/derived/oblique-v1" --out "$RUNS/full-reference" \
  --batch-size 16 --max-pixels 65536 --seed 2026
.venv/bin/python -B experiments/contender/run.py --cache "$RUNS/full-states" \
  --checkpoint "$CHECKPOINT" --out "$RUNS/full-ridge"
export ADAPTER="$RUNS/full-ridge/adapter.safetensors"
printf '%s  %s\n' a56a50a61fa866eb43fa58d5ca69a952aacc38da2a8c32b161aa4cba8b5c235f "$ADAPTER" | sha256sum --check
```

### Reproduce the earlier 3,072-original model

The [3,072-original fitting receipt](src/oblique/experiments/contender/ridge-3072.json) records the inner split, six per-field scores and adapter SHA-256 `cc275db4de69a82ac9df460c6ce6ae96eaba4e4d337f051c13a681e67fbe8e57`. That adapter scored 0.68568 on Kaggle public dev.

```sh
OBLIQUE_STATE_CACHE="$RUNS/3072-states" .venv/bin/python -B experiments/contender/cache_train.py \
  --device cuda --method rows --arm original --checkpoint "$CHECKPOINT" --dataset "$DATASET" \
  --derived "$DATASET/derived/oblique-v1" --out "$RUNS/3072-reference" \
  --max-fit 3072 --max-holdout 512 --batch-size 8 --max-pixels 65536 --seed 2026
.venv/bin/python -B experiments/contender/run.py --cache "$RUNS/3072-states" \
  --checkpoint "$CHECKPOINT" --out "$RUNS/3072-ridge"
export ADAPTER_3072="$RUNS/3072-ridge/adapter.safetensors"
```

### Compare training size and mirror augmentation

For the 384-original baseline, repeat the two 3,072-original commands with fresh directories and the flags `--max-fit 384 --max-holdout 160`. Set `PILOT_ADAPTER` to the fitted adapter path. The commands below use exactly the same 2,382 held-out originals for all comparisons. A private mirror cache contains the 404 eligible fitting-only flips.

```sh
.venv/bin/python -B experiments/contender/compare.py --cache "$RUNS/full-states" \
  --checkpoint "$CHECKPOINT" --baseline "$PILOT_ADAPTER" --candidate "$ADAPTER_3072" \
  --bootstrap 1000 --seed 2026 --out "$RUNS/size-comparison-3072.json"
.venv/bin/python -B experiments/contender/compare.py --cache "$RUNS/full-states" \
  --checkpoint "$CHECKPOINT" --baseline "$ADAPTER_3072" --candidate "$ADAPTER" \
  --bootstrap 1000 --seed 2026 --out "$RUNS/size-comparison-9487.json"
.venv/bin/python -B experiments/contender/augment_cache.py capture --dataset "$DATASET" \
  --derived "$DATASET/derived/oblique-v1" --checkpoint "$CHECKPOINT" --out "$RUNS/mirror-states"
.venv/bin/python -B experiments/contender/augment_cache.py merge --original "$RUNS/full-states" \
  --mirrors "$RUNS/mirror-states" --out "$RUNS/augmented-states"
.venv/bin/python -B experiments/contender/run.py --cache "$RUNS/augmented-states" \
  --checkpoint "$CHECKPOINT" --out "$RUNS/augmented-ridge"
.venv/bin/python -B experiments/contender/compare.py --cache "$RUNS/full-states" \
  --checkpoint "$CHECKPOINT" --baseline "$ADAPTER" --candidate "$RUNS/augmented-ridge/adapter.safetensors" \
  --bootstrap 1000 --seed 2026 --out "$RUNS/mirror-comparison.json"
```

The [full-cohort mirror comparison](src/oblique/experiments/contender/ridge-9487-flip-comparison.json) uses all 404 eligible mirrors. To reproduce the earlier [3,072-original comparison](src/oblique/experiments/contender/ridge-3072-flip-comparison.json), use `--original "$RUNS/3072-states" --allow-subset` in the merge step, new augmented output paths, and `"$ADAPTER_3072"` as the baseline. That fit includes 140 eligible mirrors.

### Refit on all 11,869 labelled originals

To reproduce the separately frozen all-training adapter, fit using the locked settings selected by the 9,487-original run. The [all-training receipt](src/oblique/experiments/contender/ridge-11869.json) records the resulting SHA-256 and a separate rotated validation run. That validation run fitted 9,447 images and held out 2,422.

```sh
.venv/bin/python -B experiments/contender/refit_all.py --cache "$RUNS/full-states" \
  --checkpoint "$CHECKPOINT" --selection-report "$RUNS/full-ridge/report.json" --out "$RUNS/all-ridge"
printf '%s  %s\n' 82a1d2f231da66ad52e128317193e0327ea070c5d169efa18764bb5f0302280e "$RUNS/all-ridge/adapter.safetensors" | sha256sum --check
```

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
