# ARCA Oblique

Oblique classifies one Galaxus catalogue photo into six dimensions with native Apertus v1.5. It can run the model in-process using its converted Transformers checkpoint, or call a private, vision-capable Apertus endpoint. A separate, optional six-head visual probe supplies supporting evidence for the HTTP endpoint.

## Setup

Use Python 3.12 or 3.13, uv, and Gitleaks. In this checkout run:

```sh
git config core.hooksPath .githooks
uv sync --locked
cp -n .env.example .env
```

Populate the two distinct private credentials or use their `_FILE` variables. The service rejects example credentials. The private URL includes `/v1`. Configure a private network or TLS for communicating with it. Start the HTTP gateway from its own repository:

```sh
uv run uvicorn app:app --env-file .env --host 127.0.0.1 --port 8080 --no-access-log
```

For deployment, build this repository's standalone Dockerfile with the default `gateway` target. The `native-runtime` target also installs GPU runtime requirements. Local container commands accept an env file with administrator-supplied configuration:

```sh
container build -t arca-oblique:dev .
container run --name arca-oblique --env-file .env -p 127.0.0.1:8080:8080 arca-oblique:dev
docker compose --env-file .env.example config --quiet
docker compose --profile verify run --rm scan
```

The service exposes `GET /healthz` for liveness, `GET /readyz` for model availability and `POST /v1/classify` with a bearer credential. Submit a JSON object containing `image_base64` and optionally `metadata` with `product_title`, `product_type`, `brand`, `category`, and `subcategory`. Responses contain `model`, `labels` (all six dimensions), and measured stage durations under `trace`, a unique `trace_id` for this call, and the SHA-256 of the supplied file bytes in `image_sha256`. Native mode supplies each field’s conditional probabilities in `heads` and the verified Hugging Face checkpoint commit in `model_revision`. A fitted native model also returns `adapter_sha256`, the SHA-256 of the adapter bytes merged at startup. HTTP mode can supply up to three ranked helper candidates per field under `helper_evidence`. The ranking scores are linear model outputs. An unavailable upstream model, wrong model identifier or invalid output fails the request.

## Fit and evaluate

Stage the competition release and the derived release in private storage. Use environment variables `DATASET` and `RUNS` for the release root and an existing private work directory. Use a new directory name for every run.

```sh
umask 077
uv run train.py --dataset "$DATASET" --derived "$DATASET/derived/oblique-v1" \
  --out "$RUNS/helper" --max-fit 384 --max-holdout 160 --device cpu
```

The output contains `original.npz`, `probe.npz`, and `report.json`. Configure `OBLIQUE_PROBE` to the augmented probe file to include its rankings with the photo. Remove the sampling limits for full-release fitting. CUDA supports the matrix solve when the native dependencies are installed. Pixel processing uses the CPU. The aggregate [bounded run](evidence/visual-probe-384.json) is reproducible with the command above.

For native training, stage an authorized converted Apertus checkpoint at `CHECKPOINT`; the 8B Transformers revision is `3b9f74b85572c52584f53c8bc56639d4516fcc12` under `swiss-ai/Apertus-v1.5-8B`. The model loads local safetensors with remote code disabled.

```sh
uv pip install --python .venv/bin/python -r native-requirements.txt
for arm in original augmented; do
  .venv/bin/python -m native.train --device cuda --method rows --arm "$arm" \
    --checkpoint "$CHECKPOINT" --dataset "$DATASET" --derived "$DATASET/derived/oblique-v1" \
    --out "$RUNS/native-$arm" --batch-size 4
done
```

For authenticated training progress, mount one directory shared by the trainer and the serving process. Append `--status-file "$PROGRESS/original.json"` to the original-arm command and use a different file for concurrent arms. Set `OBLIQUE_TRAINING_STATUS_FILE` on the server to its view of the original-arm path. Poll `GET /v1/training/status` with the classification credential. Counters are local to the current stage. The endpoint returns idle until a sidecar exists, and reports the elapsed run time and last update thereafter.

Each native run saves `adapter.safetensors` and `report.json`. The `rows` method reuses image states to fit the 41 output token rows. For trainable attention projections, use `--method lora --rank 8 --layers 4`. Preserve the same data and holdout limits when comparing methods. To serve a fitted model, set `OBLIQUE_CHECKPOINT` to its base checkpoint, `OBLIQUE_ADAPTER` to its adapter, and `OBLIQUE_DEVICE` to the training-compatible device. Leaving the adapter empty runs the frozen model. Keep `OBLIQUE_PROBE` empty for this mode since its token protocol uses a fixed prompt. Private checkpoints, weights, images and row-level outputs are stored outside Git.

The [original native pilot](evidence/native-pilot-384/original.json) and [augmented native pilot](evidence/native-pilot-384/augmented.json) used the converted 8B checkpoint, batch size 8, 65,536 pixels, seed 2026 and 40 output-row fitting epochs. Both evaluated exactly 160 held-out images from 152 products (743 eligible cells). Frozen macro F1 was 0.118006; fitting on 384 originals yielded 0.361791 and including 17 mirrors yielded 0.360256. The [review dashboard report](evidence/native-pilot-384/training.json) projects the original arm, the higher score on this shared pilot. Its revision is the fitted adapter SHA-256. Both raw reports record the identical holdout SHA-256 and per-head support, along with the fitted artifact identities and total runtime. The fit timing includes the merge; this pilot did not time evaluation separately.

The full 8B comparison used a product-grouped holdout of 2,382 images from 1,455 products, with 10,803 eligible field labels. Frozen mean macro F1 was 0.127019. Fitting the original 9,487 records yielded 0.327629. Adding 404 mirrored records yielded 0.328015, an increase of 0.000386. Both runs used 40 Adam epochs, seed 2026, batches of 16 and a limit of 65,536 image pixels. The recorded fitting times of 1,361.28 and 1,400.67 seconds both include a shared scheduler pause of 188.072928 seconds. [Original receipt](evidence/native-full-holdout/original.json) · [Augmented receipt](evidence/native-full-holdout/augmented.json) · [Selected dashboard report](evidence/native-full-holdout/training.json)

The dashboard uses these Adam scores for its `training_holdout` view. Classification responses identify the adapter that served each image. At 14:12:18 CET on November 28, 2026, the service switched to the ridge adapter fitted on 9,487 original images. The [serving receipt](evidence/native-full-holdout/served-ridge.json) records the synthetic GPU response and an authenticated HTTPS camera review on the Brev judge studio. After a human correction, the studio retained the original model revision, adapter hash and predictions. The official Kaggle submission scoring 0.68568 used the 3,072-record ridge adapter. [Ridge experiments](experiments/contender/README.md)

Create the dashboard summary from a matched pair of completed 8B receipts. The exporter checks the named base revision, native protocol, shared holdout and frozen scores. It selects the arm with higher fitted mean macro F1, with the original arm winning ties. The output directory must already exist.

```sh
.venv/bin/python -m native.project_report \
  --original "$RUNS/native-original/report.json" --augmented "$RUNS/native-augmented/report.json" \
  --model-id swiss-ai/Apertus-v1.5-8B --base-revision 3b9f74b85572c52584f53c8bc56639d4516fcc12 \
  --output "$RUNS/training.json"
```

## Batch inference

Set `OBLIQUE_API_KEY` or `OBLIQUE_API_KEY_FILE`, `OBLIQUE_BASE_URL` and an existing private `RUNS` directory. The dev-only file carries the sample's final placeholders. After the official final split is available, reuse the dev predictions and classify the actual final images:

```sh
uv run batch.py --sample "$DATASET/sample_submission.csv" --dev "$DATASET/dev.csv" --dev-only \
  --endpoint "$OBLIQUE_BASE_URL" --output "$RUNS/dev-submission.csv"
uv run batch.py --sample "$DATASET/sample_submission.csv" --dev "$DATASET/dev.csv" \
  --final "$DATASET/final/final.csv" --reuse-dev "$RUNS/dev-submission.csv" \
  --endpoint "$OBLIQUE_BASE_URL" --output "$RUNS/final-submission.csv"
```

For local GPU inference, use one resident native model and batch prefills instead of issuing an HTTP request per image. Set `ADAPTER` to the matching private fitted adapter and retain the same `CHECKPOINT` used to fit it.

```sh
.venv/bin/python native_batch.py predict --split holdout --dataset "$DATASET" --derived "$DATASET/derived/oblique-v1" \
  --checkpoint "$CHECKPOINT" --adapter "$ADAPTER" --device cuda --batch-size 16 \
  --out "$RUNS/holdout.csv" --heads-out "$RUNS/holdout.jsonl"
.venv/bin/python native_batch.py predict --split dev --manifest "$DATASET/dev.csv" \
  --checkpoint "$CHECKPOINT" --adapter "$ADAPTER" --device cuda --batch-size 16 --out "$RUNS/dev.csv"
.venv/bin/python native_batch.py predict --split final --manifest "$DATASET/final/final.csv" \
  --checkpoint "$CHECKPOINT" --adapter "$ADAPTER" --device cuda --batch-size 16 --out "$RUNS/final.csv"
.venv/bin/python native_batch.py assemble --sample "$DATASET/sample_submission.csv" \
  --dev-predictions "$RUNS/dev.csv" --final-predictions "$RUNS/final.csv" --output "$RUNS/submission.csv"
```

The optional JSONL contains each image ID, its six labels, and per-field conditional class probabilities for the review policy. Use `assemble --dev-only` in place of `--final-predictions` to fill reserved final rows with the organizer's placeholders. The prediction receipt times model loading, classification and publication. Use `--model-id swiss-ai/Apertus-v1.5-70B` with the official 70B checkpoint. Both native serving and batch inference verify the named checkpoint's configuration, tokenizer and weight shards before loading it.

The [Brev batch timing](evidence/native-pilot-384/throughput.json) records 160 held-out images on one NVIDIA B200, using the original pilot adapter at 65,536 pixels and a batch size of 16. Loading the model, classifying the images and publishing the six labels and their conditional probabilities took 36.615 seconds, or 4.370 images per second. The timer starts after the split manifest is read.

## Verification

```sh
uv run python -m unittest test_service test_batch test_training native.test_data
uv run python -m native.train --help
```

Run `test_native.py --help` with native dependencies installed for the small offline model test. It accepts the staged official tiny processor and an existing private workspace. Generated fixture weights are for checking serialization, masking and inference parity.
