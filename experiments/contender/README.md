# Native Apertus answer-row fitting

The selected adapter uses the official Swiss AI Apertus v1.5 8B multimodal checkpoint. Each photo passes through the native image processor and the complete multimodal transformer. Six masked ridge regressions fit the 41 native answer-token rows to eligible human training labels. The model then chooses an answer by argmax over the permitted native tokens for each field.

## Measured training holdout

All arms used the same 384 original fit photos and 160 original holdout photos from 152 different holdout products. The comparison covers 743 human, relevant field labels.

| Training method | Mean macro F1 | Weighted F1 |
| --- | ---: | ---: |
| Frozen native checkpoint | 0.118006 | 0.265107 |
| Native Adam answer rows | 0.361791 | 0.664433 |
| Last four attention blocks, one LoRA epoch | 0.246769 | 0.596140 |
| Native ridge answer rows | **0.637505** | **0.794238** |

The 306/78 inner split kept product identities and duplicate images together. Selection compared two ridge strengths and two class-weight exponents. The best inner score was 0.604235 at ridge 0.03 and class-weight exponent 0.0. The final fit used all 384 training photos. The scale was 12.0 for every output token. The 160 outer holdout photos were scored after the adapter was written.

The adapter was frozen on November 28, 2026 at 13:17:52 CET. Its SHA-256 is `7b84b7ec6fb13967eb58dcf3e0f6462cfd76aebaa6ce5919148c5083781bf263`. Its [aggregate report](pilot-ridge.json) records the model, adapter and holdout hashes, inner trials, per-field scores and computation time. [Previous native Adam benchmark](../../evidence/native-pilot-384/original.json)

## Reproduce

From the model repository root with the native dependencies installed, supply the same staged official checkpoint and prepared private training release. The pilot used a private release containing 384 fit photos and 160 holdout photos, an image-area cap of 65,536 pixels, and batches of eight. The wrapper delegates to the existing native training pipeline and saves its verified, ordered representations. The cache contains competition records and belongs in private storage.

```sh
OBLIQUE_STATE_CACHE="$PRIVATE/cache" PYTHONPATH=. python experiments/contender/cache_train.py \
  --checkpoint "$CHECKPOINT" --dataset "$DATASET" --derived "$DATASET/derived/oblique-v1" \
  --arm original --method rows --max-pixels 65536 --batch-size 8 \
  --max-fit 384 --max-holdout 160 --out "$PRIVATE/adam"
PYTHONPATH=. python experiments/contender/run.py \
  --cache "$PRIVATE/cache" --checkpoint "$CHECKPOINT" --out "$PRIVATE/ridge"
python -m unittest -v experiments.contender.test_fit_head
```

Use the resulting `adapter.safetensors` with the regular native batch classifier. It loads the same checkpoint and decodes the same six sets of allowed answers.

## Full-data candidates

Using the complete verified training release, the same process with `--batch-size 16` and both sample limits omitted produced 9,487 fit states and 2,382 separately held original images. The native row fit selected ridge strength 0.3 and class-weight exponent 0.5 on training products. A comparison on the 2,382 held images scored the 3,072-photo model at 0.688313 mean macro F1 and the 9,487-photo model at 0.748167. [Paired training holdout](ridge-3072-vs-9487.json)

To fit the production candidate on all 11,869 original training photos, use the above 9,487/2,382 cache and the resulting 9,487 fit receipt. The program validates the source cohort and checkpoint, locks the ridge parameters and logit scale, then separately evaluates the same parameters on a second product-separated rotation. That rotation trained a separate model on 9,447 photos and scored 0.732727 macro F1 on 2,422 photos. The production adapter's own holdout score is recorded as null. [All-training fit and alternate validation receipt](ridge-11869.json)

```sh
PYTHONPATH=. python experiments/contender/refit_all.py \
  --cache "$PRIVATE/full-cache" --checkpoint "$CHECKPOINT" \
  --selection-report "$PRIVATE/full-ridge/report.json" --out "$PRIVATE/all-original-locked"
```
