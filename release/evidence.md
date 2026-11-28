# Galaxus evaluation evidence

Kaggle completed submission **59053937** with a **0.75073 public-dev score**. At 14:20 CET on 28 November 2026, the team verified it was the sole submission selected for final judging. It used the 672,064-byte adapter trained on 11,869 originals, SHA-256 `82a1d2f231da66ad52e128317193e0327ea070c5d169efa18764bb5f0302280e`. The submitted CSV SHA-256 was `2fa1b2c118e60c3d3e39b074fd358998f81cedaa37a0801e957e14b22d4084a7`. Kaggle had withheld the private score at that check.

The [dataset comparison](src/galaxus-dataset/reports/dataset-comparison.json) records the source splits, derived dataset and metadata control. [The visual probe report](src/oblique/evidence/visual-probe-384.json) compares a separate pixel-based control. [The original native run](src/oblique/evidence/native-pilot-384/original.json) and [the augmented native run](src/oblique/evidence/native-pilot-384/augmented.json) contain the complete pilot measurements for the 8B Apertus classifier. Each records the checkpoint, adapter, shared holdout, settings and six per-dimension scores. The [technical report](technical_report.md) places these results alongside historical controls and records the competition hand-in status.

The historical DINOv2-small experiment fitted six ridge heads on features from an immutable encoder at revision `ed25f3a31f01632728cabb09d1542f84ab7b0056`. On 2,382 unmodified holdout images from 1,455 products, the originals-only arm scored 0.572433 mean macro F1. The arm with 404 perspective mirrors scored 0.572675. A 95% paired product-bootstrap interval for the change ran from −0.001723 to +0.002279. These diagnostic scores use a larger holdout than the 160-photo native pilot.

The [native batch timing receipt](src/oblique/evidence/native-pilot-384/throughput.json) records the time for 160 holdout images on a single NVIDIA B200 GPU. It includes model loading and uses the original pilot adapter identified in the training receipt.

The [native ridge receipt](src/oblique/experiments/contender/pilot-ridge.json) records 0.637505 mean macro F1 on the same 160 photos and 743 scored cells. Its weighted F1 was 0.794238. The [3,072-original fit](src/oblique/experiments/contender/ridge-3072.json) produced adapter `cc275db4de69a82ac9df460c6ce6ae96eaba4e4d337f051c13a681e67fbe8e57`, which scored **0.68568** on Kaggle public dev.

| Training cohort | Held-out images | Eligible cells | Mean macro F1 |
|---|---:|---:|---:|
| 384 originals | 2,382 | 10,803 | 0.563917 |
| 3,072 originals | 2,382 | 10,803 | 0.688313 |
| 3,072 originals + 140 fitting-only mirrors | 2,382 | 10,803 | 0.689356 |
| 9,487 originals | 2,382 | 10,803 | 0.748167 |
| 9,487 originals + 404 fitting-only mirrors | 2,382 | 10,803 | 0.746734 |

The [paired training-size comparison](src/oblique/experiments/contender/ridge-384-vs-3072.json) used the same 1,455 held-out products. Its 95% product-bootstrap interval for the change was +0.104218 to +0.141831. The [augmented fit](src/oblique/experiments/contender/ridge-3212.json) and [paired mirror comparison](src/oblique/experiments/contender/ridge-3072-flip-comparison.json) record a +0.001043 local gain with a 95% interval from −0.001474 to +0.003496.


The [9,487-original run](src/oblique/experiments/contender/ridge-9487.json) produced adapter `a56a50a61fa866eb43fa58d5ca69a952aacc38da2a8c32b161aa4cba8b5c235f`. Kaggle submission **59053735** scored **0.74541 on public dev**. On the canonical 2,382-photo local holdout, its [paired gain over 3,072 originals](src/oblique/experiments/contender/ridge-3072-vs-9487.json) was +0.059854 mean macro F1 with a 95% product-bootstrap interval of +0.034603 to +0.076449. Adding 404 mirrors gave a [local change](src/oblique/experiments/contender/ridge-9487-flip-comparison.json) of −0.001433 (95% interval −0.004421 to +0.001612). The [per-field ridge variant](src/oblique/experiments/contender/ridge-9487-field-comparison.json) scored 0.748022 on this holdout.

The [11,869-original refit](src/oblique/experiments/contender/ridge-11869.json) includes every labelled training original, including the former canonical holdout. A separate model with the same locked settings scored 0.732727 mean macro F1 on 2,422 images from a different product-grouped fold. The refit receipt records no independent local holdout score for the all-training adapter.
