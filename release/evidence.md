# Galaxus evaluation evidence

The [dataset comparison](src/galaxus-dataset/reports/dataset-comparison.json) records the source splits, derived dataset and metadata control. [The visual probe report](src/oblique/evidence/visual-probe-384.json) compares a separate pixel-based control. [The original native run](src/oblique/evidence/native-pilot-384/original.json) and [the augmented native run](src/oblique/evidence/native-pilot-384/augmented.json) contain the complete pilot measurements for the 8B Apertus classifier. Each records the checkpoint, adapter, shared holdout, settings and six per-dimension scores. The [technical report](technical_report.md) places these results alongside historical controls and records the competition hand-in status.

The historical DINOv2-small experiment fitted six ridge heads on features from an immutable encoder at revision `ed25f3a31f01632728cabb09d1542f84ab7b0056`. On 2,382 unmodified holdout images from 1,455 products, the originals-only arm scored 0.572433 mean macro F1. The arm with 404 perspective mirrors scored 0.572675. A 95% paired product-bootstrap interval for the change ran from −0.001723 to +0.002279. These diagnostic scores use a larger holdout than the 160-photo native pilot.

The [native batch timing receipt](src/oblique/evidence/native-pilot-384/throughput.json) records the time for 160 holdout images on a single NVIDIA B200 GPU. It includes model loading and uses the original pilot adapter identified in the training receipt.

The [native ridge receipt](src/oblique/experiments/contender/pilot-ridge.json) records 0.637505 mean macro F1 on the same 160 photos and 743 scored cells. Its weighted F1 was 0.794238. The [selected 3,072-original fit](src/oblique/experiments/contender/ridge-3072.json) produced adapter `cc275db4de69a82ac9df460c6ce6ae96eaba4e4d337f051c13a681e67fbe8e57`, which scored **0.68568** on Kaggle public dev.

| Training cohort | Held-out images | Eligible cells | Mean macro F1 |
|---|---:|---:|---:|
| 384 originals | 2,382 | 10,803 | 0.563917 |
| 3,072 originals | 2,382 | 10,803 | 0.688313 |
| 3,072 originals + 140 fitting-only mirrors | 2,382 | 10,803 | 0.689356 |

The [paired training-size comparison](src/oblique/experiments/contender/ridge-384-vs-3072.json) used the same 1,455 held-out products. Its 95% product-bootstrap interval for the change was +0.104218 to +0.141831. The [augmented fit](src/oblique/experiments/contender/ridge-3212.json) and [paired mirror comparison](src/oblique/experiments/contender/ridge-3072-flip-comparison.json) record a +0.001043 local gain with a 95% interval from −0.001474 to +0.003496. The 3,072-original adapter was the one used for the reported Kaggle score.
