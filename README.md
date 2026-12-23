# SegFormer-B2 with Data Augmentation on BUS-BRA

Five-fold cross-validation implementation of SegFormer-B2 for binary breast ultrasound lesion segmentation.

## Project overview
- Dataset: BUS-BRA
- Architecture: SegFormer-B2 (MiT-B2 encoder + All-MLP decoder)
- Task: Binary segmentation (background = 0, lesion = 1)
- Input resolution: 512 x 512
- Evaluation: Five-fold cross-validation
- Metrics: Dice and IoU

## Data augmentation
- Horizontal flip, p=0.5
- Affine transformation: scale 0.9-1.1, rotation -10 to +10 degrees, p=0.7
- Random brightness and contrast, limit=0.1, p=0.5
- Geometric transforms are applied to both image and mask.
- Photometric transforms are applied only to images.
- Validation and test data are not augmented.

## Results
| Fold | Images | Global Dice | Global IoU | Mean image Dice | Mean image IoU |
|---|---:|---:|---:|---:|---:|
| 1 | 376 | 0.911823 | 0.837937 | 0.907267 | 0.836910 |
| 2 | 385 | 0.887160 | 0.797204 | 0.894081 | 0.822520 |
| 3 | 366 | 0.903813 | 0.824506 | 0.902568 | 0.832052 |
| 4 | 365 | 0.911692 | 0.837715 | 0.905034 | 0.835251 |
| 5 | 383 | 0.900083 | 0.818318 | 0.900788 | 0.831396 |
| Mean +/- SD | 1875 | 0.9029 +/- 0.0101 | 0.8231 +/- 0.0168 | 0.9020 +/- 0.0050 | 0.8316 +/- 0.0056 |

## Visualizations
- 50 augmentation examples (10 per fold).
- 50 segmentation prediction examples (10 per fold).

## Dataset
BUS-BRA: https://doi.org/10.5281/zenodo.8231412
Dataset files are not included in this repository.

## Installation
```bash
git clone https://github.com/ABHISHEK7109/SEG-FORMER_B2_WITH-AUGMENTATION.git
cd SEG-FORMER_B2_WITH-AUGMENTATION
pip install -r requirements.txt
```

## Training
```bash
python scripts/train_aug.py
```

## Evaluation
```bash
python scripts/evaluate_aug.py
```

## Inference
```bash
python scripts/inference.py --help
```

## Checkpoints
Trained checkpoints are distributed separately and are not included in this repository. Pretrained MiT-B2 weights are required.

## Limitations
- External-dataset performance has not been established.
- This is a research implementation, not a clinical diagnostic tool.

## References
- SegFormer: https://github.com/NVlabs/SegFormer
- BUS-BRA: https://doi.org/10.5281/zenodo.8231412
