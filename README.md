# Efficient Semantic Segmentation via Knowledge Distillation

A lightweight semantic segmentation pipeline for PASCAL VOC 2012: a FastSCNN-style **teacher** network (MobileNetV3-Large backbone) trains first, then a much smaller, channel-reduced **student** network (MobileNetV3-Small, <1M parameters) is distilled from it — trained on a combination of segmentation loss (Dice + Cross-Entropy) and a soft-label distillation loss against the frozen teacher.

> Optimized for the accuracy-per-compute tradeoff, not just raw accuracy: the final model is scored on a **Dice / GFLOPs** efficiency metric, not Dice alone.

---

## Two things worth knowing before quoting the numbers below

While reading through the pipeline I found two real issues in how the reported numbers should be interpreted — both are documented in code (`src/losses.py`, `src/metrics.py`) rather than silently fixed, so you can decide how to present them:

1. **The printed "Train Loss" values are inflated by ~5 orders of magnitude.** The knowledge-distillation loss uses `F.kl_div(..., reduction="batchmean")` directly on dense (B, C, H, W) segmentation logits. `batchmean` only divides by batch size — it has no idea these are per-pixel distributions, so it never divides by the 90,000 spatial locations in a 300×300 image. That's why Train Loss reads ~100,000–250,000 while Val Loss (computed with the unaffected segmentation loss) stays around 1.7–2.9. Training still converged fine (Val Dice rose steadily across epochs), so this isn't catastrophic, but the Train Loss numbers themselves aren't meaningfully interpretable as printed. `src/losses.py` keeps the original behavior in `distillation_loss` (for faithfulness to what was actually run) and adds a corrected `distillation_loss_fixed`.

2. **The Dice metric quietly inflates itself at small batch sizes.** `dice_score` scores any class absent from a given batch/image as a "perfect" 1.0 (via `union == 0`), rather than excluding it. PASCAL VOC images typically contain only 2–4 of the 21 classes, so most of the 21 per-class scores in any single call are these trivial 1.0's — and the effect gets stronger as batch size shrinks (fewer classes present → more trivial 1.0's). That's the likely reason the final **Test Dice (0.9077, batch_size=1)** looks so much higher than the **~0.55–0.58 Dice seen during training-time validation (batch_size=8)** — it's largely the same model, but the metric is measuring something different at each batch size. `src/metrics.py` adds `dice_score_present_only`, which only averages over classes actually present in the ground truth (more comparable to standard mIoU reporting) — worth running before treating 0.90 as the headline number anywhere formal.

Neither of these invalidates the project — the distillation approach clearly works (student tracks teacher's Val Dice trajectory closely while running at a fraction of the compute) — but both are the kind of thing a reviewer would probe, so better to have already answered them.

## Architecture

```
                     Frozen Teacher (MobileNetV3-Large, ~96-ch decoder)
                              │  soft logits
                              ▼
Input (300×300×3) ──► Student Encoder (MobileNetV3-Small)
                              │
                    ┌─────────┴─────────┐
                    │ Edge / Low / Mid / High feature maps │
                    └─────────┬─────────┘
                    Projections (6 / 12 / 40 channels — all reduced vs. teacher)
                              │
                 Fusion → Low+Edge merge → Refinement (depthwise-separable)
                              │
                       Classifier (1×1 conv, 21 classes)
                              │
                    Bilinear upsample to input size
                              │
                     Loss = (Dice + CE) + 0.5 × KD_loss(vs. teacher)
```

The student removes one upsampling/fusion stage relative to the teacher (merging low-level and edge features in a single step) as an additional compute-saving change on top of the narrower channels.

## Results

| Model   | Backbone            | Params  | GFLOPs (300×300) | Val Dice (train-time, batch=8) |
|---------|----------------------|:-------:|:-----------------:|:-------------------------------:|
| Teacher | MobileNetV3-Large    | —       | —                  | 0.580 (frozen checkpoint)       |
| Student | MobileNetV3-Small    | 958.8k  | 0.1187             | ~0.58 (tracking teacher)        |

Final efficiency score on the held-out augmented test sample: **Dice 0.8998 / GFLOPs 0.1187 → Score (Dice/GFLOPs) = 7.58**. (See the metric caveat above before treating the 0.90 Dice figure as directly comparable to other VOC segmentation results.)

## Project structure

```
.
├── README.md
├── requirements.txt
├── LICENSE
├── notebooks/
│   └── efficient_segmentation_kd.ipynb   # original end-to-end Colab notebook
├── src/
│   ├── seed.py           # reproducibility
│   ├── dataset.py        # VOCDataset, 12-technique augmentation pipeline
│   ├── losses.py         # Dice+CE loss, KD loss (bug documented + fixed variant)
│   ├── metrics.py        # Dice score (caveat documented + stricter variant)
│   ├── train.py          # teacher training loop, student KD training loop
│   ├── inference.py      # mask saving, dataset-level evaluation
│   ├── efficiency.py     # FLOPs counting, Dice/GFLOPs scoring
│   └── models/
│       ├── teacher.py    # FastSCNNSegmentation (MobileNetV3-Large)
│       └── student.py    # StudentFastSCNN (MobileNetV3-Small, channel-reduced)
└── results/
    └── (predicted masks, sample visualizations land here)
```

## Setup

```bash
pip install -r requirements.txt
```

Dataset: [PASCAL VOC 2012](http://host.robots.ox.ac.uk/pascal/VOC/voc2012/VOCtrainval_11-May-2012.tar) segmentation split. Expects the standard `VOCdevkit/VOC2012/{JPEGImages, SegmentationClass, ImageSets/Segmentation}` layout.

## Usage

```python
import torch
from src.seed import set_seed
from src.dataset import VOCDataset, load_image_ids, get_train_transforms, get_val_transforms
from src.losses import DiceCrossEntropyLoss
from src.models import FastSCNNSegmentation, StudentFastSCNN
from src.train import train_teacher, freeze_model, train_student

set_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
criterion = DiceCrossEntropyLoss(num_classes=21)

# ... build train_loader / val_loader from VOCDataset ...

teacher = FastSCNNSegmentation(num_classes=21).to(device)
teacher, _ = train_teacher(teacher, train_loader, val_loader, criterion, device, epochs=50)
teacher = freeze_model(teacher)

student = StudentFastSCNN(num_classes=21).to(device)
optimizer = torch.optim.Adam(student.parameters(), lr=1e-4)
student, history = train_student(student, teacher, train_loader, val_loader, criterion, device, epochs=50)
```

Efficiency scoring:

```python
from src.efficiency import compute_flops, efficiency_score
from src.inference import evaluate_dataset

gflops, params = compute_flops(student)
dice = evaluate_dataset(student, test_loader, device)
print(efficiency_score(dice, gflops))
```

## Tech stack

PyTorch · timm (MobileNetV3 backbones) · Albumentations (12-technique augmentation pipeline) · ptflops (FLOPs counting) · OpenCV · PASCAL VOC 2012

## Future work

- [ ] Re-report final numbers using `dice_score_present_only` (or standard mIoU) for direct comparability with published VOC segmentation results
- [ ] Fix the KD loss normalization (`distillation_loss_fixed`) and re-run — likely won't change final Dice much given Val Dice already tracked well, but makes the training loss curve actually diagnostic
- [ ] Try a lower/annealed KD temperature or KD weight sweep now that the loss scale is corrected
- [ ] Add per-class IoU breakdown to identify which of the 21 classes the student loses the most ground on relative to the teacher

## Author

Aditi — M.Sc.-M.Tech. Data and Computational Science, IIT Jodhpur
