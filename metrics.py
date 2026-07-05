"""
metrics.py — multi-class Dice score.

KNOWN CAVEAT: for any class absent from both prediction and ground truth
in a given call (union == 0), this implementation scores that class a
"perfect" 1.0 rather than excluding it from the average. PASCAL VOC images
typically contain only 2-4 of the 21 classes each, so most of the 21
per-class scores in any single evaluation call are these trivial 1.0's
from absent classes — and they dominate the mean.

This explains why the notebook's headline "Test Dice: 0.9077" (computed
with `evaluate_test`, batch_size=1) looks dramatically higher than the
~0.55-0.58 Dice seen during training-time validation (batch_size=8): with
fewer classes present in a smaller batch, MORE classes are "absent" and
trivially scored 1.0, inflating the average further. It's the same metric
measuring something different depending on batch size, not a sign the
model got meaningfully better between training and test.

This doesn't mean the reported numbers are meaningless, but they shouldn't
be quoted as directly comparable to standard PASCAL VOC mIoU numbers from
other work without accounting for this. `dice_score_present_only` below
is a stricter variant that only averages over classes actually present in
the ground truth, which is more comparable to how mIoU is usually reported.
"""

import torch


def dice_score(pred, target, num_classes=21, ignore_index=255):
    """Original notebook behavior — see module docstring caveat about
    absent classes defaulting to a score of 1.0."""
    pred = torch.argmax(pred, dim=1)
    dice = []

    for cls in range(num_classes):
        pred_cls = (pred == cls)
        target_cls = (target == cls)

        valid = target != ignore_index
        pred_cls = pred_cls & valid
        target_cls = target_cls & valid

        intersection = (pred_cls & target_cls).sum().float()
        union = (pred_cls.sum() + target_cls.sum()).float()

        if union == 0:
            dice.append(torch.tensor(1.0, device=pred.device))
        else:
            dice.append((2 * intersection) / union)

    return torch.mean(torch.stack(dice))


def dice_score_present_only(pred, target, num_classes=21, ignore_index=255):
    """Stricter variant: only averages over classes actually present in the
    ground truth (skips classes with union == 0 instead of scoring them 1.0).
    More comparable to standard mIoU-style reporting."""
    pred = torch.argmax(pred, dim=1)
    dice = []

    for cls in range(num_classes):
        pred_cls = (pred == cls)
        target_cls = (target == cls)

        valid = target != ignore_index
        pred_cls = pred_cls & valid
        target_cls = target_cls & valid

        if target_cls.sum() == 0:
            continue  # class not present in ground truth — skip, don't default to 1.0

        intersection = (pred_cls & target_cls).sum().float()
        union = (pred_cls.sum() + target_cls.sum()).float()
        dice.append((2 * intersection) / union)

    if not dice:
        return torch.tensor(float("nan"))
    return torch.mean(torch.stack(dice))
