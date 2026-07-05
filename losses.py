"""
losses.py — segmentation loss (Dice + Cross-Entropy) and the
knowledge-distillation loss used to train the student from the frozen
teacher's soft outputs.

KNOWN BUG (see `distillation_loss` below): the original notebook computes
KD loss with `F.kl_div(..., reduction="batchmean")` directly on the dense
(B, C, H, W) segmentation logits. `batchmean` divides the summed KL
divergence by the batch size ONLY — it does not know these are per-pixel
distributions, so it does not divide by the number of spatial locations
(H*W = 90,000 at 300x300). This inflates the loss by roughly 5 orders of
magnitude, which is why the notebook's printed "Train Loss" jumps to
~100,000-250,000 while "Val Loss" (computed with the unaffected
`DiceCrossEntropyLoss`) stays in the normal ~1.7-2.9 range. Training still
converged (Val Dice rose steadily), so this wasn't catastrophic, but the
printed Train Loss numbers are not meaningfully interpretable as-is.
`distillation_loss` below keeps the ORIGINAL (buggy) behavior for
faithfulness to what was actually run; `distillation_loss_fixed` shows the
corrected version (average over pixels too, not just batch).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    def __init__(self, num_classes, ignore_index=255):
        super().__init__()
        self.num_classes = num_classes
        self.ignore_index = ignore_index

    def forward(self, logits, targets):
        probs = torch.softmax(logits, dim=1)
        valid_mask = (targets != self.ignore_index).float()

        dice_loss = 0
        smooth = 1e-5

        for c in range(self.num_classes):
            pred = probs[:, c, :, :]
            gt = (targets == c).float()

            pred = pred * valid_mask
            gt = gt * valid_mask

            intersection = (pred * gt).sum()
            union = pred.sum() + gt.sum()

            dice = (2 * intersection + smooth) / (union + smooth)
            dice_loss += 1 - dice

        return dice_loss / self.num_classes


class DiceCrossEntropyLoss(nn.Module):
    def __init__(self, num_classes, ignore_index=255):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(ignore_index=ignore_index)
        self.dice = DiceLoss(num_classes, ignore_index)

    def forward(self, logits, targets):
        return self.ce(logits, targets) + self.dice(logits, targets)


def distillation_loss(student_logits, teacher_logits, temperature=4):
    """Original notebook behavior. See module docstring: `batchmean` here
    does not normalize by spatial size for dense (B,C,H,W) predictions,
    so this loss is inflated by roughly H*W relative to a per-pixel mean."""
    student_log_probs = F.log_softmax(student_logits / temperature, dim=1)
    teacher_probs = F.softmax(teacher_logits / temperature, dim=1)

    loss = F.kl_div(student_log_probs, teacher_probs, reduction="batchmean")
    return loss * (temperature ** 2)


def distillation_loss_fixed(student_logits, teacher_logits, temperature=4):
    """Corrected version: averages over pixels as well as batch, so the KD
    term is on the same numeric scale as the segmentation loss it's added to."""
    student_log_probs = F.log_softmax(student_logits / temperature, dim=1)
    teacher_probs = F.softmax(teacher_logits / temperature, dim=1)

    loss = F.kl_div(student_log_probs, teacher_probs, reduction="none")
    loss = loss.sum(dim=1).mean()  # sum over classes, mean over batch*H*W
    return loss * (temperature ** 2)
