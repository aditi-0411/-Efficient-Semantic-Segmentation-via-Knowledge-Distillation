"""
train.py — training loops for both the teacher (standalone, Dice+CE) and
the student (knowledge distillation from the frozen teacher).
"""

import torch

from src.losses import distillation_loss
from src.metrics import dice_score


def validate(model, loader, criterion, device):
    model.eval()
    total_loss, total_dice = 0, 0

    with torch.no_grad():
        for images, masks in loader:
            images, masks = images.to(device), masks.to(device)
            outputs = model(images)
            loss = criterion(outputs, masks)
            dice = dice_score(outputs, masks)
            total_loss += loss.item()
            total_dice += dice.item()

    return total_loss / len(loader), total_dice / len(loader)


def train_teacher(teacher_model, train_loader, val_loader, criterion, device, epochs=50, lr=1e-4):
    optimizer = torch.optim.Adam(teacher_model.parameters(), lr=lr)
    history = []

    for epoch in range(epochs):
        teacher_model.train()
        total_loss = 0

        for images, masks in train_loader:
            images, masks = images.to(device), masks.to(device)
            optimizer.zero_grad()
            outputs = teacher_model(images)
            loss = criterion(outputs, masks)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        val_loss, val_dice = validate(teacher_model, val_loader, criterion, device)

        print(f"Teacher Epoch {epoch+1}/{epochs} | Train Loss: {avg_loss:.4f} | "
              f"Val Loss: {val_loss:.4f} | Val Dice: {val_dice:.4f}")
        history.append({"epoch": epoch + 1, "train_loss": avg_loss, "val_loss": val_loss, "val_dice": val_dice})

    return teacher_model, history


def freeze_model(model):
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model


def train_student_epoch(student_model, teacher_model, loader, optimizer, criterion, device, kd_weight=0.5):
    """One epoch of knowledge-distillation training.

    NOTE: `distillation_loss` here reproduces the original notebook's KD
    loss exactly, including its known reduction="batchmean" scaling issue
    on dense (B,C,H,W) logits (see src/losses.py docstring) — so the
    returned `total_loss` will be dominated by the KD term's inflated
    magnitude, same as the original notebook's printed Train Loss. Swap in
    `distillation_loss_fixed` from src/losses.py for a directly
    interpretable loss value.
    """
    student_model.train()
    teacher_model.eval()
    total_loss = 0

    for images, masks in loader:
        images, masks = images.to(device), masks.to(device)
        optimizer.zero_grad()

        student_outputs = student_model(images)
        with torch.no_grad():
            teacher_outputs = teacher_model(images)

        seg_loss = criterion(student_outputs, masks)
        kd_loss = distillation_loss(student_outputs, teacher_outputs)
        loss = seg_loss + kd_weight * kd_loss

        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(loader)


def train_student(student_model, teacher_model, train_loader, val_loader, criterion, device,
                   epochs=50, lr=1e-4, kd_weight=0.5):
    optimizer = torch.optim.Adam(student_model.parameters(), lr=lr)
    history = []

    for epoch in range(epochs):
        train_loss = train_student_epoch(student_model, teacher_model, train_loader, optimizer, criterion, device, kd_weight)
        val_loss, val_dice = validate(student_model, val_loader, criterion, device)

        print(f"Student Epoch {epoch+1}/{epochs} | Train Loss: {train_loss:.4f} | "
              f"Val Loss: {val_loss:.4f} | Val Dice: {val_dice:.4f}")
        history.append({"epoch": epoch + 1, "train_loss": train_loss, "val_loss": val_loss, "val_dice": val_dice})

    return student_model, history
