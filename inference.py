"""
inference.py — running the trained student model over a test/validation
set: saving predicted masks to disk and computing aggregate Dice.
"""

import os

import cv2
import torch
from tqdm import tqdm

from src.metrics import dice_score


def evaluate_dataset(model, loader, device):
    """Aggregate Dice over a dataloader. See src/metrics.py docstring for
    the caveat about how batch size affects this metric's interpretation."""
    model.eval()
    total_dice = 0

    with torch.no_grad():
        for images, masks in loader:
            images, masks = images.to(device), masks.to(device)
            outputs = model(images)
            dice = dice_score(outputs, masks)
            total_dice += dice.item()

    return total_dice / len(loader)


def save_predicted_masks(model, image_ids, image_dir, transform, device, output_dir):
    """Runs inference over a list of image IDs and saves each predicted
    class mask as a PNG (pixel values = predicted class index)."""
    os.makedirs(output_dir, exist_ok=True)
    model.eval()

    with torch.no_grad():
        for image_id in tqdm(image_ids, desc="Saving predicted masks"):
            img_path = os.path.join(image_dir, image_id + ".jpg")
            image = cv2.imread(img_path)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            image = transform(image=image)["image"]
            image = torch.from_numpy(image).float().permute(2, 0, 1).unsqueeze(0).to(device)

            output = model(image)
            pred = torch.argmax(output, dim=1)
            mask = pred.squeeze().cpu().numpy().astype("uint8")

            save_path = os.path.join(output_dir, f"{image_id}_mask.png")
            cv2.imwrite(save_path, mask)

    print(f"All segmentation masks saved to {output_dir}")
