"""
dataset.py — PASCAL VOC 2012 semantic segmentation dataset, transforms,
and the 12-technique training augmentation pipeline.
"""

import os

import albumentations as A
import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


def load_image_ids(txt_file):
    with open(txt_file) as f:
        return f.read().splitlines()


def get_train_transforms():
    """12 augmentation techniques across geometric, color, noise, blur,
    illumination, weather, and compression-artifact categories."""
    return A.Compose([
        A.Resize(300, 300),

        # geometric (2): flip, shift-scale-rotate
        A.HorizontalFlip(p=0.5),
        A.ShiftScaleRotate(
            shift_limit=0.05, scale_limit=0.1, rotate_limit=10,
            border_mode=cv2.BORDER_CONSTANT, p=0.5,
        ),

        # color / jitter
        A.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1, p=0.5),

        # downsampling
        A.Downscale(scale_min=0.5, scale_max=0.9, p=0.5),

        # weather
        A.RandomFog(p=0.3),
        A.RandomRain(p=0.3),

        # noise
        A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),

        # blur (2): motion, gaussian
        A.MotionBlur(blur_limit=3, p=0.2),
        A.GaussianBlur(blur_limit=3, p=0.2),

        # illumination (2): brightness, contrast
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.4),

        # compression artifacts
        A.ImageCompression(quality_lower=60, quality_upper=100, p=0.3),
    ])


def get_val_transforms():
    return A.Compose([A.Resize(300, 300)])


class VOCDataset(Dataset):
    """Loads (image, segmentation mask) pairs from a PASCAL-VOC-layout directory
    (expects `JPEGImages/` and `SegmentationClass/` subfolders)."""

    def __init__(self, root_dir, image_ids, transform=None):
        self.root_dir = root_dir
        self.image_ids = image_ids
        self.transform = transform
        self.image_dir = os.path.join(root_dir, "JPEGImages")
        self.mask_dir = os.path.join(root_dir, "SegmentationClass")

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        img_id = self.image_ids[idx]
        img_path = os.path.join(self.image_dir, img_id + ".jpg")
        mask_path = os.path.join(self.mask_dir, img_id + ".png")

        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mask = np.array(Image.open(mask_path))

        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented["image"]
            mask = augmented["mask"]

        image = image.astype(np.float32) / 255.0
        image = np.transpose(image, (2, 0, 1))  # HWC -> CHW

        image = torch.tensor(image, dtype=torch.float32)
        mask = torch.tensor(mask, dtype=torch.long)

        return image, mask
