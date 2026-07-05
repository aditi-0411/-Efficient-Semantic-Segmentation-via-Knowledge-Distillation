"""
teacher.py — TEACHER MODEL: a FastSCNN-style segmentation network built on
a MobileNetV3-Large backbone, with edge/low/high-level feature fusion.
"""

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


class FastSCNNSegmentation(nn.Module):
    def __init__(self, num_classes=21):
        super().__init__()

        self.encoder = timm.create_model("mobilenetv3_large_100", pretrained=True, features_only=True)
        encoder_channels = self.encoder.feature_info.channels()

        self.low_projection = nn.Sequential(
            nn.Conv2d(encoder_channels[-3], 32, 1, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True),
        )
        self.edge_projection = nn.Sequential(
            nn.Conv2d(encoder_channels[-4], 16, 1, bias=False),
            nn.BatchNorm2d(16), nn.ReLU(inplace=True),
        )
        self.light_decoder = nn.Sequential(
            nn.Conv2d(encoder_channels[-1], 96, 1, bias=False),
            nn.BatchNorm2d(96), nn.ReLU(inplace=True),
        )
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(encoder_channels[-2] + 96, encoder_channels[-2] + 96, 3, padding=1,
                      groups=encoder_channels[-2] + 96),
            nn.Conv2d(encoder_channels[-2] + 96, 96, 1, bias=False),
            nn.BatchNorm2d(96), nn.ReLU(inplace=True),
        )
        self.refinement = nn.Sequential(
            nn.Conv2d(96 + 32, 96 + 32, 3, padding=1, groups=96 + 32),
            nn.Conv2d(96 + 32, 96, 1, bias=False),
            nn.BatchNorm2d(96), nn.ReLU(inplace=True),
        )
        self.edge_fusion = nn.Sequential(
            nn.Conv2d(96 + 16, 96, 3, padding=1, bias=False),
            nn.BatchNorm2d(96), nn.ReLU(inplace=True),
        )
        self.classifier = nn.Conv2d(96, num_classes, 1)

    def forward(self, x):
        input_size = x.shape[2:]
        features = self.encoder(x)
        edge, low, mid, high = features[-4], features[-3], features[-2], features[-1]

        high = self.light_decoder(high)
        high = F.interpolate(high, size=mid.shape[2:], mode="bilinear", align_corners=False)
        x = torch.cat([high, mid], dim=1)
        x = self.fusion_conv(x)

        low = self.low_projection(low)
        x = F.interpolate(x, size=low.shape[2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, low], dim=1)
        x = self.refinement(x)

        edge = self.edge_projection(edge)
        x = F.interpolate(x, size=edge.shape[2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, edge], dim=1)
        x = self.edge_fusion(x)

        x = self.classifier(x)
        x = F.interpolate(x, size=input_size, mode="bilinear", align_corners=False)
        return x
