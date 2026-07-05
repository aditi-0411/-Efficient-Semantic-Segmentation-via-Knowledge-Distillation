"""
student.py — STUDENT MODEL: a channel-reduced FastSCNN-style network on a
MobileNetV3-Small backbone, distilled from the teacher. Merges the low-level
and edge features in a single fusion step (removing one upsampling stage
relative to the teacher) to cut compute further.
"""

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


class StudentFastSCNN(nn.Module):
    def __init__(self, num_classes=21):
        super().__init__()

        self.encoder = timm.create_model("mobilenetv3_small_100", pretrained=True, features_only=True)
        encoder_channels = self.encoder.feature_info.channels()

        # decoder width reduced (teacher: 96 -> student: 40)
        self.light_decoder = nn.Sequential(
            nn.Conv2d(encoder_channels[-1], 40, 1, bias=False),
            nn.BatchNorm2d(40), nn.ReLU(inplace=True),
        )
        # low-level projection (teacher: 32 -> student: 12)
        self.low_projection = nn.Sequential(
            nn.Conv2d(encoder_channels[-3], 12, 1, bias=False),
            nn.BatchNorm2d(12), nn.ReLU(inplace=True),
        )
        # edge projection (teacher: 16 -> student: 6)
        self.edge_projection = nn.Sequential(
            nn.Conv2d(encoder_channels[-4], 6, 1, bias=False),
            nn.BatchNorm2d(6), nn.ReLU(inplace=True),
        )

        self.fusion_conv = nn.Sequential(
            nn.Conv2d(encoder_channels[-2] + 40, encoder_channels[-2] + 40, 3, padding=1,
                      groups=encoder_channels[-2] + 40),
            nn.Conv2d(encoder_channels[-2] + 40, 40, 1, bias=False),
            nn.BatchNorm2d(40), nn.ReLU(inplace=True),
        )

        # low + edge features merged in one refinement step (removes a
        # separate edge-fusion stage the teacher has, saving one upsample)
        self.refinement = nn.Sequential(
            nn.Conv2d(40 + 12 + 6, 40 + 12 + 6, 3, padding=1, groups=40 + 12 + 6, bias=False),
            nn.Conv2d(40 + 12 + 6, 40, 1, bias=False),
            nn.BatchNorm2d(40), nn.ReLU(inplace=True),
        )

        self.classifier = nn.Conv2d(40, num_classes, 1)

    def forward(self, x):
        input_size = x.shape[2:]
        features = self.encoder(x)
        edge, low, mid, high = features[-4], features[-3], features[-2], features[-1]

        high = self.light_decoder(high)
        high = F.interpolate(high, size=mid.shape[2:], mode="bilinear", align_corners=False)
        x = torch.cat([high, mid], dim=1)
        x = self.fusion_conv(x)

        low = self.low_projection(low)
        edge = self.edge_projection(edge)
        edge = F.interpolate(edge, size=low.shape[2:], mode="bilinear", align_corners=False)
        low_edge = torch.cat([low, edge], dim=1)

        x = F.interpolate(x, size=low_edge.shape[2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, low_edge], dim=1)
        x = self.refinement(x)

        x = self.classifier(x)
        x = F.interpolate(x, size=input_size, mode="bilinear", align_corners=False)
        return x
