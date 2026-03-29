"""ResNet18 colorizer architecture (matches the training notebook)."""

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18


class DecoderBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels, dropout=0.0):
        super().__init__()
        self.upsample = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.block = nn.Sequential(
            nn.Conv2d(in_channels + skip_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x, skip):
        x = self.upsample(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.block(x)


class ResNet18Colorizer(nn.Module):
    def __init__(self, pretrained=True, local_weights_path=None):
        super().__init__()

        encoder = resnet18(weights=None)

        if pretrained and local_weights_path is not None and Path(local_weights_path).exists():
            state_dict = torch.load(local_weights_path, map_location="cpu")
            encoder.load_state_dict(state_dict)
        elif pretrained:
            encoder = resnet18(weights=ResNet18_Weights.DEFAULT)

        self.stem = nn.Sequential(encoder.conv1, encoder.bn1, encoder.relu)
        self.maxpool = encoder.maxpool
        self.layer1 = encoder.layer1
        self.layer2 = encoder.layer2
        self.layer3 = encoder.layer3
        self.layer4 = encoder.layer4

        self.dec4 = DecoderBlock(512, 256, 256, dropout=0.10)
        self.dec3 = DecoderBlock(256, 128, 128, dropout=0.05)
        self.dec2 = DecoderBlock(128, 64, 96)
        self.dec1 = DecoderBlock(96, 64, 64)
        self.final_up = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(64, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 2, kernel_size=1),
            nn.Tanh(),
        )

    def forward(self, l_channel):
        rgb_like = l_channel.repeat(1, 3, 1, 1)

        stem = self.stem(rgb_like)
        x = self.maxpool(stem)
        e1 = self.layer1(x)
        e2 = self.layer2(e1)
        e3 = self.layer3(e2)
        bottleneck = self.layer4(e3)

        x = self.dec4(bottleneck, e3)
        x = self.dec3(x, e2)
        x = self.dec2(x, e1)
        x = self.dec1(x, stem)
        return self.final_up(x)
