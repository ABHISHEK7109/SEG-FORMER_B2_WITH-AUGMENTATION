
import torch
import torch.nn as nn
import torch.nn.functional as F

from mix_transformer import mit_b2
from segformer_head import SegFormerHead


class SegFormerB2(nn.Module):

    def __init__(self, num_classes=2):
        super().__init__()

        self.backbone = mit_b2()

        self.decode_head = SegFormerHead(
            in_channels=[64, 128, 320, 512],
            embed_dim=768,
            num_classes=num_classes,
            dropout_ratio=0.1
        )

    def forward(self, x):
        input_size = x.shape[2:]

        features = self.backbone(x)

        logits = self.decode_head(features)

        logits = F.interpolate(
            logits,
            size=input_size,
            mode="bilinear",
            align_corners=False
        )

        return logits
