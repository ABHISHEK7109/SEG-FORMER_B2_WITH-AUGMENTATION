
import torch
import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Module):
    """NVIDIA SegFormer linear embedding layer."""

    def __init__(self, input_dim, embed_dim):
        super().__init__()
        self.proj = nn.Linear(input_dim, embed_dim)

    def forward(self, x):
        x = x.flatten(2).transpose(1, 2)
        return self.proj(x)


class SegFormerHead(nn.Module):
    """SegFormer MLP decoder adapted from NVIDIA's implementation."""

    def __init__(
        self,
        in_channels=[64, 128, 320, 512],
        embed_dim=768,
        num_classes=2,
        dropout_ratio=0.1
    ):
        super().__init__()

        c1, c2, c3, c4 = in_channels

        self.linear_c1 = MLP(c1, embed_dim)
        self.linear_c2 = MLP(c2, embed_dim)
        self.linear_c3 = MLP(c3, embed_dim)
        self.linear_c4 = MLP(c4, embed_dim)

        self.linear_fuse = nn.Sequential(
            nn.Conv2d(embed_dim * 4, embed_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(embed_dim),
            nn.ReLU(inplace=True)
        )

        self.dropout = nn.Dropout2d(dropout_ratio)
        self.linear_pred = nn.Conv2d(
            embed_dim, num_classes, kernel_size=1
        )

    def forward(self, inputs):
        c1, c2, c3, c4 = inputs

        n, _, h, w = c1.shape

        _c1 = self.linear_c1(c1).transpose(1, 2).reshape(
            n, -1, c1.shape[2], c1.shape[3]
        )

        _c2 = self.linear_c2(c2).transpose(1, 2).reshape(
            n, -1, c2.shape[2], c2.shape[3]
        )
        _c2 = F.interpolate(
            _c2, size=(h, w), mode="bilinear", align_corners=False
        )

        _c3 = self.linear_c3(c3).transpose(1, 2).reshape(
            n, -1, c3.shape[2], c3.shape[3]
        )
        _c3 = F.interpolate(
            _c3, size=(h, w), mode="bilinear", align_corners=False
        )

        _c4 = self.linear_c4(c4).transpose(1, 2).reshape(
            n, -1, c4.shape[2], c4.shape[3]
        )
        _c4 = F.interpolate(
            _c4, size=(h, w), mode="bilinear", align_corners=False
        )

        fused = self.linear_fuse(
            torch.cat([_c4, _c3, _c2, _c1], dim=1)
        )

        output = self.dropout(fused)
        output = self.linear_pred(output)

        return output
