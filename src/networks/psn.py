"""Adaptive Position Selection Network (PSN).

A U-Net that produces a pixel-level embedding-probability map P in [0, 0.5].
The encoder has eight cascaded downsampling modules and the decoder has eight
5x5 transposed-convolution upsampling modules with channel-wise concatenation
skip connections, as described in Section III-A of the paper.
"""

import torch
import torch.nn as nn


class DownConv(nn.Module):
    """Downsampling unit: 3x3 conv (stride 1) then 3x3 conv (stride 2)."""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.basic = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(in_ch),
        )
        self.relu = nn.LeakyReLU(negative_slope=0.2)
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(negative_slope=0.2),
        )

    def forward(self, x):
        out = self.relu(self.basic(x))
        out = self.conv(out)
        return out


class UpDeconv(nn.Module):
    """Upsampling unit: 5x5 conv then 5x5 transposed conv (stride 2)."""

    def __init__(self, in_ch, out_ch, mid=False):
        super().__init__()
        mid_ch = in_ch if mid else in_ch // 2
        self.basic = nn.Sequential(
            nn.Conv2d(in_ch, mid_ch, kernel_size=5, stride=1, padding=2, bias=False),
            nn.BatchNorm2d(mid_ch),
        )
        self.relu = nn.ReLU()
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(mid_ch, out_ch, kernel_size=5, stride=2,
                               padding=2, output_padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(),
        )

    def forward(self, x):
        out = self.relu(self.basic(x))
        out = self.deconv(out)
        return out


class PSN(nn.Module):
    """Adaptive Position Selection Network.

    Args:
        in_ch: number of input channels (1 for grayscale medical image).
        ngf: base channel width.
    Input: image tensor in [0, 1] of shape (B, in_ch, H, W).
    Output: probability map P in [0, 0.5] of shape (B, 1, H, W).
    """

    def __init__(self, in_ch=1, ngf=16):
        super().__init__()
        self.in_ch = in_ch

        self.layer1 = DownConv(in_ch, ngf)
        self.layer2 = DownConv(ngf, ngf * 2)
        self.layer3 = DownConv(ngf * 2, ngf * 4)
        self.layer4 = DownConv(ngf * 4, ngf * 8)
        self.layer5 = DownConv(ngf * 8, ngf * 8)
        self.layer6 = DownConv(ngf * 8, ngf * 8)
        self.layer7 = DownConv(ngf * 8, ngf * 8)
        self.layer8 = DownConv(ngf * 8, ngf * 8)

        self.layer9 = UpDeconv(ngf * 8, ngf * 8, mid=True)
        self.layer10 = UpDeconv(ngf * 16, ngf * 8)
        self.layer11 = UpDeconv(ngf * 16, ngf * 8)
        self.layer12 = UpDeconv(ngf * 16, ngf * 8)
        self.layer13 = UpDeconv(ngf * 16, ngf * 4)
        self.layer14 = UpDeconv(ngf * 8, ngf * 2)
        self.layer15 = UpDeconv(ngf * 4, ngf)
        self.layer16 = nn.ConvTranspose2d(ngf * 2, 1, kernel_size=5, stride=2,
                                          padding=2, output_padding=1, bias=False)
        self.dropout = nn.Dropout(p=0.5)

    def forward(self, cover):
        x1 = self.layer1(cover)
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        x4 = self.layer4(x3)
        x5 = self.layer5(x4)
        x6 = self.layer6(x5)
        x7 = self.layer7(x6)
        x8 = self.layer8(x7)

        x = self.layer9(x8)
        x = self.dropout(x)
        x = self.layer10(torch.cat([x, x7], dim=1))
        x = self.dropout(x)
        x = self.layer11(torch.cat([x, x6], dim=1))
        x = self.dropout(x)
        x = self.layer12(torch.cat([x, x5], dim=1))
        x = self.layer13(torch.cat([x, x4], dim=1))
        x = self.layer14(torch.cat([x, x3], dim=1))
        x = self.layer15(torch.cat([x, x2], dim=1))
        x = self.layer16(torch.cat([x, x1], dim=1))

        # Constrain the probability to [0, 0.5] for visual imperceptibility.
        x = torch.sigmoid(x) - 0.5
        p = torch.relu(x)
        return p
