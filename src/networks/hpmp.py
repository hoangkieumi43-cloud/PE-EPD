"""Mamba-based High-Precision Masked Predictor (HPMP).

A symmetric encoder-decoder network built on Visual Mamba Blocks (VMB). The
input is the concatenation of the masked image and the binary mask; four
cascaded VMB stages encode deep features and corresponding VMB stages decode
them back to full resolution. Long-range dependencies are modeled by the DFEB
(BSS + Mamba) inside each VMB at linear complexity, as described in
Section III-B of the paper.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .dfeb import DFEB, LayerNorm, positional_encoding


class FeedForward(nn.Module):
    """Gated-Dconv Feed-Forward Network (GDFN) with a spatial branch."""

    def __init__(self, dim, ffn_expansion_factor, bias):
        super().__init__()
        hidden = int(dim * ffn_expansion_factor)
        self.project_in = nn.Conv2d(dim, hidden * 2, kernel_size=1, bias=bias)
        self.fusion = nn.Conv2d(hidden + dim, hidden, kernel_size=1, bias=bias)
        self.dwconv_afterfusion = nn.Conv2d(hidden, hidden, kernel_size=3,
                                            padding=1, groups=hidden, bias=bias)
        self.dwconv = nn.Conv2d(hidden * 2, hidden * 2, kernel_size=3,
                                padding=1, groups=hidden * 2, bias=bias)
        self.project_out = nn.Conv2d(hidden, dim, kernel_size=1, bias=bias)

        # Spatial branch.
        self.avg_pool = nn.AvgPool2d(kernel_size=2, stride=2)
        self.conv = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=3, padding=1, bias=True),
            LayerNorm(dim, 'WithBias'),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim, dim, kernel_size=3, padding=1, bias=True),
            LayerNorm(dim, 'WithBias'),
            nn.ReLU(inplace=True),
        )
        self.upsample = nn.Upsample(scale_factor=2)

    def forward(self, x, spatial):
        x = self.project_in(x)

        y = self.upsample(self.conv(self.avg_pool(spatial)))

        x1, x2 = self.dwconv(x).chunk(2, dim=1)
        x1 = self.dwconv_afterfusion(self.fusion(torch.cat((x1, y), dim=1)))

        x = F.gelu(x1) * x2
        x = self.project_out(x)
        return x


class VMB(nn.Module):
    """Visual Mamba Block: LayerNorm -> DFEB -> LayerNorm -> FFN, residual.

    forward expects a (feature, positional_encoding) pair so the block can be
    stacked inside nn.Sequential; it returns the next (feature, pe) pair.
    """

    def __init__(self, dim, num_heads, ffn_expansion_factor, bias, layer_norm_type):
        super().__init__()
        self.norm1 = LayerNorm(dim, layer_norm_type)
        self.attn = DFEB(dim)
        self.norm2 = LayerNorm(dim, layer_norm_type)
        self.ffn = FeedForward(dim, ffn_expansion_factor, bias)

    def forward(self, x):
        feat, pos = x
        x_spatial = feat
        feat = feat + self.attn(self.norm1(feat), pos)
        feat = feat + self.ffn(self.norm2(feat), x_spatial)
        return (feat, pos)


class OverlapPatchEmbed(nn.Module):
    """Project the concatenated [masked image, mask] input to feature space."""

    def __init__(self, in_c=2, embed_dim=48, bias=False):
        super().__init__()
        self.gproj = nn.Conv2d(in_c, embed_dim, kernel_size=3, stride=1, padding=1, bias=bias)

    def forward(self, x):
        return self.gproj(x)


class Downsample(nn.Module):
    def __init__(self, n_feat):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(n_feat, n_feat // 2, kernel_size=3, padding=1, bias=False),
            nn.PixelUnshuffle(2),
        )

    def forward(self, x):
        return self.body(x)


class Upsample(nn.Module):
    def __init__(self, n_feat):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(n_feat, n_feat * 2, kernel_size=3, padding=1, bias=False),
            nn.PixelShuffle(2),
        )

    def forward(self, x):
        return self.body(x)


class HPMP(nn.Module):
    """Mamba-based High-Precision Masked Predictor.

    Args:
        base_dim: base channel width.
        in_channels: 2 (masked image + binary mask).
        out_channels: 1 (predicted image).
        num_blocks: number of VMBs at each of the four encoder/decoder scales.
    Input:
        images: (B, 1, H, W) in [0, 1].
        masks:  (B, 1, H, W) binary {0, 1}.
    Output:
        (B, 1, H, W) predicted image in [0, 1].
    """

    def __init__(self, base_dim=24, in_channels=2, out_channels=1,
                 num_blocks=(2, 2, 2, 2),
                 ffn_expansion_factor=1.5, bias=False,
                 layer_norm_type='WithBias'):
        super().__init__()

        d1, d2, d3, d4 = (base_dim, base_dim * 2, base_dim * 4, base_dim * 8)
        heads = (1, 2, 4, 8)

        self.patch_embed = OverlapPatchEmbed(in_channels, d1)

        self.encoder_level1 = nn.Sequential(*[
            VMB(d1, heads[0], ffn_expansion_factor, bias, layer_norm_type)
            for _ in range(num_blocks[0])])
        self.down1_2 = Downsample(d1)
        self.encoder_level2 = nn.Sequential(*[
            VMB(d2, heads[1], ffn_expansion_factor, bias, layer_norm_type)
            for _ in range(num_blocks[1])])
        self.down2_3 = Downsample(d2)
        self.encoder_level3 = nn.Sequential(*[
            VMB(d3, heads[2], ffn_expansion_factor, bias, layer_norm_type)
            for _ in range(num_blocks[2])])
        self.down3_4 = Downsample(d3)
        self.latent = nn.Sequential(*[
            VMB(d4, heads[3], ffn_expansion_factor, bias, layer_norm_type)
            for _ in range(num_blocks[3])])

        self.up4_3 = Upsample(d4)
        self.reduce_chan_level3 = nn.Conv2d(d4, d3, kernel_size=1, bias=bias)
        self.decoder_level3 = nn.Sequential(*[
            VMB(d3, heads[2], ffn_expansion_factor, bias, layer_norm_type)
            for _ in range(num_blocks[2])])

        self.up3_2 = Upsample(d3)
        self.reduce_chan_level2 = nn.Conv2d(d3, d2, kernel_size=1, bias=bias)
        self.decoder_level2 = nn.Sequential(*[
            VMB(d2, heads[1], ffn_expansion_factor, bias, layer_norm_type)
            for _ in range(num_blocks[1])])

        self.up2_1 = Upsample(d2)
        self.decoder_level1 = nn.Sequential(*[
            VMB(d2, heads[0], ffn_expansion_factor, bias, layer_norm_type)
            for _ in range(num_blocks[0])])

        self.output = nn.Conv2d(d2, out_channels, kernel_size=3, padding=1, bias=bias)

        # Multi-scale positional encodings (buffers move with the module).
        # Sized for 512x512 input: scales 512, 256, 128, 64.
        self.register_buffer('pos1', positional_encoding(d1, 262144))
        self.register_buffer('pos2', positional_encoding(d2, 65536))
        self.register_buffer('pos3', positional_encoding(d3, 16384))
        self.register_buffer('pos4', positional_encoding(d4, 4096))
        self.register_buffer('pos1_dec', positional_encoding(d2, 262144))

    def forward(self, images, masks):
        B, C, H, W = images.shape

        # Mask-constrained input: keep reference pixels, fill target pixels.
        images_masked = (images * (1 - masks).float()) + masks

        # Positional encodings expanded to the batch.
        p1 = self.pos1.unsqueeze(0).expand(B, -1, -1)
        p2 = self.pos2.unsqueeze(0).expand(B, -1, -1)
        p3 = self.pos3.unsqueeze(0).expand(B, -1, -1)
        p4 = self.pos4.unsqueeze(0).expand(B, -1, -1)
        p1_dec = self.pos1_dec.unsqueeze(0).expand(B, -1, -1)

        # Encoder.
        x = self.patch_embed(torch.cat((images_masked, masks), dim=1))
        e1 = self.encoder_level1((x, p1))
        e2 = self.encoder_level2((self.down1_2(e1[0]), p2))
        e3 = self.encoder_level3((self.down2_3(e2[0]), p3))
        lat = self.latent((self.down3_4(e3[0]), p4))

        # Decoder with skip concatenations.
        d3 = self.up4_3(lat[0])
        d3 = self.reduce_chan_level3(torch.cat([d3, e3[0]], dim=1))
        d3 = self.decoder_level3((d3, p3))

        d2 = self.up3_2(d3[0])
        d2 = self.reduce_chan_level2(torch.cat([d2, e2[0]], dim=1))
        d2 = self.decoder_level2((d2, p2))

        d1 = self.up2_1(d2[0])
        d1 = torch.cat([d1, e1[0]], dim=1)
        d1 = self.decoder_level1((d1, p1_dec))

        out = self.output(d1[0])
        out = (torch.tanh(out) + 1) / 2
        return out
