# ---------------------------------------------------------------
# Copyright (c) 2021, NVIDIA Corporation. All rights reserved.
#
# This work is licensed under the NVIDIA Source Code License
# ---------------------------------------------------------------
"""SegFormer with a MiT-B3 backbone.

Adapted from IVIF_Downstream/Segmentation/mmseg and ivif_seg/model.py.
See licenses/SegFormer.txt.
"""
from collections import OrderedDict

import torch
from torch import nn
from torch.nn import functional as F


class PatchEmbed(nn.Module):
    def __init__(self, inputs, dim, kernel, stride):
        super().__init__()
        self.proj = nn.Conv2d(inputs, dim, kernel, stride, kernel // 2)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        x = self.proj(x)
        return self.norm(x.flatten(2).transpose(1, 2)), *x.shape[-2:]


class Attention(nn.Module):
    def __init__(self, dim, heads, reduction):
        super().__init__()
        self.heads = heads
        self.scale = (dim // heads) ** -0.5
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, 2 * dim)
        self.proj = nn.Linear(dim, dim)
        if reduction > 1:
            self.sr = nn.Conv2d(dim, dim, reduction, reduction)
            self.norm = nn.LayerNorm(dim)

    def forward(self, x, h, w):
        b, n, c = x.shape
        heads = self.heads
        q = self.q(x).reshape(b, n, heads, c // heads).permute(0, 2, 1, 3)
        if hasattr(self, 'sr'):
            x = self.sr(x.permute(0, 2, 1).reshape(b, c, h, w))
            x = self.norm(x.flatten(2).transpose(1, 2))
        kv = self.kv(x).reshape(b, -1, 2, heads, c // heads).permute(2, 0, 3, 1, 4)
        x = F.scaled_dot_product_attention(q, kv[0], kv[1], scale=self.scale)
        return self.proj(x.transpose(1, 2).reshape(b, n, c))


class MixFFN(nn.Module):
    def __init__(self, dim):
        super().__init__()
        mid = 4 * dim
        self.fc1 = nn.Linear(dim, mid)
        self.dwconv = nn.Sequential(OrderedDict(
            dwconv=nn.Conv2d(mid, mid, 3, 1, 1, groups=mid)))
        self.fc2 = nn.Linear(mid, dim)

    def forward(self, x, h, w):
        x = self.fc1(x)
        x = self.dwconv(x.transpose(1, 2).view(x.shape[0], x.shape[-1], h, w))
        return self.fc2(F.gelu(x.flatten(2).transpose(1, 2)))


class Block(nn.Module):
    def __init__(self, dim, heads, reduction):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = Attention(dim, heads, reduction)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = MixFFN(dim)

    def forward(self, x, h, w):
        x = x + self.attn(self.norm1(x), h, w)
        return x + self.mlp(self.norm2(x), h, w)


class MiTB3(nn.Module):
    def __init__(self):
        super().__init__()
        inputs = 3
        stages = [(64, 1, 8, 3), (128, 2, 4, 4), (320, 5, 2, 18), (512, 8, 1, 3)]
        for i, (dim, heads, reduction, depth) in enumerate(stages, 1):
            kernel, stride = (7, 4) if i == 1 else (3, 2)
            self.add_module(f'patch_embed{i}', PatchEmbed(inputs, dim, kernel, stride))
            self.add_module(f'block{i}', nn.ModuleList(
                Block(dim, heads, reduction) for _ in range(depth)))
            self.add_module(f'norm{i}', nn.LayerNorm(dim, eps=1e-6))
            inputs = dim

    def forward(self, x):
        outputs = []
        for i in range(1, 5):
            x, h, w = getattr(self, f'patch_embed{i}')(x)
            for block in getattr(self, f'block{i}'):
                x = block(x, h, w)
            x = getattr(self, f'norm{i}')(x)
            x = x.reshape(x.shape[0], h, w, -1).permute(0, 3, 1, 2).contiguous()
            outputs.append(x)
        return outputs


class SegFormerHead(nn.Module):
    def __init__(self, classes):
        super().__init__()
        # The checkpoint includes conv_seg even though forward uses linear_pred.
        self.conv_seg = nn.Conv2d(128, classes, 1)
        for i, dim in enumerate((64, 128, 320, 512), 1):
            self.add_module(f'linear_c{i}', nn.Sequential(OrderedDict(proj=nn.Linear(dim, 768))))
        self.linear_fuse = nn.Sequential(OrderedDict(
            conv=nn.Conv2d(3072, 768, 1, bias=False),
            bn=nn.BatchNorm2d(768), relu=nn.ReLU(inplace=True)))
        self.linear_pred = nn.Conv2d(768, classes, 1)

    def forward(self, features):
        planes = []
        for i in range(4, 0, -1):
            x = features[i - 1]
            z = getattr(self, f'linear_c{i}')(x.flatten(2).transpose(1, 2))
            z = z.permute(0, 2, 1).reshape(x.shape[0], -1, *x.shape[-2:])
            if i != 1:
                z = F.interpolate(z, features[0].shape[-2:], mode='bilinear', align_corners=False)
            planes.append(z)
        return self.linear_pred(self.linear_fuse(torch.cat(planes, dim=1)))


class SegFormer(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.backbone = MiTB3()
        self.decode_head = SegFormerHead(classes)

    def forward(self, x):
        y = self.decode_head(self.backbone(x))
        return F.interpolate(y, x.shape[-2:], mode='bilinear', align_corners=False)
