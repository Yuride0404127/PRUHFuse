# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""YOLOv5s inference for the six M3FD classes. See licenses/YOLOv5.txt.

Adapted from Detection/models/{yolo,common}.py and models/yolov5s.yaml.
"""
import torch
from torch import nn


class Conv(nn.Module):
    def __init__(self, inputs, outputs, k=1, stride=1):
        super().__init__()
        self.conv = nn.Conv2d(inputs, outputs, k, stride, (k-1)//2, bias=False)
        self.bn = nn.BatchNorm2d(outputs, eps=0.001)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

    def fuse(self):
        # Same FP32 operation order as Detection/utils/torch_utils.py before FP16.
        bn, conv = self.bn, self.conv
        scale = torch.diag(bn.weight / torch.sqrt(bn.running_var + bn.eps))
        weight = (scale @ conv.weight.flatten(1)).view_as(conv.weight)
        conv.weight.copy_(weight)
        conv.bias = nn.Parameter(bn.bias - bn.weight * bn.running_mean /
                                 torch.sqrt(bn.running_var + bn.eps), requires_grad=False)
        self.bn = nn.Identity()


class Bottleneck(nn.Module):
    def __init__(self, channels, shortcut):
        super().__init__()
        self.cv1 = Conv(channels, channels)
        self.cv2 = Conv(channels, channels, 3)
        self.shortcut = shortcut

    def forward(self, x):
        y = self.cv2(self.cv1(x))
        return x + y if self.shortcut else y


class C3(nn.Module):
    def __init__(self, inputs, outputs, depth=1, shortcut=True):
        super().__init__()
        mid = outputs // 2
        self.cv1 = Conv(inputs, mid)
        self.cv2 = Conv(inputs, mid)
        self.cv3 = Conv(2 * mid, outputs)
        self.m = nn.Sequential(*(Bottleneck(mid, shortcut) for _ in range(depth)))

    def forward(self, x):
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), dim=1))


class SPPF(nn.Module):
    def __init__(self):
        super().__init__()
        self.cv1 = Conv(512, 256)
        self.cv2 = Conv(1024, 512)
        self.pool = nn.MaxPool2d(5, 1, 2)

    def forward(self, x):
        x = self.cv1(x)
        y = self.pool(x)
        z = self.pool(y)
        return self.cv2(torch.cat((x, y, z, self.pool(z)), dim=1))


class Concat(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.source = source

    def forward(self, x, saved):
        return torch.cat((x, saved[self.source]), dim=1)


class Detect(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('anchors', torch.zeros(3, 3, 2))
        self.m = nn.ModuleList(nn.Conv2d(c, 3 * (5 + 6), 1) for c in (128, 256, 512))

    def forward(self, features):
        levels = []
        for conv, x, anchors, stride in zip(self.m, features, self.anchors, (8, 16, 32)):
            b, _, h, w = x.shape
            raw = conv(x).view(b, 3, 11, h, w).permute(0, 1, 3, 4, 2).contiguous()
            gy, gx = torch.meshgrid(torch.arange(h, device=x.device, dtype=x.dtype),
                                    torch.arange(w, device=x.device, dtype=x.dtype), indexing='ij')
            grid = torch.stack((gx, gy), -1) - 0.5
            xy, wh, scores = raw.sigmoid().split((2, 2, 7), dim=4)
            xy = (xy * 2 + grid) * stride
            wh = (wh * 2) ** 2 * (anchors * stride).view(1, 3, 1, 1, 2)
            levels.append(torch.cat((xy, wh, scores), dim=4).view(b, -1, 11))
        return torch.cat(levels, dim=1)


class YOLOv5s(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.ModuleList([
            Conv(3, 32, 6, 2), Conv(32, 64, 3, 2), C3(64, 64),
            Conv(64, 128, 3, 2), C3(128, 128, 2),
            Conv(128, 256, 3, 2), C3(256, 256, 3),
            Conv(256, 512, 3, 2), C3(512, 512), SPPF(),
            Conv(512, 256), nn.Upsample(scale_factor=2, mode='nearest'),
            Concat(6), C3(512, 256, shortcut=False),
            Conv(256, 128), nn.Upsample(scale_factor=2, mode='nearest'),
            Concat(4), C3(256, 128, shortcut=False),
            Conv(128, 128, 3, 2), Concat(14), C3(256, 256, shortcut=False),
            Conv(256, 256, 3, 2), Concat(10), C3(512, 512, shortcut=False),
            Detect(),
        ])

    @torch.no_grad()
    def fuse(self):
        for module in self.modules():
            if isinstance(module, Conv):
                module.fuse()
        return self

    def forward(self, x):
        saved = {}
        for i, layer in enumerate(self.model):
            if isinstance(layer, Detect):
                return layer([saved[17], saved[20], x])
            x = layer(x, saved) if isinstance(layer, Concat) else layer(x)
            if i in (4, 6, 10, 14, 17, 20):
                saved[i] = x
