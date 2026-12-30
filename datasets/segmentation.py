import random

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

import json
from pathlib import Path

MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32).reshape(1, 1, 3)
STD = np.array([58.395, 57.12, 57.375], dtype=np.float32).reshape(1, 1, 3)


def normalize(image):
    rgb = np.asarray(image, dtype=np.float32)
    return torch.from_numpy(np.ascontiguousarray(((rgb - MEAN) / STD).transpose(2, 0, 1)))


class SegmentationPairs(Dataset):
    def __init__(self, manifest, train=False, size=(480, 640), seed=42, limit=None, evaluation_size=None,
                 flip_prob=0.5, root=None):
        with Path(manifest).open(encoding='utf-8') as f:
            self.manifest = json.load(f)
        if root is not None:
            for item in self.manifest['items']:
                for field in ('image', 'label'):
                    path = Path(item[field])
                    if 'IVIF_Downstream' in path.parts:
                        item[field] = str(Path(root).joinpath(*path.parts[path.parts.index('IVIF_Downstream') + 1:]))
        self.items = self.manifest['items'][:limit] if limit else self.manifest['items']
        self.train = train
        self.size = tuple(size)
        self.seed = seed
        if not 0 <= flip_prob <= 1:
            raise ValueError('flip_prob must be between 0 and 1')
        self.flip_prob = flip_prob
        self.epoch = 0
        self.evaluation_size = tuple(evaluation_size) if evaluation_size is not None else None

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        record = self.items[index]
        with Image.open(record['image']) as im:
            image = im.convert('RGB')
        with Image.open(record['label']) as im:
            label = im.copy()  # Palette indices are class IDs.
        if image.size != label.size:
            raise ValueError('Image/label size mismatch: {}'.format(record['image']))
        if self.train:
            hw = (self.size[1], self.size[0])
            image = image.resize(hw, Image.Resampling.BILINEAR)
            label = label.resize(hw, Image.Resampling.NEAREST)
            rng = random.Random(self.seed + self.epoch * 1000003 + index)
            if rng.random() < self.flip_prob:
                image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                label = label.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        elif self.evaluation_size is not None:
            width_height = (self.evaluation_size[1], self.evaluation_size[0])
            if image.size != width_height:
                image = image.resize(width_height, Image.Resampling.BILINEAR)
                label = label.resize(width_height, Image.Resampling.NEAREST)
        return normalize(image), torch.from_numpy(np.array(label, dtype=np.int64)), record['name']
