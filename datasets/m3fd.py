# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""M3FD rectangular batches adapted from Detection/utils/{dataloaders,augmentations}.py."""
from math import ceil
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


def label_array(path):
    rows = [s.split() for s in path.read_text().splitlines() if s.strip()]
    labels = np.asarray(rows, dtype=np.float32).reshape(-1, 5)
    unique = np.unique(labels, axis=0, return_index=True)[1]
    if len(unique) != len(labels):
        labels = labels[unique]
    return labels


def letterbox_labels(labels, shape, resized, padding):
    """Normalized source xywh -> padded xyxy -> normalized padded xywh."""
    h, w = resized
    height, width = shape
    dx, dy = padding
    x, y, bw, bh = labels[:, 1:].T
    x1 = np.clip(w * (x - bw / 2) + dx, 0, width - 1e-3)
    x2 = np.clip(w * (x + bw / 2) + dx, 0, width - 1e-3)
    y1 = np.clip(h * (y - bh / 2) + dy, 0, height - 1e-3)
    y2 = np.clip(h * (y + bh / 2) + dy, 0, height - 1e-3)
    labels[:, 1] = (x1 + x2) / 2 / width
    labels[:, 2] = (y1 + y2) / 2 / height
    labels[:, 3] = (x2 - x1) / width
    labels[:, 4] = (y2 - y1) / height
    return labels


class M3FD(Dataset):
    def __init__(self, manifest, batch_size, limit=None):
        manifest = Path(manifest)
        self.folder = manifest.parent
        paths = sorted(self.folder / 'images' / Path(s).name
                       for s in manifest.read_text().splitlines() if s.strip())
        if not paths or len(set(paths)) != len(paths):
            raise ValueError(f'Empty or duplicated file list: {manifest}')
        ratios = []
        for path in paths:
            with Image.open(path) as im:
                ratios.append(im.height / im.width)
        order = np.argsort(ratios)
        ratios = np.asarray(ratios)[order]
        self.files = [paths[i] for i in order][:limit]
        self.batch_size = batch_size
        self.shapes = []
        for i in range(0, len(self.files), batch_size):
            batch = ratios[i:i+batch_size]
            shape = (min(1.0, batch.max()), min(1.0, 1.0 / batch.min()))
            self.shapes.append(tuple(ceil(v * 640 / 32 + 0.5) * 32 for v in shape))

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        path = self.files[index]
        raw = cv2.imread(str(path))
        if raw is None:
            raise OSError(path)
        h0, w0 = raw.shape[:2]
        scale = 640 / max(h0, w0)
        h, w = ceil(h0 * scale), ceil(w0 * scale)
        if scale != 1:
            interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
            raw = cv2.resize(raw, (w, h), interpolation=interpolation)
        height, width = self.shapes[index // self.batch_size]
        dx, dy = (width - w) / 2, (height - h) / 2
        image = cv2.copyMakeBorder(raw, round(dy-0.1), round(dy+0.1),
                                   round(dx-0.1), round(dx+0.1),
                                   cv2.BORDER_CONSTANT, value=(114, 114, 114))
        labels = label_array(self.folder / 'labels' / f'{path.stem}.txt')
        labels = letterbox_labels(labels, (height, width), (h, w), (dx, dy))
        rgb = np.ascontiguousarray(image.transpose(2, 0, 1)[::-1])
        return torch.from_numpy(rgb), torch.from_numpy(labels), (h0, w0, h/h0, dx, dy)

    @staticmethod
    def collate(batch):
        images, targets, shapes = zip(*batch)
        return torch.stack(images), targets, shapes
