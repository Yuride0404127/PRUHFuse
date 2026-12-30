"""Evaluate YOLOv5s on M3FD without caching or drawing images."""
import argparse
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True

import cv2
import torch
from torch.utils.data import DataLoader

from datasets.m3fd import M3FD
from metrics.detection import image_stats, summarize
from models.yolov5s import YOLOv5s
from weights import ROOT, catalog, digest, load_weights

DOWNSTREAM = ROOT.parents[1] / 'IVIF_Downstream'


def dataset_for(key, root=DOWNSTREAM, train=False, limit=None):
    info = catalog('detection')[key]
    path = Path(root) / info['manifest']
    if train:
        path = path.with_name('train.txt')
    elif digest(path) != info['manifest_sha256']:
        raise ValueError(f'Test list changed: {path}')
    return M3FD(path, info['batch_size'], limit)


@torch.inference_mode()
def evaluate(key, root, device, limit=None):
    weights = load_weights('detection', key)
    net = YOLOv5s()
    net.load_state_dict(weights['state_dict'], strict=True)
    net.eval().to(device).fuse()
    half = device.type == 'cuda'
    if half:
        net.half()
    data = dataset_for(key, root, limit=limit)
    loader = DataLoader(data, batch_size=data.batch_size, collate_fn=data.collate, shuffle=False)
    thresholds = torch.linspace(0.5, 0.95, 10, device=device)
    stats = []
    print(f'{key} M3FD batch={data.batch_size} {device} fp16={half}', flush=True)
    for images, targets, shapes in loader:
        x = images.to(device)
        x = x.half() if half else x.float()
        raw = net(x / 255)
        for out, labels, shape in zip(raw, targets, shapes):
            stats.append(image_stats(out, labels.to(device), shape, x.shape[-2:], thresholds))
    results = summarize(stats, weights['names'])
    print(key, json.dumps(results), flush=True)
    if limit is None and (results['images'] != 840 or results['instances'] != 6931):
        raise ValueError('Unexpected image or ground truth count')
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=['paper', *catalog('detection')], default='paper')
    parser.add_argument('--downstream-root', type=Path, default=DOWNSTREAM)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    device = torch.device(args.device)
    for key in catalog('detection') if args.model == 'paper' else [args.model]:
        evaluate(key, args.downstream_root, device, args.limit)


if __name__ == '__main__':
    main()
