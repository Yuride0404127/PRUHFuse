"""Evaluate SegFormer on RGB inputs and compute per-class IoU without saving images."""
import argparse
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np
import torch
from torch.utils.data import DataLoader

from datasets.segmentation import SegmentationPairs
from metrics.segmentation import metrics_from_confusion
from models.segformer import SegFormer
from weights import ROOT, catalog, digest, load_weights

DOWNSTREAM = ROOT.parents[1] / 'IVIF_Downstream'


def dataset_for(key, root=DOWNSTREAM, train=False, limit=None):
    info = catalog('segmentation')[key]
    path = Path(root) / info['manifest']
    if train:
        path = path.with_name('train.json')
    elif digest(path) != info['manifest_sha256']:
        raise ValueError(f'Test manifest changed: {path}')
    return SegmentationPairs(path, train=train, root=root, limit=limit,
                             evaluation_size=None if train else (480, 640))


@torch.inference_mode()
def evaluate(key, root, device, limit=None):
    entry = catalog('segmentation')[key]
    saved = load_weights('segmentation', key)
    cfg = saved['config']
    data = dataset_for(key, root, limit=limit)
    if (key != cfg['model'] + '_' + cfg['dataset'] or not cfg['sdpa']
            or cfg['classes'] != data.manifest['classes'] or cfg['size'] != [480, 640]
            or entry['signature'] != data.manifest['signature']):
        raise ValueError(f'Checkpoint and dataset disagree: {key}')
    n = cfg['num_classes']
    model = SegFormer(n)
    model.load_state_dict(saved['state_dict'], strict=True)
    del saved
    model.to(device).eval()
    cm = np.zeros((n, n), dtype=np.int64)
    for x, target, _ in DataLoader(data, batch_size=1, shuffle=False):
        with torch.autocast(device.type, enabled=device.type == 'cuda', dtype=torch.bfloat16):
            logits = model(x.to(device))
        pred = logits.argmax(1)[0].cpu().numpy()
        truth = target[0].numpy()
        valid = truth != 255
        cm += np.bincount(n * truth[valid] + pred[valid], minlength=n*n).reshape(n, n)
    metrics = metrics_from_confusion(cm, cfg['classes'])
    result = {r['name']: r['IoU'] for r in metrics['per_class']}
    result.update(mAcc=metrics['mAcc'], mIoU=metrics['mIoU'])
    print(key, 'epoch', entry['epoch'], 'n', len(data), json.dumps(result), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=['paper', *catalog('segmentation')], default='paper')
    parser.add_argument('--downstream-root', type=Path, default=DOWNSTREAM)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    device = torch.device(args.device)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print(f'Device {device}, BF16={device.type == "cuda"}. Scores are fractions.')
    for key in catalog('segmentation') if args.model == 'paper' else [args.model]:
        evaluate(key, args.downstream_root, device, args.limit)


if __name__ == '__main__':
    main()
