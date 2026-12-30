"""Recompute fusion metrics at native resolution without writing images by default."""
import argparse
import csv
import sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

sys.dont_write_bytecode = True

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from datasets import build_dataloader
from datasets.ivif_dataset import list_images
from fusion_io import reconstruct_rgb_from_ycbcr, save_image, tensor_to_uint8_image
from metrics.metrics_full import compute_fusion_metrics_full, metrics_to_ordered_dict_full, ssim_single
from models import PRUHFuse, PRUHFuseAblation
from weights import ROOT, catalog, load_weights

PAPER = ('PRUHFuse', 'wo_uhde', 'wo_hpr', 'wo_pmfr')
COUNTS = {'MSRS': 361, 'FMB': 280, 'M3FD': 300, 'RoadScene': 221}
DATA = ROOT.parent / 'data'


def build_model(name):
    state = load_weights('fusion', name)
    cfg = state['config']['model']
    if name == 'PRUHFuse':
        cls = PRUHFuse
    else:
        if cfg['params']['variant'] != name:
            raise ValueError(f'Wrong variant for {name}')
        cls = PRUHFuseAblation
    model = cls(**cfg['params'])
    model.load_state_dict(state['model'], strict=True)
    return model.eval()


def train_loader(name='PRUHFuse', data_root=DATA, workers=0):
    """Original paired training samples and augmentation. No training loop."""
    train = load_weights('fusion', name)['config']['train']
    folder = Path(data_root) / 'train'
    return build_dataloader(folder / 'vis', folder / 'ir', 'train',
                            num_workers=workers, **train)


def test_loader(folder, workers):
    vis, ir = folder / 'vis', folder / 'ir'
    loader = build_dataloader(vis, ir, 'test', 1, workers, shuffle=False)
    if len(loader) != len(list_images(vis)) or len(loader) != len(list_images(ir)):
        raise ValueError(f'Unpaired or duplicate stems in {folder}')
    return loader


def score(ir, vis, fused):
    result = compute_fusion_metrics_full(ir, vis, fused)
    result['SSIM_VIS'] = ssim_single(vis, fused)
    if not np.isfinite(list(result.values())).all():
        raise ValueError('Non-finite metric')
    return result


def save_pair(batch, fused, folder, dataset):
    filename = batch['name'][0] + '.png'
    if batch['has_color'][0]:
        cb = tensor_to_uint8_image(batch['vis_cb'][0])
        cr = tensor_to_uint8_image(batch['vis_cr'][0])
        rgb = reconstruct_rgb_from_ycbcr(fused, cb, cr)
    else:
        rgb = np.repeat(fused[..., None], 3, axis=2)
    save_image(rgb, folder / dataset / filename)
    save_image(fused, folder / 'gray' / dataset / filename)


@torch.inference_mode()
def evaluate(model, loader, device, dataset, threads=2, limit=None, images=None):
    rows, pending = [], deque()
    total = min(limit or len(loader), len(loader))

    def collect():
        name, future = pending.popleft()
        rows.append({'name': name, **future.result()})

    with ThreadPoolExecutor(max_workers=threads) as pool:
        for i, batch in enumerate(loader, 1):
            ir, vis = batch['ir'], batch['vis_y']
            name = batch['name'][0]
            if ir.shape != vis.shape:
                raise ValueError(f'Image size mismatch: {name}')
            fused = model(ir.to(device), vis.to(device), return_aux=False)
            h, w = ir.shape[-2:]
            if fused.shape[-2] >= h and fused.shape[-1] >= w:
                fused = fused[..., :h, :w]
            else:
                fused = F.interpolate(fused, (h, w), mode='bilinear', align_corners=False)
            if not torch.isfinite(fused).all():
                raise ValueError(f'Non-finite output: {name}')
            y = tensor_to_uint8_image(fused[0])
            task = pool.submit(score, tensor_to_uint8_image(ir[0]), tensor_to_uint8_image(vis[0]), y)
            pending.append((name, task))
            if len(pending) >= threads * 2:
                collect()
            if images is not None:
                save_pair(batch, y, images, dataset)
            if i % 100 == 0 or i == total:
                print(f'  {dataset} {i}/{total}', flush=True)
            if i == total:
                break
        while pending:
            collect()

    if len(rows) != total or not rows:
        raise RuntimeError(f'Incomplete evaluation: {dataset}')
    summary = metrics_to_ordered_dict_full([{k: v for k, v in r.items() if k != 'name'} for r in rows])
    return {'set': dataset, 'n': len(rows), **summary}, rows


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=['paper', *catalog('fusion')], default='PRUHFuse',
                        help='paper = PRUHFuse and three main ablations')
    parser.add_argument('--datasets', nargs='+', choices=COUNTS)
    parser.add_argument('--data-root', type=Path, default=DATA)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--workers', type=int, default=0, help='DataLoader workers')
    parser.add_argument('--threads', type=int, default=3, help='Metric workers')
    parser.add_argument('--limit', type=int, help='Smoke test only, per dataset')
    parser.add_argument('--save-images', action='store_true', help='Save color and gray PNGs')
    parser.add_argument('--save-metrics', action='store_true', help='Save per-image and summary CSVs')
    args = parser.parse_args()
    if args.threads < 1 or args.workers < 0 or (args.limit is not None and args.limit < 1):
        parser.error('Use positive threads and limit, nonnegative workers')
    if args.datasets and len(set(args.datasets)) != len(args.datasets):
        parser.error('Specify each dataset once')
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = False
    out = ROOT / 'outputs' / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    if args.save_images or args.save_metrics:
        out.mkdir(parents=True, exist_ok=False)
        print(f'Output: {out}')
    for name in PAPER if args.model == 'paper' else [args.model]:
        entry = catalog('fusion')[name]
        print(f"{name} epoch={entry['epoch']} {args.device} save_images={args.save_images}", flush=True)
        model = build_model(name).to(args.device)
        sets = args.datasets or (['MSRS'] if name in PAPER[1:] else ['MSRS', 'FMB', 'M3FD'])
        summaries = []
        for dataset in sets:
            loader = test_loader(args.data_root / 'test' / dataset, args.workers)
            if not args.limit and len(loader) != COUNTS[dataset]:
                raise ValueError(f'{dataset}: expected {COUNTS[dataset]} pairs, got {len(loader)}')
            images = out / name / 'images' if args.save_images else None
            summary, rows = evaluate(model, loader, args.device, dataset, args.threads, args.limit, images)
            summaries.append(summary)
            print(name, summary, flush=True)
            if args.save_metrics:
                write_csv(out / name / 'metrics' / f'{dataset}_per_image_metrics.csv', rows)
        if args.save_metrics:
            write_csv(out / name / 'metrics' / f'{name}_summary_metrics.csv', summaries)
        del model


if __name__ == '__main__':
    main()
