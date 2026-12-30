# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""YOLOv5 test metrics, adapted from Detection/utils/{metrics,general}.py and val.py."""
import numpy as np
import torch
from torchvision.ops import nms


def corners(boxes):
    center = boxes[:, :2]
    radius = boxes[:, 2:] / 2
    return torch.cat((center - radius, center + radius), 1)


def postprocess(raw, confidence=0.001, threshold=0.6):
    # Multi-label selection, then class-specific NMS in padded pixel coordinates.
    x = raw[raw[:, 4] > confidence]
    x[:, 5:] *= x[:, 4:5]
    i, cls = (x[:, 5:] > confidence).nonzero(as_tuple=True)
    pred = torch.cat((corners(x[:, :4])[i], x[i, 5 + cls, None], cls[:, None].float()), 1)
    pred = pred[pred[:, 4].argsort(descending=True)[:30000]]
    offsets = pred[:, 5:6] * 7680
    keep = nms(pred[:, :4] + offsets, pred[:, 4], threshold)
    return pred[keep[:300]]


def native(boxes, shape):
    h, w, gain, dx, dy = shape
    boxes[:, [0, 2]] -= dx
    boxes[:, [1, 3]] -= dy
    boxes /= gain
    boxes[:, ::2].clamp_(0, w)
    boxes[:, 1::2].clamp_(0, h)
    return boxes


def box_iou(labels, predictions):
    a1, a2 = labels.float().unsqueeze(1).chunk(2, 2)
    b1, b2 = predictions.float().unsqueeze(0).chunk(2, 2)
    overlap = (torch.min(a2, b2) - torch.max(a1, b1)).clamp_min(0)
    area = overlap[..., 0] * overlap[..., 1]
    a, b = a2 - a1, b2 - b1
    return area / (a[..., 0] * a[..., 1] + b[..., 0] * b[..., 1] - area + 1e-7)


def image_stats(raw, targets, shape, hw, thresholds):
    pred = postprocess(raw)
    h, w = hw
    boxes = corners(targets[:, 1:] * targets.new_tensor([w, h, w, h]))
    iou = box_iou(native(boxes, shape), native(pred[:, :4], shape))
    same = targets[:, :1] == pred[:, 5]
    correct = np.zeros((len(pred), len(thresholds)), dtype=bool)
    for k, threshold in enumerate(thresholds):
        rows, cols = torch.where((iou >= threshold) & same)
        if len(rows):
            m = torch.stack((rows, cols, iou[rows, cols]), dim=1).cpu().numpy()
            m = m[m[:, 2].argsort()[::-1]]
            m = m[np.unique(m[:, 1], return_index=True)[1]]
            m = m[np.unique(m[:, 0], return_index=True)[1]]
            correct[m[:, 1].astype(int), k] = True
    return correct, pred[:, 4].cpu().numpy(), pred[:, 5].cpu().numpy(), targets[:, 0].cpu().numpy()


def compute_ap(recall, precision):
    recall = np.concatenate(([0.0], recall, [1.0]))
    precision = np.concatenate(([1.0], precision, [0.0]))
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    x = np.linspace(0, 1, 101)
    integrate = np.trapezoid if hasattr(np, 'trapezoid') else np.trapz
    return integrate(np.interp(x, recall, envelope), x)


def summarize(stats, names):
    tp, conf, pred_cls, target_cls = [np.concatenate(parts) for parts in zip(*stats)]
    order = np.argsort(-conf)
    tp, pred_cls = tp[order], pred_cls[order]
    classes, counts = np.unique(target_cls.astype(int), return_counts=True)
    if not len(classes):
        raise ValueError('No ground truth in the selected split')
    ap = np.zeros((len(classes), tp.shape[1]))
    for row, (cls, count) in enumerate(zip(classes, counts)):
        matches = tp[pred_cls == cls]
        if not len(matches):
            continue
        positives = matches.cumsum(0)
        negatives = (1 - matches).cumsum(0)
        recall = positives / (count + 1e-16)
        precision = positives / (positives + negatives)
        for k in range(tp.shape[1]):
            ap[row, k] = compute_ap(recall[:, k], precision[:, k])
    return {'images': len(stats), 'instances': len(target_cls),
            'AP50': {names[int(c)]: float(ap[i, 0]) for i, c in enumerate(classes)},
            'mAP50': float(ap[:, 0].mean()), 'mAP50-95': float(ap.mean(1).mean())}
