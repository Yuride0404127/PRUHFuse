"""From IVIF_Downstream/Segmentation/ivif_seg/evaluate.py."""
import numpy as np


def metrics_from_confusion(confusion, classes):
    confusion = np.asarray(confusion, dtype=np.float64)
    true = confusion.sum(axis=1)
    predicted = confusion.sum(axis=0)
    correct = np.diag(confusion)
    union = true + predicted - correct
    def divide(top, bottom):
        return np.divide(top, bottom, out=np.full_like(top, np.nan), where=bottom > 0)
    iou, recall, precision = divide(correct, union), divide(correct, true), divide(correct, predicted)
    def scalar(value):
        return float(value) if np.isfinite(value) else None
    def mean(values):
        return scalar(np.nanmean(values)) if np.isfinite(values).any() else None
    return {'mIoU': mean(iou), 'mIoU_without_background': mean(iou[1:]),
            'mAcc': mean(recall), 'pixel_accuracy': scalar(correct.sum() / true.sum()) if true.sum() else None,
            'per_class': [{'id': i, 'name': name, 'IoU': scalar(iou[i]),
                           'accuracy': scalar(recall[i]), 'precision': scalar(precision[i]),
                           'pixels': int(true[i])} for i, name in enumerate(classes)],
            'metric_policy': 'Ignore GT=255; include class 0 in mIoU; absent union -> null, excluded from mean.'}
