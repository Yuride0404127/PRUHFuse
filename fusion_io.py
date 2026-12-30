from pathlib import Path
import numpy as np
from PIL import Image
import torch


def tensor_to_uint8_image(tensor):
    if isinstance(tensor, torch.Tensor):
        tensor = tensor.detach().cpu().float().clamp(0, 1).numpy()
    if tensor.ndim == 3:
        tensor = tensor[0]
    return (tensor * 255.0).round().astype(np.uint8)


def reconstruct_rgb_from_ycbcr(fused_y, cb, cr):
    ycbcr = np.stack([fused_y, cb, cr], axis=-1).astype(np.uint8)
    return np.array(Image.fromarray(ycbcr, mode='YCbCr').convert('RGB'))


def save_image(img, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img).save(path)
