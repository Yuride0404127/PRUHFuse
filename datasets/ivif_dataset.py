from pathlib import Path
import random
import re
import os
import traceback
from typing import Dict, List, Tuple, Optional
import time
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torch.utils.data import get_worker_info
from io import BytesIO

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def natural_key(text: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", text)]


def list_images(folder: str):
    p = Path(folder)
    if not p.exists():
        raise FileNotFoundError(f"Directory not found: {folder}")
    files = [x for x in p.iterdir() if x.is_file() and x.suffix.lower() in IMG_EXTS]
    return sorted(files, key=lambda x: natural_key(x.stem))


def pair_by_stem(vis_dir: str, ir_dir: str) -> List[Tuple[Path, Path]]:
    vis_files = {p.stem: p for p in list_images(vis_dir)}
    ir_files = {p.stem: p for p in list_images(ir_dir)}
    common = sorted(set(vis_files.keys()) & set(ir_files.keys()), key=natural_key)
    if not common:
        raise RuntimeError(f"No matched VIS/IR pairs found between {vis_dir} and {ir_dir}")
    return [(vis_files[k], ir_files[k]) for k in common]


def to_numpy(img: Image.Image) -> np.ndarray:
    return np.array(img)


def normalize_01(arr: np.ndarray) -> np.ndarray:
    arr = arr.astype(np.float32)
    if arr.max() > 1.0:
        arr = arr / 255.0
    return np.clip(arr, 0.0, 1.0)


def rgb_to_gray(arr: np.ndarray) -> np.ndarray:
    if arr.ndim == 2:
        return arr
    if arr.shape[2] == 1:
        return arr[..., 0]
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    return (0.299 * r + 0.587 * g + 0.114 * b).astype(arr.dtype)


def rgb_to_ycbcr(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr)

    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError(f"rgb_to_ycbcr expects HxWx3 RGB, got shape={arr.shape}")

    arr = np.ascontiguousarray(arr[..., :3])

    if arr.dtype == np.uint8:
        rgb = arr.astype(np.float32)
    else:
        rgb = arr.astype(np.float32)
        if rgb.max() <= 1.0:
            rgb *= 255.0
        rgb = np.clip(rgb, 0.0, 255.0)

    r = rgb[..., 0]
    g = rgb[..., 1]
    b = rgb[..., 2]

    y  =  0.299000 * r + 0.587000 * g + 0.114000 * b
    cb = -0.168736 * r - 0.331264 * g + 0.500000 * b + 128.0
    cr =  0.500000 * r - 0.418688 * g - 0.081312 * b + 128.0

    ycbcr = np.stack([y, cb, cr], axis=-1)
    return np.clip(np.rint(ycbcr), 0, 255).astype(np.uint8)


def random_crop_pair(ir: np.ndarray, vis_y: np.ndarray, patch: int):
    h, w = ir.shape
    if h < patch or w < patch:
        pad_h = max(0, patch - h)
        pad_w = max(0, patch - w)
        ir = np.pad(ir, ((0, pad_h), (0, pad_w)), mode='reflect')
        vis_y = np.pad(vis_y, ((0, pad_h), (0, pad_w)), mode='reflect')
        h, w = ir.shape
    top = random.randint(0, h - patch)
    left = random.randint(0, w - patch)
    return ir[top:top+patch, left:left+patch], vis_y[top:top+patch, left:left+patch]


def random_augment_pair(
    ir: np.ndarray,
    vis_y: np.ndarray,
    augmentation: Optional[Dict] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    cfg = augmentation or {}

    if bool(cfg.get('horizontal_flip', False)) and random.random() < 0.5:
        ir = np.flip(ir, axis=1)
        vis_y = np.flip(vis_y, axis=1)
    if bool(cfg.get('vertical_flip', False)) and random.random() < 0.5:
        ir = np.flip(ir, axis=0)
        vis_y = np.flip(vis_y, axis=0)
    if bool(cfg.get('rotate_90', False)):
        rotations = random.randint(0, 3)
        if rotations:
            ir = np.rot90(ir, rotations)
            vis_y = np.rot90(vis_y, rotations)

    gamma_range = cfg.get('gamma_range')
    gamma_probability = float(cfg.get('gamma_probability', 1.0))
    if gamma_range is not None and random.random() < gamma_probability:
        if not isinstance(gamma_range, (list, tuple)) or len(gamma_range) != 2:
            raise ValueError('augmentation.gamma_range must contain [min, max]')
        gamma_min, gamma_max = map(float, gamma_range)
        if gamma_min <= 0.0 or gamma_max < gamma_min:
            raise ValueError('augmentation.gamma_range must satisfy 0 < min <= max')
        gamma_ir = random.uniform(gamma_min, gamma_max)
        gamma_vis = (
            gamma_ir
            if bool(cfg.get('gamma_shared', False))
            else random.uniform(gamma_min, gamma_max)
        )
        ir = np.power(np.clip(ir, 0.0, 1.0), gamma_ir).astype(np.float32)
        vis_y = np.power(np.clip(vis_y, 0.0, 1.0), gamma_vis).astype(np.float32)

    return ir, vis_y

def read_image(path: Path, mode: Optional[str] = None, retries: int = 5, sleep: float = 0.05) -> np.ndarray:
    last_exc = None

    for attempt in range(1, retries + 1):
        try:
            with open(path, "rb") as f:
                data = f.read()

            with Image.open(BytesIO(data)) as img:
                if mode is not None:
                    img = img.convert(mode)
                else:
                    img.load()
                    img = img.copy()

                return np.array(img)

        except Exception as e:
            last_exc = e

            time.sleep(sleep * attempt)

    worker = get_worker_info()
    worker_id = worker.id if worker is not None else "main"
    pid = os.getpid()

    try:
        stat = path.stat()
        stat_msg = (
            f"exists={path.exists()}, "
            f"size={stat.st_size}, "
            f"mtime={stat.st_mtime}"
        )
    except Exception as stat_e:
        stat_msg = f"stat_failed={type(stat_e).__name__}: {stat_e}"

    raise RuntimeError(
        f"Failed to read image after {retries} retries\n"
        f"path={path}\n"
        f"worker_id={worker_id}, pid={pid}\n"
        f"{stat_msg}\n"
        f"original_error={type(last_exc).__name__}: {last_exc}\n"
        f"traceback:\n{traceback.format_exc()}"
    ) from last_exc


class IVIFDataset(Dataset):
    def __init__(
        self,
        vis_dir: str,
        ir_dir: str,
        mode: str = 'train',
        patch_size: Optional[int] = 128,
        augmentation: Optional[Dict] = None,
    ):
        self.mode = mode
        self.patch_size = patch_size
        self.augmentation = dict(augmentation or {})
        self.pairs = pair_by_stem(vis_dir, ir_dir)

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        vis_path, ir_path = self.pairs[idx]
        vis_img = read_image(vis_path)
        ir_img = read_image(ir_path)

        if vis_img.ndim == 3 and vis_img.shape[2] >= 3:
            vis_rgb = vis_img[..., :3]
            vis_ycbcr = rgb_to_ycbcr(vis_rgb)
            vis_y = vis_ycbcr[..., 0]
            vis_cb = vis_ycbcr[..., 1]
            vis_cr = vis_ycbcr[..., 2]
            has_color = True
        else:
            vis_y = vis_img[..., 0] if vis_img.ndim == 3 else vis_img
            vis_cb = vis_y
            vis_cr = vis_y
            has_color = False

        if ir_img.ndim == 3 and ir_img.shape[2] >= 3:
            ir_gray = rgb_to_gray(ir_img[..., :3])
        else:
            ir_gray = ir_img[..., 0] if ir_img.ndim == 3 else ir_img

        ir_gray = normalize_01(ir_gray)
        vis_y = normalize_01(vis_y)

        if self.mode == 'train' and self.patch_size is not None:
            ir_gray, vis_y = random_crop_pair(ir_gray, vis_y, self.patch_size)
        if self.mode == 'train' and self.augmentation:
            ir_gray, vis_y = random_augment_pair(
                ir_gray, vis_y, self.augmentation
            )

        sample = {
            'name': vis_path.stem,
            'ir': torch.from_numpy(np.ascontiguousarray(ir_gray)).unsqueeze(0).float(),
            'vis_y': torch.from_numpy(np.ascontiguousarray(vis_y)).unsqueeze(0).float(),
            'has_color': has_color,
        }

        if self.mode != 'train':
            sample['vis_cb'] = torch.from_numpy(
                np.ascontiguousarray(normalize_01(vis_cb))
            ).unsqueeze(0).float()

            sample['vis_cr'] = torch.from_numpy(
                np.ascontiguousarray(normalize_01(vis_cr))
            ).unsqueeze(0).float()

        return sample


def build_dataloader(
    vis_dir,
    ir_dir,
    mode,
    batch_size,
    num_workers,
    patch_size=None,
    shuffle=None,
    augmentation=None,
):
    ds = IVIFDataset(
        vis_dir,
        ir_dir,
        mode=mode,
        patch_size=patch_size,
        augmentation=augmentation,
    )
    if shuffle is None:
        shuffle = mode == 'train'
    workers = max(0, int(num_workers))
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=(workers > 0) and torch.cuda.is_available(),
        persistent_workers=(workers > 0),
        drop_last=(mode == 'train'),
    )
