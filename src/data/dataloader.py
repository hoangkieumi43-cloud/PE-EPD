"""Dataset and data pipeline for PE-EPD.

Reads medical images through text-file lists (*.flist), performs center crop
and resize to 512x512, and yields (image, mask) pairs. Masks may be generated
on the fly (random block / center) or loaded from an external mask list.
"""

import glob
import os

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from torchvision.transforms import functional as F


class Dataset(torch.utils.data.Dataset):
    """Image dataset driven by .flist text files.

    Args:
        flist: path to a .flist file, a directory of images, or a list of paths.
        mask_flist: optional path to an external mask .flist / directory.
        input_size: square crop/resize size (paper: 512).
        mask_type: mask strategy:
            1 = random block, 2 = center block, 3 = external,
            5 = random (block | external), 7 = free-form stroke.
        augment: whether to apply training augmentation.
        training: training mode flag (affects masking randomness).
    """

    def __init__(self, flist, mask_flist=None, input_size=512, mask_type=3,
                 augment=True, training=True):
        super().__init__()
        self.augment = augment
        self.training = training
        self.input_size = input_size
        self.mask_type = mask_type

        self.data = self._load_flist(flist)
        self.mask_data = self._load_flist(mask_flist) if mask_flist else []

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        img = self._load_image(self.data[index])
        img = self._resize(img, self.input_size, self.input_size, center_crop=True)
        mask = self._load_mask(img, index)
        return self._to_tensor(img), self._to_tensor(mask)

    # --- I/O helpers ---

    def _load_image(self, path):
        # imageio.imread replacement using cv2 (grayscale medical images).
        img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if img is None:
            raise FileNotFoundError(f"Cannot read image: {path}")
        if img.ndim == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return img

    def _load_flist(self, flist):
        if flist is None:
            return []
        if isinstance(flist, list):
            return flist
        if isinstance(flist, str):
            if os.path.isdir(flist):
                files = (glob.glob(os.path.join(flist, '*.jpg'))
                         + glob.glob(os.path.join(flist, '*.png')))
                return sorted(files)
            if os.path.isfile(flist):
                try:
                    return np.genfromtxt(flist, dtype=str, encoding='utf-8').tolist()
                except Exception as e:
                    print(e)
                    return [flist]
        return []

    def _resize(self, img, height, width, center_crop=True):
        imgh, imgw = img.shape[:2]
        if center_crop and imgh != imgw:
            side = min(imgh, imgw)
            j = (imgh - side) // 2
            i = (imgw - side) // 2
            img = img[j:j + side, i:i + side, ...]
        return np.array(Image.fromarray(img).resize((height, width)))

    def _to_tensor(self, img):
        return F.to_tensor(Image.fromarray(img)).float()

    # --- Mask helpers ---

    def _load_mask(self, img, index):
        imgh, imgw = img.shape[:2]
        mtype = self.mask_type

        if mtype == 5:
            mtype = 0 if np.random.uniform(0, 1) >= 0.5 else 4
        if mtype == 4:
            mtype = 1 if np.random.binomial(1, 0.5) == 1 else 3

        if mtype == 1:  # random block
            return _create_mask(imgw, imgh, imgw // 2, imgh // 2)
        if mtype == 2:  # center block
            return _create_mask(imgw, imgh, imgw // 2, imgh // 2,
                                x=imgw // 4, y=imgh // 4)
        if mtype == 3:  # external mask
            if len(self.mask_data) == 0:
                return _create_mask(imgw, imgh, imgw // 2, imgh // 2)
            idx = np.random.randint(0, len(self.mask_data))
            mask = self._resize(self._load_image(self.mask_data[idx]), imgh, imgw)
            return (mask > 0).astype(np.uint8) * 255
        if mtype == 7:  # free-form stroke
            mask = 1 - _generate_stroke_mask([imgh, imgw])
            mask = (mask > 0).astype(np.uint8) * 255
            return self._resize(mask, imgh, imgw, center_crop=False)

        return _create_mask(imgw, imgh, imgw // 2, imgh // 2)


def build_loader(dataset, batch_size, num_workers=4, shuffle=True,
                 drop_last=True):
    """Build a DataLoader with sensible defaults for multi-GPU training."""
    return DataLoader(dataset, batch_size=batch_size, num_workers=num_workers,
                      shuffle=shuffle, drop_last=drop_last)


def _create_mask(width, height, mask_width, mask_height, x=None, y=None):
    mask = np.zeros((height, width))
    mask_x = x if x is not None else np.random.randint(0, width - mask_width)
    mask_y = y if y is not None else np.random.randint(0, height - mask_height)
    mask[mask_y:mask_y + mask_height, mask_x:mask_x + mask_width] = 1
    return mask


def _generate_stroke_mask(im_size, max_parts=15, max_vertex=25,
                          max_length=100, max_brush_width=24, max_angle=360):
    mask = np.zeros((im_size[0], im_size[1], 1), dtype=np.float32)
    parts = np.random.randint(1, max_parts)
    for _ in range(parts):
        mask = mask + _np_free_form_mask(max_vertex, max_length, max_brush_width,
                                         max_angle, im_size[0], im_size[1])
    return np.minimum(mask, 1.0)


def _np_free_form_mask(max_vertex, max_length, max_brush_width, max_angle, h, w):
    mask = np.zeros((h, w, 1), np.float32)
    num_vertex = np.random.randint(max_vertex + 1)
    start_y = np.random.randint(h)
    start_x = np.random.randint(w)
    brush_width = 0
    for _ in range(num_vertex):
        angle = np.random.randint(max_angle + 1) / 360.0 * 2 * np.pi
        if _ % 2 == 0:
            angle = 2 * np.pi - angle
        length = np.random.randint(max_length + 1)
        brush_width = np.random.randint(10, max_brush_width + 1) // 2 * 2
        next_y = int(np.clip(start_y + length * np.cos(angle), 0, h - 1))
        next_x = int(np.clip(start_x + length * np.sin(angle), 0, w - 1))
        cv2.line(mask, (start_x, start_y), (next_x, next_y), 1, brush_width)
        cv2.circle(mask, (start_x, start_y), brush_width // 2, 2)
        start_y, start_x = next_y, next_x
    cv2.circle(mask, (start_x, start_y), brush_width // 2, 2)
    return mask
