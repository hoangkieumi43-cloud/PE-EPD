"""Binarize a probability map (.npz) into a binary mask (.png).

Given a probability map produced by PSN and a target embedding rate rho, this
script selects the top-rho fraction of pixels (highest probability) as the
embedding region and writes the resulting binary mask as a PNG.

Usage:
    python -m scripts.cv_mask --input probmaps/ --output masks/ --rate 0.4
"""

import argparse
import os

import cv2
import numpy as np
from tqdm import tqdm


def prob_to_mask(prob_map, rate):
    """Return a uint8 mask (255 where the top-`rate` pixels are)."""
    if prob_map.ndim == 3:
        prob_map = prob_map.squeeze()
    prob_map = np.nan_to_num(prob_map, nan=0.0, posinf=0.0, neginf=0.0)
    h, w = prob_map.shape
    n_mask = int(h * w * rate)

    flat_idx = np.argsort(prob_map.ravel())  # ascending
    mask = np.zeros(h * w, dtype=np.uint8)
    mask[flat_idx[-n_mask:]] = 255
    return mask.reshape(h, w)


def process_single(npz_path, output_dir, rate, key='prob_map'):
    data = np.load(npz_path)
    if key not in data:
        return False
    mask = prob_to_mask(data[key], rate)
    name = os.path.splitext(os.path.basename(npz_path))[0] + '.png'
    cv2.imwrite(os.path.join(output_dir, name), mask)
    return True


def main():
    parser = argparse.ArgumentParser(description="Convert PSN probability maps to binary masks")
    parser.add_argument('--input', type=str, required=True, help='input .npz directory')
    parser.add_argument('--output', type=str, required=True, help='output mask directory')
    parser.add_argument('--rate', type=float, default=0.4, help='embedding rate (fraction of pixels)')
    parser.add_argument('--key', type=str, default='prob_map', help='key in the .npz')
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)
    files = sorted(f for f in os.listdir(args.input) if f.endswith('.npz'))
    n_ok = 0
    for f in tqdm(files):
        if process_single(os.path.join(args.input, f), args.output, args.rate, args.key):
            n_ok += 1
    print(f"Wrote {n_ok}/{len(files)} masks to {args.output}")


if __name__ == "__main__":
    main()
