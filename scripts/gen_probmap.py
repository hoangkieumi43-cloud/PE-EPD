"""Batch-generate PSN probability maps.

Runs the trained PSN over a directory of medical images and saves the
per-image probability map as .npz (key 'prob_map'), which can then be
binarized by `scripts.cv_mask`.

Usage:
    python -m scripts.gen_probmap \
        --input /data/public3/test --output probmaps/ \
        --checkpoint parameters/psn_final.pth
"""

import argparse
import os

import cv2
import numpy as np
import torch
from tqdm import tqdm

from src.networks.psn import PSN


def load_psn(checkpoint, device):
    model = PSN(in_ch=1, ngf=16).to(device)
    state = torch.load(checkpoint, map_location=device)
    # tolerate DataParallel 'module.' prefix
    if any(k.startswith('module.') for k in state):
        state = {k[7:]: v for k, v in state.items()}
    model.load_state_dict(state)
    model.eval()
    return model


@torch.no_grad()
def process_image(model, img_path, device, input_size=512):
    img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {img_path}")
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = cv2.resize(img, (input_size, input_size))
    x = torch.from_numpy(img.astype(np.float32) / 255.0)[None, None].to(device)
    prob = model(x)[0, 0].cpu().numpy()
    return prob


def main():
    parser = argparse.ArgumentParser(description="Batch-generate PSN probability maps")
    parser.add_argument('--input', type=str, required=True, help='input image directory')
    parser.add_argument('--output', type=str, required=True, help='output .npz directory')
    parser.add_argument('--checkpoint', type=str, required=True, help='PSN checkpoint path')
    parser.add_argument('--input_size', type=int, default=512)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = load_psn(args.checkpoint, device)
    os.makedirs(args.output, exist_ok=True)

    exts = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')
    files = sorted(f for f in os.listdir(args.input) if f.lower().endswith(exts))
    for f in tqdm(files):
        prob = process_image(model, os.path.join(args.input, f), device, args.input_size)
        name = os.path.splitext(f)[0] + '.npz'
        np.savez_compressed(os.path.join(args.output, name), prob_map=prob)
    print(f"Wrote {len(files)} probability maps to {args.output}")


if __name__ == "__main__":
    main()
