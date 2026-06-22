"""Build a .flist file by scanning a directory for images.

A .flist is a plain text file with one image path per line, used by the
PE-EPD dataloader.

Usage:
    python -m scripts.flist --path /data/public3/train --output flist/public3_train.flist
"""

import argparse
import os

import numpy as np

_IMG_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}


def collect_images(root):
    images = []
    for dirpath, _, files in os.walk(root):
        for name in files:
            if os.path.splitext(name)[1].lower() in _IMG_EXTS:
                images.append(os.path.join(dirpath, name))
    return sorted(images)


def main():
    parser = argparse.ArgumentParser(description="Build a .flist from an image directory")
    parser.add_argument('--path', type=str, required=True, help='input image directory')
    parser.add_argument('--output', type=str, required=True, help='output .flist path')
    args = parser.parse_args()

    images = collect_images(args.path)
    if not images:
        raise RuntimeError(f"No images found under {args.path}")

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    np.savetxt(args.output, images, fmt='%s')
    print(f"Wrote {len(images)} entries to {args.output}")


if __name__ == "__main__":
    main()
