"""Joint training / testing entry point for PSN + HPMP.

Reference setup (paper): PyTorch 2.1.0, 4 x A100, Adam, batch 24,
150,000 iterations, PSN lr 1e-5 / HPMP lr 1e-4 with multi-step decay,
decoupled optimization of PSN and HPMP.

Usage (entry point being organized):
    python -m src.trainer.train --mode train
    python -m src.trainer.train --mode test --resume_pred <hpmp.pth> --resume_mask <psn.pth>
"""

import argparse


def main():
    parser = argparse.ArgumentParser(description="PE-EPD joint training / testing")
    parser.add_argument('--mode', type=str, default='train', choices=['train', 'test'])
    parser.add_argument('--resume_pred', type=str, default=None, help='HPMP checkpoint path')
    parser.add_argument('--resume_mask', type=str, default=None, help='PSN checkpoint path')
    args = parser.parse_args()

    # The training/evaluation pipeline is being organized for release.
    print("PE-EPD training pipeline: being organized for release.")


if __name__ == "__main__":
    main()
