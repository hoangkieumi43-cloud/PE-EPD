# PE-EPD

**Prediction-Enhanced and Embedding Probability-Driven (PE-EPD) Reversible Privacy Hiding for Secure Multimedia Medical Images Circulation in Internet of Medical Things (IoMT)**

Official PyTorch implementation of PE-EPD, a reversible data hiding (RDH) framework that enables secure circulation of multimedia medical images in IoMT. PE-EPD jointly learns an adaptive embedding-probability map (PSN) and a high-precision masked predictor (HPMP) to achieve high embedding capacity with low distortion, while preserving long-range spatial dependencies of medical images at linear complexity. A DICOM dual-domain strategy offloads auxiliary information to the DICOM metadata, achieving 100% lossless reconstruction with zero pixel-domain overhead for auxiliary data.

## Overview

PE-EPD is composed of three main components, as described in the paper:

- **PSN (Adaptive Position Selection Network).** A U-Net-based network that autonomously extracts deep semantic features and textural nuances to produce a pixel-level embedding probability map. It adaptively selects embedding regions according to the texture characteristics of medical images, avoids key diagnostic regions such as lesion edges, and improves the anti-steganalysis ability of stego images via generative adversarial training with a RED-Net-based discriminator. A dynamic thresholding strategy based on the target rate converts the continuous probability map into a discrete binary mask that defines the reference set and the target set.

- **HPMP (Mamba-based High-Precision Masked Predictor).** A symmetric encoder-decoder network built on the Mamba state-space model that captures long-range anatomical dependencies at linear complexity through a bidirectional serpentine scanning mechanism. It is optimized with a Charbonnier loss combined with a zero-attraction loss, which concentrates the prediction error near zero and thus expands the effective embedding space of prediction-error expansion (PEE).

- **DFEB (Deep Feature Extraction Block).** A multi-scale feature extraction block that introduces the bidirectional serpentine scanning (BSS) mechanism, together with multi-scale position encodings, to preserve complex spatial topological structures during sequence expansion and to enrich spatial awareness.

During training, PSN and HPMP use a decoupled optimization strategy to prevent gradient oscillations and ensure stable convergence. A RED-Net-based discriminator is used within a GAN framework to enhance undetectability.

## Repository Structure

```
PE-EPD/
├── src/
│   ├── data/
│   │   └── dataloader.py            # Dataset, flist parsing, mask generation, transforms
│   ├── networks/
│   │   ├── psn.py                   # PSN: Adaptive Position Selection Network (U-Net)
│   │   ├── hpmp.py                  # HPMP: Mamba-based High-Precision Masked Predictor
│   │   └── dfeb.py                  # DFEB: Deep Feature Extraction Block (with BSS)
│   └── trainer/
│       ├── train.py                 # Joint training / testing entry point
│       ├── train_hpmp.py            # HPMP-only training stage
│       └── train_psn.py             # PSN-only training stage
├── scripts/                         # Mask generation and flist utilities
├── flist/                           # Training/test file lists (*.flist)
└── parameters/                      # Pretrained checkpoints (released separately)
```

> **Note:** This repository hosts the reference implementation accompanying
> our paper and is being organized and refined. Additional components
> (steganalytic discriminator, training/evaluation entry points, data
> utilities) are being cleaned up and will be uploaded in subsequent updates.

## Requirements

- Python 3.8+
- PyTorch 2.1.0 (with CUDA support)
- torchvision
- `mamba_ssm` (Mamba state-space model; install separately from [https://github.com/state-spaces/mamba](https://github.com/state-spaces/mamba))
- opencv-python
- einops
- scipy
- scikit-image
- imageio
- Pillow
- tqdm
- numpy

A typical install (after setting up a CUDA-enabled PyTorch):

```bash
pip install opencv-python einops scipy scikit-image imageio Pillow tqdm numpy
pip install mamba-ssm        # requires a CUDA toolchain; see the Mamba repo for details
```

## Data Preparation

PE-EPD reads images through text-file lists (`*.flist`), where each line is the absolute path of one image. Input images are center-cropped and resized to `512 x 512`. Provide the following lists under `flist/`:

- `public3_train.flist` – training image list
- `public3_test.flist` – test image list
- (optional) `*_mask.*.flist` – external mask lists

### Datasets used in the paper

- **Public set (5,300 samples):** MRI / CT / ultrasound DICOM images collected from The Cancer Imaging Archive (TCIA). TCIA data can be obtained from [https://www.cancerimagingarchive.net/](https://www.cancerimagingarchive.net/) under its own data-usage policies.
- **Private clinical set (2,000 samples):** internal DICOM images collected from a tertiary hospital. This subset is **not** publicly available due to hospital privacy policy and patient-confidentiality requirements.

Please prepare the TCIA subset (or any compatible medical image set) yourself and generate the corresponding `.flist` files. Split reference: train 5,000 / validation 150 / test 150.

## Usage

All commands below assume the working directory is the repository root.

### Training (joint PSN + HPMP)

```bash
python -m src.trainer.train --mode train
```

Reference setup (as reported in the paper):

- Hardware: 4 x NVIDIA A100 GPUs (Ubuntu 20.04)
- Framework: PyTorch 2.1.0
- Optimizer: Adam; batch size 24; 150,000 iterations
- Learning rates: PSN 1e-5, HPMP 1e-4, with multi-step decay
- Losses: Charbonnier + zero-attraction (HPMP); compound adversarial loss (PSN with the RED-Net-based discriminator)
- PSN and HPMP use a decoupled optimization strategy
- Multi-GPU is enabled automatically via `DataParallel` when more than one CUDA device is visible

### Resuming from checkpoints

```bash
python -m src.trainer.train --mode train --resume_pred <hpmp.pth> --resume_mask <psn.pth>
```

### Testing

```bash
python -m src.trainer.train --mode test --resume_pred <hpmp.pth> --resume_mask <psn.pth>
```

Reports Embedding Capacity (EC, bpp), PSNR (dB), SSIM, Relative Contrast Error (RCE), Bit Error Rate (BER), and Detection Error (P_E) over the test set.

### Stage-wise training (optional)

- HPMP-only stage: see `src/trainer/train_hpmp.py`
- PSN-only stage: see `src/trainer/train_psn.py`

## Pretrained Models

Pretrained checkpoints will be released under `parameters/` upon acceptance of the paper.

## Citation

If you find this work useful, please cite:

```bibtex
@article{peepd,
  title   = {Prediction-Enhanced and Embedding Probability-Driven Reversible Privacy Hiding for Secure Multimedia Medical Images Circulation in Internet of Medical Things},
  author  = {Anonymous},
  journal = {To be updated upon acceptance},
  year    = {2026},
  note    = {Code: https://github.com/hoangkieumi43-cloud/PE-EPD}
}
```

> The author list and bibliographic details will be filled in upon acceptance.

## License

This project is licensed under the **GNU General Public License v3.0 (GPL-3.0)**. Any derivative work must be released under the same license. See the `LICENSE` file for details.
