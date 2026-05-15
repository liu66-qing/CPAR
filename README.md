# CPAR-MedSeg: Cross-Prompt Agreement Regularization for Medical Image Segmentation

A training principle that enforces consistent predictions across point, box, and text prompts for the same anatomical target in medical image segmentation.

## Key Idea

When the same anatomical target is described by a click, a box, or a sentence, the resulting segmentation masks should agree. We enforce this agreement as a regularization loss (CPAR), improving worst-case prompt robustness and label efficiency.

## Architecture

- nnUNet-style 3D encoder-decoder (intentionally simple)
- Shared Prompt Tokenizer: maps point/box/text → uniform constraint tokens
- Cross-attention prompt fusion at bottleneck + FiLM conditioning in decoder
- One-target binary segmentation per forward pass

## Quick Start

```bash
# Install
pip install -r requirements.txt

# Prepare data
bash scripts/prepare_data.sh /data/medical

# Run Block 1 (Base vs CPAR)
bash scripts/run_block1.sh
```

## Project Structure

```
CPAR-MedSeg/
├── src/
│   ├── model.py           # CPARSegModel (encoder-decoder + prompt fusion)
│   ├── loss.py            # SegmentationLoss + CPARLoss (JS divergence)
│   ├── prompt_tokenizer.py # SharedPromptTokenizer (point/box/text → tokens)
│   └── dataset.py         # MedSegDataset + PromptGenerator
├── configs/               # Experiment configurations
├── scripts/               # Launch scripts
├── train.py               # Main training loop
└── requirements.txt
```

## Experiments

| Block | Purpose | Status |
|-------|---------|--------|
| 1 | Base vs CPAR ablation | Ready |
| 2 | Label efficiency (5/10/25/100%) | Ready |
| 3 | Prompt noise robustness | Ready |
| 4 | Failure analysis | Ready |
| 5 | Backbone agnosticity | Optional |

## Citation

Paper in preparation. Target: MICCAI 2026.
