#!/bin/bash
# Download and prepare BTCV dataset
# BTCV: https://www.synapse.org/#!Synapse:syn3193805/wiki/217789

set -e

DATA_DIR=${1:-/data/medical}
mkdir -p "$DATA_DIR/btcv/train/images" "$DATA_DIR/btcv/train/labels"
mkdir -p "$DATA_DIR/btcv/val/images" "$DATA_DIR/btcv/val/labels"

echo "=== BTCV Dataset Setup ==="
echo "Please download BTCV from Synapse: https://www.synapse.org/#!Synapse:syn3193805"
echo "Expected structure:"
echo "  $DATA_DIR/btcv/train/images/*.nii.gz"
echo "  $DATA_DIR/btcv/train/labels/*.nii.gz"
echo "  $DATA_DIR/btcv/val/images/*.nii.gz"
echo "  $DATA_DIR/btcv/val/labels/*.nii.gz"
echo ""

# If raw BTCV zip exists, extract and organize
if [ -f "$DATA_DIR/RawData.zip" ]; then
    echo "Found RawData.zip, extracting..."
    cd "$DATA_DIR"
    unzip -q RawData.zip -d btcv_raw/

    # Organize into train/val splits (first 24 train, last 6 val)
    cd btcv_raw/Training/
    for i in $(seq -w 1 24); do
        cp "img/img00${i}.nii.gz" "$DATA_DIR/btcv/train/images/" 2>/dev/null || true
        cp "label/label00${i}.nii.gz" "$DATA_DIR/btcv/train/labels/img00${i}.nii.gz" 2>/dev/null || true
    done
    for i in $(seq -w 25 30); do
        cp "img/img00${i}.nii.gz" "$DATA_DIR/btcv/val/images/" 2>/dev/null || true
        cp "label/label00${i}.nii.gz" "$DATA_DIR/btcv/val/labels/img00${i}.nii.gz" 2>/dev/null || true
    done
    echo "BTCV organized: 24 train, 6 val"
fi

echo ""
echo "=== ACDC Dataset Setup ==="
echo "Please download ACDC from: https://www.creatis.insa-lyon.fr/Challenge/acdc/"
mkdir -p "$DATA_DIR/acdc/train/images" "$DATA_DIR/acdc/train/labels"
mkdir -p "$DATA_DIR/acdc/val/images" "$DATA_DIR/acdc/val/labels"
echo "Expected structure:"
echo "  $DATA_DIR/acdc/train/images/*.nii.gz"
echo "  $DATA_DIR/acdc/train/labels/*.nii.gz"

echo ""
echo "Done. Run training with:"
echo "  python train.py --config configs/base_btcv_10pct.json --gpu 0"
