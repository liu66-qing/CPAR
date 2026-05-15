#!/bin/bash
# Launch Block 1 experiments: Base vs CPAR on BTCV
# Decision Gate: if Worst-Prompt Dice improves >= 2 points -> GREEN

set -e

echo "=== CPAR-MedSeg: Block 1 Experiments ==="
echo "GPU 0: Base (no CPAR) - BTCV 10%"
echo "GPU 1: CPAR - BTCV 10%"
echo ""

# Run in parallel on different GPUs
python train.py --config configs/base_btcv_10pct.json --gpu 0 &
PID_BASE=$!

python train.py --config configs/cpar_btcv_10pct.json --gpu 1 &
PID_CPAR=$!

echo "Launched: Base (PID=$PID_BASE) on GPU 0, CPAR (PID=$PID_CPAR) on GPU 1"
echo "Monitor with: tail -f checkpoints/*/train.log"

wait $PID_BASE
wait $PID_CPAR

echo ""
echo "=== Block 1 Complete ==="
echo "Check results:"
echo "  cat checkpoints/base_btcv_10pct/metrics.json"
echo "  cat checkpoints/cpar_btcv_10pct/metrics.json"
echo ""
echo "Decision Gate: Worst-Prompt Dice(CPAR) - Worst-Prompt Dice(Base) >= 2 points?"
