#!/bin/bash
#SBATCH --job-name=gem5_iot_sweep
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=32
#SBATCH --time=12:00:00
#SBATCH --mem=64G
#SBATCH --output=logs/sweep_%j.out
#SBATCH --error=logs/sweep_%j.err
#SBATCH --partition=compute

# =============================================================================
# scripts/submit_jobs.sh
# SLURM batch submission for gem5 IoT design-space sweep.
# Runs all core × frequency × cache × workload combinations in parallel.
#
# Usage:
#   sbatch scripts/submit_jobs.sh
#   # or for a single workload:
#   sbatch --export=WORKLOAD=fir_filter_m4 scripts/submit_jobs.sh
# =============================================================================

set -euo pipefail

# ---------------------------------------------------------------------------
# Environment setup
# ---------------------------------------------------------------------------
module load gem5/21.0 python/3.8 arm-none-eabi-gcc/10.3

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

export PYTHONPATH="$REPO_DIR:$PYTHONPATH"
mkdir -p logs results/sweep_output

echo "=============================="
echo "  Gem5-ML IoT Sweep"
echo "  Job ID: $SLURM_JOB_ID"
echo "  Node:   $SLURMD_NODENAME"
echo "  Date:   $(date)"
echo "=============================="

# ---------------------------------------------------------------------------
# Build workload binaries (if not already present)
# ---------------------------------------------------------------------------
if [ ! -f workloads/bin/fir_filter_m4 ]; then
    echo "[build] Cross-compiling workload kernels..."
    make -C workloads -j$(nproc)
fi

# ---------------------------------------------------------------------------
# Step 1: Design-space sweep
# ---------------------------------------------------------------------------
echo "[sweep] Starting parameter sweep..."
srun --ntasks=1 python scripts/run_sweeps.py \
    --gem5-bin "$(which gem5.opt)" \
    --cores M0 M3 M4 M7 \
    --freqs 10 50 100 200 \
    --caches 4 16 64 \
    --workloads fir_filter_m4 fir_filter_m0 pid_control_m3 \
                fft_analysis_m4 aes_encrypt_m4 ble_advertising_m0 \
                sensor_fusion_m4 \
    --output results/sweep_output/ \
    --jobs "$SLURM_NTASKS_PER_NODE"

echo "[sweep] Parameter sweep complete."

# ---------------------------------------------------------------------------
# Step 2: Feature extraction
# ---------------------------------------------------------------------------
echo "[extract] Extracting ML features from stats..."
python scripts/extract_features.py \
    --stats-dir results/sweep_output/ \
    --output    results/features.csv

echo "[extract] Feature extraction complete. "
echo "          $(wc -l < results/features.csv) rows written."

# ---------------------------------------------------------------------------
# Step 3: ML model training
# ---------------------------------------------------------------------------
echo "[ml] Training surrogate models..."
python ml/surrogate_models.py \
    --features results/features.csv \
    --output   results/ml_performance.csv

echo "[ml] Energy model..."
python ml/energy_model.py > logs/energy_model_${SLURM_JOB_ID}.txt

echo "[ml] Anomaly detection..."
python ml/anomaly_detection.py \
    --features results/features.csv \
    --output   results/anomaly_results.csv

echo "[ml] Optimization..."
python ml/optimization.py > logs/optimization_${SLURM_JOB_ID}.txt

# ---------------------------------------------------------------------------
# Step 4: Generate figures
# ---------------------------------------------------------------------------
echo "[plot] Generating paper figures..."
python analysis/generate_all_figures.py

echo ""
echo "=============================="
echo "  ALL STEPS COMPLETE"
echo "  Results in: results/"
echo "  Figures in: results/figures/"
echo "  Duration:   ${SECONDS}s"
echo "=============================="

# ---------------------------------------------------------------------------
# Single-workload SE example (for quick testing without SLURM)
# ---------------------------------------------------------------------------
# gem5.opt --outdir=m5out \
#   configs/iot_se.py \
#   --cpu=M4 --cpu-type=TimingSimpleCPU \
#   --freq=100MHz --voltage=1.0 \
#   --cache=16kB --l2_size=64kB \
#   --caches --l2cache \
#   --cmd=workloads/bin/fir_filter_m4
