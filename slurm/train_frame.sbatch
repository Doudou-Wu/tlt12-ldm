#!/bin/bash
#SBATCH --job-name=frame
#SBATCH --partition=main
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --output=outputs/slurm/%x_%j.out

set -euo pipefail

CONFIG=${1:-configs/frame.yaml}
NGPU=${SLURM_GPUS_ON_NODE:-2}

cd /tachyon/groups/gzenke/wudoud/projects/tlt12-ldm
source .venv/bin/activate

echo "config=$CONFIG gpus=$NGPU host=$(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv

# GPU peer-to-peer hangs on some nodes (e.g. pcl1005); route NCCL traffic through host memory.
export NCCL_P2P_DISABLE=1
torchrun --standalone --nproc_per_node="$NGPU" scripts/train_frame.py --config "$CONFIG" --resume