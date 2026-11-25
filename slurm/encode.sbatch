#!/bin/bash
#SBATCH --job-name=encode-tlt12
#SBATCH --partition=main
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --array=0-3
#SBATCH --output=outputs/slurm/%x_%A_%a.out

set -euo pipefail

SPLITS=(train val test ood-test)
SPLIT=${SPLITS[$SLURM_ARRAY_TASK_ID]}

cd /tachyon/groups/gzenke/wudoud/projects/tlt12-ldm
source .venv/bin/activate

echo "split=$SPLIT host=$(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv

python scripts/encode_dataset.py \
    --tlt12-root data/TLT12 \
    --split "$SPLIT" \
    --num-workers 10 \
    "$@"