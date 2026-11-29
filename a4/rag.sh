#!/bin/bash

#SBATCH --job-name=rag
#SBATCH --partition=long
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH --output=logs/rag_%j.out
#SBATCH --error=logs/rag_%j.err

set -euo pipefail

# Move to project directory
cd "$HOME/ML4NLP/a4"

# Activate Python environment
source /data/courses/2025_dat450_dit247/venvs/dat450_venv/bin/activate

# Model weights are already cached; avoid network calls from the compute node
# (comment out if the model still needs to be downloaded)
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

# Job info goes to stderr so stdout (logs/rag_<jobid>.out) contains only rag.py output
{
echo "================================"
echo "Starting RAG pipeline"
echo "Node: $(hostname)"
echo "Job ID: $SLURM_JOB_ID"
echo "Start time: $(date)"
echo "================================"

# Verify GPU allocation
nvidia-smi
} >&2

# Run RAG pipeline (stdout -> output file, stderr -> progress/logs)
python -u rag.py "$@"

echo "Finished at: $(date)" >&2
