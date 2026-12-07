#!/bin/bash
#SBATCH --output=fine_tuning_%j.out
#SBATCH --error=fine_tuning_%j.err
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:L40s:1

set -e
IMAGE="${PA5_IMAGE:-pa5.sif}"

# Fill in these settings from the handout before submitting this script.
SEED="101"
MAX_TRAIN_SAMPLES="2000"
MAX_TEST_SAMPLES="200"

echo "Using Apptainer image: $IMAGE"
# --nv gives the container the GPU. /data holds the course files.
apptainer exec --nv --bind /data "$IMAGE" /usr/local/bin/python3 -E -s main.py \
  --device cuda \
  --seed "$SEED" \
  --max-train-samples "$MAX_TRAIN_SAMPLES" \
  --max-test-samples "$MAX_TEST_SAMPLES" \
  "$@"
echo "Job finished at: $(date)"
