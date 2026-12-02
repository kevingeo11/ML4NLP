#!/bin/bash
#SBATCH --output=inference_%j.out
#SBATCH --error=inference_%j.err
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:L40s:1

set -e
IMAGE="${PA5_IMAGE:-../pa5.sif}"

# Submit with an instruction. The arguments go to predict.py inside the image.
apptainer exec --nv --bind /data "$IMAGE" /usr/local/bin/python3 -E -s predict.py "$@"
