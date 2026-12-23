#!/bin/bash
#SBATCH --cpus-per-task=24
#SBATCH --mem=32G
#SBATCH --time=00:30:00
# Portable launcher for a new run with independently obtained raw data.
# Submit from the repository root after activating the analysis environment.
set -euo pipefail
source hpc/env.sh
: "${PROJECT_ROOT:?Set PROJECT_ROOT to the external project directory}"
python -B hpc/e22_link.py --self-test
exec python -Bu hpc/e22_link.py "$PROJECT_ROOT" --jobs "${SLURM_CPUS_PER_TASK:-1}"
