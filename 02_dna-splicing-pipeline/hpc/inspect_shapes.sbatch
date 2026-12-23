#!/bin/bash
# Every shape of a trained per-position model on one real test window: scripts/inspect_shapes.py
# --per-position (docs/INPUT_OUTPUT.md, section 4b). Writes no files; the output is the log.
# From ~/dna-splicing/02_dna-splicing-pipeline:
#     hpc/submit.sh hpc/inspect_shapes.sbatch --per-position                  the best model (E4)
#     hpc/submit.sh hpc/inspect_shapes.sbatch --per-position e2_unet6000      another step-21 run
# Log: ~/dna-splicing/logs/job-<job id>.out. A few minutes on one GPU (mostly loading the model).
#SBATCH --job-name=inspect
#SBATCH --partition=l40s
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=/home/%u/dna-splicing/logs/job-%j.out

set -euo pipefail
# The login node's limit on virtual memory (2 GB, since 23 Dec 2026) comes into the job as a soft
# limit, and torch cannot load under it ("failed to map segment from shared object"). The hard
# limit on the compute nodes is unlimited, so the job puts its own soft limit back to that.
ulimit -Sv unlimited 2>/dev/null || true
echo "job $SLURM_JOB_ID on $(hostname), $(date '+%Y-%m-%d %H:%M'), arguments: $*"
source /storage/modules/packages/anaconda/etc/profile.d/conda.sh
set +u; conda activate dna; set -u
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export TOKENIZERS_PARALLELISM=false
cd "$HOME/dna-splicing/02_dna-splicing-pipeline"
export DNA_RESULTS_DIR="$HOME/dna-splicing/results"
echo "code: $(git log -1 --format='%h %s')"
python -u scripts/inspect_shapes.py "$@"
echo "finished $(date '+%Y-%m-%d %H:%M')"
