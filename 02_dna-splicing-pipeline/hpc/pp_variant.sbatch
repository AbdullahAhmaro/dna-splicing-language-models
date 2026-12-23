#!/bin/bash
# One variant of the improvements round (docs/EXPERIMENTS.md, "Improvements"), on one GPU:
#   1. scripts/21_per_position.py --no-test   train; the test windows and test genes are NOT scored
#   2. scripts/22_per_position_genes.py --split val   score on the validation genes (chr2)
# Variants are chosen on the validation genes; the test genes are scored only for the final pick
# (hpc/pp_experiment.sbatch configs/<run>.yaml --score-only, then step 22 on the test genes).
# From ~/dna-splicing/02_dna-splicing-pipeline:
#     hpc/submit.sh hpc/pp_variant.sbatch configs/<run>.yaml --smoke     smoke run first
#     hpc/submit.sh hpc/pp_variant.sbatch configs/<run>.yaml             the real run
# Results: ~/dna-splicing/results/<run>[_smoke]/ and <run>_valgenes[_smoke]/. Log: logs/job-<id>.out
#SBATCH --job-name=pp-variant
#SBATCH --partition=l40s
#SBATCH --gpus=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=2-00:00:00
#SBATCH --output=/home/%u/dna-splicing/logs/job-%j.out

set -euo pipefail
# The login node's limit on virtual memory (2 GB, since 23 Dec 2026) comes into the job as a soft
# limit, and torch cannot load under it ("failed to map segment from shared object"). The hard
# limit on the compute nodes is unlimited, so the job puts its own soft limit back to that.
ulimit -Sv unlimited 2>/dev/null || true
[[ "${1:-}" == *.yaml ]] || { echo "usage: pp_variant.sbatch configs/<run>.yaml [--smoke] [step 21 arguments]"; exit 1; }
CONFIG="$1"; shift
STEP22=()
for a in "$@"; do [ "$a" = "--smoke" ] && STEP22+=(--smoke); done
echo "job $SLURM_JOB_ID on $(hostname), partition $SLURM_JOB_PARTITION, $(date '+%Y-%m-%d %H:%M'), config $CONFIG, arguments: $*"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
source /storage/modules/packages/anaconda/etc/profile.d/conda.sh
set +u; conda activate dna; set -u
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export TOKENIZERS_PARALLELISM=false
cd "$HOME/dna-splicing/02_dna-splicing-pipeline"
export DNA_RESULTS_DIR="$HOME/dna-splicing/results"
echo "code: $(git log -1 --format='%h %s')"
echo "=== step 21: train, no test scoring ($(date '+%H:%M'))"
python -u scripts/21_per_position.py --config "$CONFIG" --no-test "$@"
echo "=== step 22: the validation genes, chr2 ($(date '+%H:%M'))"
python -u scripts/22_per_position_genes.py --config "$CONFIG" --split val ${STEP22[@]+"${STEP22[@]}"}
echo "finished $(date '+%Y-%m-%d %H:%M')"
