#!/bin/bash
# One per-position experiment (docs/EXPERIMENTS.md), start to end, on one GPU:
#   1. scripts/21_per_position.py   train the head, score the test windows and the 15 genes
#   2. scripts/22_per_position_genes.py   score the kept head on all MANE genes of the test chromosomes
# From ~/dna-splicing/02_dna-splicing-pipeline:
#     hpc/submit.sh hpc/pp_experiment.sbatch <run> <data> --smoke [step 21 arguments]    smoke run first
#     hpc/submit.sh hpc/pp_experiment.sbatch <run> <data> [step 21 arguments]            the real run
# e.g. hpc/submit.sh hpc/pp_experiment.sbatch e1_ctx6000 per_position_tiled6000_80_20 \
#          --epoch-bases 178279200 --val-bases 19197600 --min-delta 0
# <run> names the results folders, so each run keeps its own: ~/dna-splicing/results/<run>[_smoke]/
# (step 21) and ~/dna-splicing/results/<run>_genes[_smoke]/ (step 22). Log: ~/dna-splicing/logs/job-<id>.out
# hpc/submit.sh = sbatch + an email when the job ends or fails. L40S: at most 2 of them at once (shared).
#SBATCH --job-name=pp-exp
#SBATCH --partition=l40s
#SBATCH --gpus=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=2-00:00:00
#SBATCH --output=/home/%u/dna-splicing/logs/job-%j.out

set -euo pipefail
[ $# -ge 2 ] || { echo "usage: pp_experiment.sbatch <run> <data> [step 21 arguments]"; exit 1; }
RUN="$1"; DATA="$2"; shift 2
SMOKE=()
for a in "$@"; do [ "$a" = "--smoke" ] && SMOKE=(--smoke); done
echo "job $SLURM_JOB_ID on $(hostname), partition $SLURM_JOB_PARTITION, $(date '+%Y-%m-%d %H:%M'), run $RUN, data $DATA, arguments: $*"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

source /storage/modules/packages/anaconda/etc/profile.d/conda.sh
set +u; conda activate dna; set -u

export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export TOKENIZERS_PARALLELISM=false
cd "$HOME/dna-splicing/02_dna-splicing-pipeline"          # the git clone's pipeline folder
export DNA_RESULTS_DIR="$HOME/dna-splicing/results"       # results stay outside the clone (hpc/README.md)
echo "code: $(git log -1 --format='%h %s')"
echo "=== step 21: train and score ($(date '+%H:%M'))"
python -u scripts/21_per_position.py --run "$RUN" --data "$DATA" "$@"
echo "=== step 22: all MANE genes of the test chromosomes ($(date '+%H:%M'))"
python -u scripts/22_per_position_genes.py --run "$RUN" --data "$DATA" ${SMOKE[@]+"${SMOKE[@]}"}
echo "finished $(date '+%Y-%m-%d %H:%M')"
