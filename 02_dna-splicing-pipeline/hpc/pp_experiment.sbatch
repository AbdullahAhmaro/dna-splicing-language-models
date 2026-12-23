#!/bin/bash
# One per-position experiment (docs/EXPERIMENTS.md), start to end, on one GPU:
#   1. scripts/21_per_position.py   train the head, score the test windows and the 15 genes
#   2. scripts/22_per_position_genes.py   score the kept head on all MANE genes of the test chromosomes
# From ~/dna-splicing/02_dna-splicing-pipeline, with the run's config file (configs/<run>.yaml):
#     hpc/submit.sh hpc/pp_experiment.sbatch configs/<run>.yaml --smoke     smoke run first
#     hpc/submit.sh hpc/pp_experiment.sbatch configs/<run>.yaml             the real run
# Arguments after the config file go to step 21 and override the file (--run also goes to step 22).
# The runs before the config files gave the settings one by one, which still works:
#     hpc/submit.sh hpc/pp_experiment.sbatch <run> <data> [--smoke] [step 21 arguments]
# e.g. hpc/submit.sh hpc/pp_experiment.sbatch e1_ctx6000 per_position_tiled6000_80_20 \
#          --epoch-bases 178279200 --val-bases 19197600 --min-delta 0
# The run name names the results folders, so each run keeps its own: ~/dna-splicing/results/<run>[_smoke]/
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
# The login node's limit on virtual memory (2 GB, since 23 Dec 2026) comes into the job as a soft
# limit, and torch cannot load under it ("failed to map segment from shared object"). The hard
# limit on the compute nodes is unlimited, so the job puts its own soft limit back to that.
ulimit -Sv unlimited 2>/dev/null || true
[ $# -ge 1 ] || { echo "usage: pp_experiment.sbatch configs/<run>.yaml [step 21 arguments]  (or <run> <data> [...])"; exit 1; }
if [[ "$1" == *.yaml ]]; then                 # the run's config file
    SETTINGS=(--config "$1"); shift
    WHAT="config ${SETTINGS[1]}"
else                                          # <run> <data>, the settings one by one
    [ $# -ge 2 ] || { echo "usage: pp_experiment.sbatch <run> <data> [step 21 arguments]"; exit 1; }
    SETTINGS=(--run "$1" --data "$2"); shift 2
    WHAT="run ${SETTINGS[1]}, data ${SETTINGS[3]}"
fi
STEP22=()                                     # what step 22 needs of step 21's arguments
PREV=""
for a in "$@"; do
    [ "$a" = "--smoke" ] && STEP22+=(--smoke)
    [ "$PREV" = "--run" ] && STEP22+=(--run "$a")
    PREV="$a"
done
echo "job $SLURM_JOB_ID on $(hostname), partition $SLURM_JOB_PARTITION, $(date '+%Y-%m-%d %H:%M'), $WHAT, arguments: $*"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

source /storage/modules/packages/anaconda/etc/profile.d/conda.sh
set +u; conda activate dna; set -u

export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export TOKENIZERS_PARALLELISM=false
cd "$HOME/dna-splicing/02_dna-splicing-pipeline"          # the git clone's pipeline folder
export DNA_RESULTS_DIR="$HOME/dna-splicing/results"       # results stay outside the clone (hpc/README.md)
echo "code: $(git log -1 --format='%h %s')"
echo "=== step 21: train and score ($(date '+%H:%M'))"
python -u scripts/21_per_position.py "${SETTINGS[@]}" "$@"
echo "=== step 22: all MANE genes of the test chromosomes ($(date '+%H:%M'))"
python -u scripts/22_per_position_genes.py "${SETTINGS[@]}" ${STEP22[@]+"${STEP22[@]}"}
echo "finished $(date '+%Y-%m-%d %H:%M')"
