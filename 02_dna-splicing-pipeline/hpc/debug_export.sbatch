#!/bin/bash
# A few small test genes, with this GPU's probabilities for them, for the laptop debug script
# (scripts/debug_export.py -> data/debug/<run>/). From ~/dna-splicing/02_dna-splicing-pipeline:
#     hpc/submit.sh hpc/debug_export.sbatch                     e3_lora6000, the default genes
#     hpc/submit.sh hpc/debug_export.sbatch --run e4_500m_full6000
# Then on the laptop: bash hpc/fetch_debug_example.sh. Log: ~/dna-splicing/logs/job-<id>.out.
# A few minutes on one L40S (mostly reading GENCODE).
#SBATCH --job-name=debug-export
#SBATCH --partition=l40s
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=/home/%u/dna-splicing/logs/job-%j.out

set -euo pipefail
echo "job $SLURM_JOB_ID on $(hostname), $(date '+%Y-%m-%d %H:%M'), arguments: $*"
source /storage/modules/packages/anaconda/etc/profile.d/conda.sh
set +u; conda activate dna; set -u
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export TOKENIZERS_PARALLELISM=false
cd "$HOME/dna-splicing/02_dna-splicing-pipeline"
export DNA_RESULTS_DIR="$HOME/dna-splicing/results"
echo "code: $(git log -1 --format='%h %s')"
python -u scripts/debug_export.py "$@"
echo "finished $(date '+%Y-%m-%d %H:%M')"
