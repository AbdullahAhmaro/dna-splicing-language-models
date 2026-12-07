#!/bin/bash
# Verification V1: the published SpliceAI on all MANE test genes, scored as step 22
# (scripts/25_spliceai_genes.py, env "spliceai" from hpc/setup_spliceai_env.sh).
# From ~/dna-splicing/02_dna-splicing-pipeline:
#     hpc/submit.sh hpc/spliceai_genes.sbatch --smoke        10 chr21 genes first
#     hpc/submit.sh hpc/spliceai_genes.sbatch                all 3,546 genes
# Results: ~/dna-splicing/results/v1_spliceai_genes[_smoke]/. Log: ~/dna-splicing/logs/job-<id>.out
#SBATCH --job-name=v1-spliceai
#SBATCH --partition=l40s
#SBATCH --gpus=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=1-00:00:00
#SBATCH --output=/home/%u/dna-splicing/logs/job-%j.out

set -euo pipefail
echo "job $SLURM_JOB_ID on $(hostname), partition $SLURM_JOB_PARTITION, $(date '+%Y-%m-%d %H:%M'), arguments: $*"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
source /storage/modules/packages/anaconda/etc/profile.d/conda.sh
set +u; conda activate spliceai; set -u
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export TF_CPP_MIN_LOG_LEVEL=1
cd "$HOME/dna-splicing/02_dna-splicing-pipeline"
export DNA_RESULTS_DIR="$HOME/dna-splicing/results"
echo "code: $(git log -1 --format='%h %s')"
python -u scripts/25_spliceai_genes.py "$@"
echo "finished $(date '+%Y-%m-%d %H:%M')"
