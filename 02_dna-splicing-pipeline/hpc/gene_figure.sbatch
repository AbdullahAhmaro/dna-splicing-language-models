#!/bin/bash
# One gene, scored by several trained per-position models, as one figure (scripts/23_gene_figure.py).
# From ~/dna-splicing/02_dna-splicing-pipeline:
#     hpc/submit.sh hpc/gene_figure.sbatch --gene ZNF512B \
#         --runs per_position_80_20/per_position=E0 per_position_tiled6000_80_20/e2_unet6000=E2
# Writes ~/dna-splicing/results/figures/gene_<GENE>.png and .json. A few minutes on one GPU.
#SBATCH --job-name=gene-fig
#SBATCH --partition=l40s
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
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
python -u scripts/23_gene_figure.py "$@"
echo "finished $(date '+%Y-%m-%d %H:%M')"
