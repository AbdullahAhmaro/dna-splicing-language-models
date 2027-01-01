#!/bin/bash
# The gene shares of the learning-curve test, counted on the train data
# (scripts/32_gene_shares.py; docs/EXPERIMENTS.md, "Learning-curve test"). No model, no GPU work:
# it makes step 21's own draw of 25% and 50% of the train genes and counts their windows.
# About a minute.
# From ~/dna-splicing/02_dna-splicing-pipeline:
#     hpc/submit.sh hpc/gene_shares.sbatch
#     hpc/submit.sh -p rtx3070 hpc/gene_shares.sbatch      if the rtx1080 nodes are full
# Results: ~/dna-splicing/results/lc_gene_shares/{shares.json,report.md} (seed 0);
#          with --seed 1: ~/dna-splicing/results/lc_gene_shares_s1/
# Log: ~/dna-splicing/logs/job-<job id>.out
#SBATCH --job-name=gene-shares
#SBATCH --partition=rtx1080
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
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
cd "$HOME/dna-splicing/02_dna-splicing-pipeline"          # the git clone's pipeline folder
export DNA_RESULTS_DIR="$HOME/dna-splicing/results"       # results stay outside the clone (hpc/README.md)
echo "code: $(git log -1 --format='%h %s')"
python -u scripts/32_gene_shares.py "$@"
echo "finished $(date '+%Y-%m-%d %H:%M')"
