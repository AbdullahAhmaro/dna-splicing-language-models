#!/bin/bash
# Frozen NT-v2-50M + MLP head on the ~80/20 chromosome split (scripts/20_split_head.py).
# The split (built by scripts/16_genome_dataset.py --name ...) is in ~/dna-splicing/data/ on the
# cluster, outside the git clone. From ~/dna-splicing/02_dna-splicing-pipeline:
#     hpc/submit.sh hpc/split_head.sbatch --smoke     quick test, a few minutes
#     hpc/submit.sh hpc/split_head.sbatch             the real run: embed ~548,000 windows, 3 heads
# (hpc/submit.sh = sbatch + an email when the job ends or fails; plain sbatch works too, without it.)
# Results: ~/dna-splicing/results/split_80_20[_smoke]/   Log: ~/dna-splicing/logs/job-<job id>.out
#
# The GPU embeds the windows; the heads train on the CPU (03's recipe), hence 6 cores.
# Memory: ~6 GB of vectors for the real run; the rtx1080 nodes have 30 GB.
#SBATCH --job-name=split-head
#SBATCH --partition=rtx1080
#SBATCH --gpus=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=20G
#SBATCH --time=12:00:00
#SBATCH --output=/home/%u/dna-splicing/logs/job-%j.out

set -euo pipefail
# The login node's limit on virtual memory (2 GB, since 23 Dec 2026) comes into the job as a soft
# limit, and torch cannot load under it ("failed to map segment from shared object"). The hard
# limit on the compute nodes is unlimited, so the job puts its own soft limit back to that.
ulimit -Sv unlimited 2>/dev/null || true
echo "job $SLURM_JOB_ID on $(hostname), partition $SLURM_JOB_PARTITION, $(date '+%Y-%m-%d %H:%M'), arguments: $*"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

source /storage/modules/packages/anaconda/etc/profile.d/conda.sh
set +u; conda activate dna; set -u

export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"   # the heads train on the CPU: use the cores SLURM gave
export TOKENIZERS_PARALLELISM=false
cd "$HOME/dna-splicing/02_dna-splicing-pipeline"          # the git clone's pipeline folder
export DNA_RESULTS_DIR="$HOME/dna-splicing/results"       # results stay outside the clone (hpc/README.md)
python -u scripts/20_split_head.py "$@"
echo "finished $(date '+%Y-%m-%d %H:%M')"
