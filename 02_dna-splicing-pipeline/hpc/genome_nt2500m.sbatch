#!/bin/bash
# NT 2.5B vs NT-v2 50M on the genome dataset (hpc/genome_nt2500m.py = kaggle/genome_nt2500m.ipynb).
# From ~/dna-splicing/02_dna-splicing-pipeline:
#     hpc/submit.sh --mem=8G hpc/genome_nt2500m.sbatch --smoke     quick test, a few minutes (NT-v2 50M only)
#     hpc/submit.sh hpc/genome_nt2500m.sbatch --full                the real run (both models, every window)
# Add -p <partition> to choose the GPU type, e.g. hpc/submit.sh -p l40s hpc/genome_nt2500m.sbatch --full
# (hpc/submit.sh = sbatch + an email when the job ends or fails; plain sbatch works too, without it.)
# Results: ~/dna-splicing/results/genome_nt2500m_smoke/ or .../genome_nt2500m/
# Log: ~/dna-splicing/logs/job-<job id>.out
#
# Memory: 24G is for the full run (loading the 2.5B weights, then a head on 108,000 x 5,120 vectors);
# the rtx1080 nodes have 30 GB. The SMOKE run needs far less, hence --mem=8G above.
#SBATCH --job-name=genome-nt
#SBATCH --partition=rtx1080
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=2-00:00:00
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

export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"   # the head trains on the CPU: use the cores SLURM gave
export TOKENIZERS_PARALLELISM=false
cd "$HOME/dna-splicing/02_dna-splicing-pipeline"          # the git clone's pipeline folder
python -u hpc/genome_nt2500m.py "$@"
echo "finished $(date '+%Y-%m-%d %H:%M')"
