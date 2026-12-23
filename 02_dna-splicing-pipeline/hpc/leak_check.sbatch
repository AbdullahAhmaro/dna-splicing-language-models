#!/bin/bash
# Verification V4: test genes that are near-copies of training genes (scripts/27_leak_check.py).
# CPU only (minimap2 and MMseqs2 from the env "tools", hpc/setup_tools_env.sh); runs on an RTX 3070 node so
# the L40S cards stay free. From ~/dna-splicing/02_dna-splicing-pipeline:
#     hpc/submit.sh hpc/leak_check.sbatch
# Results: ~/dna-splicing/results/v4_leak/. Log: ~/dna-splicing/logs/job-<id>.out
#SBATCH --job-name=v4-leak
#SBATCH --partition=rtx3070
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=28G
#SBATCH --time=12:00:00
#SBATCH --output=/home/%u/dna-splicing/logs/job-%j.out

set -euo pipefail
# The login node's limit on virtual memory (2 GB, since 23 Dec 2026) comes into the job as a soft
# limit, and torch cannot load under it ("failed to map segment from shared object"). The hard
# limit on the compute nodes is unlimited, so the job puts its own soft limit back to that.
ulimit -Sv unlimited 2>/dev/null || true
echo "job $SLURM_JOB_ID on $(hostname), $(date '+%Y-%m-%d %H:%M'), arguments: $*"
source /storage/modules/packages/anaconda/etc/profile.d/conda.sh
set +u; conda activate dna; set -u
cd "$HOME/dna-splicing/02_dna-splicing-pipeline"
export DNA_RESULTS_DIR="$HOME/dna-splicing/results"
echo "code: $(git log -1 --format='%h %s')"
MM="$HOME/.conda/envs/tools/bin/minimap2"
VERSION="$("$MM" --version)"
echo "minimap2 $VERSION"
python -u scripts/27_leak_check.py prepare
for kind in mrna region; do
    echo "=== minimap2 $kind ($(date '+%H:%M'))"
    "$MM" -x map-ont -c -t "$SLURM_CPUS_PER_TASK" \
        data/v4_leak/train_$kind.fa data/v4_leak/test_$kind.fa > data/v4_leak/$kind.paf
    echo "$(wc -l < data/v4_leak/$kind.paf) alignments"
done
# a second, more sensitive search of the mRNAs (MMseqs2, nucleotide), to check that minimap2 misses
# no paralog near the 80% line
MS="$HOME/.conda/envs/tools/bin/mmseqs"
echo "=== mmseqs2 mrna, version $("$MS" version) ($(date '+%H:%M'))"
rm -rf data/v4_leak/mmseqs_tmp
"$MS" easy-search data/v4_leak/test_mrna.fa data/v4_leak/train_mrna.fa data/v4_leak/mrna_mmseqs.m8 \
    data/v4_leak/mmseqs_tmp --search-type 3 --threads "$SLURM_CPUS_PER_TASK" -v 1 \
    --format-output "query,target,fident,qcov,alnlen,qlen"
echo "$(wc -l < data/v4_leak/mrna_mmseqs.m8) alignments"
python -u scripts/27_leak_check.py score --minimap2 "$VERSION" --mmseqs "$("$MS" version)"
echo "finished $(date '+%Y-%m-%d %H:%M')"
