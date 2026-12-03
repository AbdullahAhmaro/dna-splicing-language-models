#!/bin/bash
# sbatch, plus an email when the job ends or fails. Use it in place of sbatch, from
# ~/dna-splicing/02_dna-splicing-pipeline:
#     hpc/submit.sh hpc/gpu_test.sbatch
#     hpc/submit.sh -p l40s hpc/genome_nt2500m.sbatch --full
# The address is HPC_MAIL in hpc/config.local (git-ignored; hpc/sync_to_hpc.sh copies it to the
# cluster), so it never appears in the repo. Without HPC_MAIL the job is submitted without emails.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HPC_MAIL=""
if [ -f "$HERE/config.local" ]; then
    source "$HERE/config.local"
fi
if [ -n "${HPC_MAIL:-}" ]; then
    exec sbatch --mail-user="$HPC_MAIL" --mail-type=END,FAIL "$@"
fi
echo "note: no HPC_MAIL in hpc/config.local, so this job sends no email" >&2
exec sbatch "$@"
