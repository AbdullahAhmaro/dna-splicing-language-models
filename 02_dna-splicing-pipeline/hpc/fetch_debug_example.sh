#!/bin/bash
# Copies what scripts/debug_one_example.py needs from the cluster to the laptop (Git Bash, VPN on):
#     bash hpc/fetch_debug_example.sh                     # e3_lora6000 (the default)
#     bash hpc/fetch_debug_example.sh e4_500m_full6000    # another run (its head.pt is 2 GB)
# 1. the run's head.pt (the head, plus the LoRA or fine-tuned DNA-model weights), to the same path
#    under data/emb/ as on the cluster;
# 2. data/debug/<run>/: the genes made by hpc/debug_export.sbatch (run that job first).
# Both land in data/, which git ignores, so model weights never reach the repo.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PIPE="$(dirname "$HERE")"                      # 02_dna-splicing-pipeline/
RUN="${1:-e3_lora6000}"
[[ "$RUN" =~ ^[A-Za-z0-9_.-]+$ ]] || { echo "run name only, e.g. e3_lora6000"; exit 1; }
[ -f "$HERE/config.local" ] || { echo "missing hpc/config.local (copy hpc/config.local.example)"; exit 1; }
source "$HERE/config.local"
TARGET="${HPC_SSH:-$HPC_USER@$HPC_HOST}"
QUIET=(-e bash-completion -e slurm_completion -e 'Missing required source')

HEAD=$(ssh "$TARGET" "cd $HPC_DIR/data && ls emb/*/*/$RUN/head.pt" 2> >(grep -v "${QUIET[@]}" >&2))
[ "$(echo "$HEAD" | wc -l)" -eq 1 ] || { echo "wanted one head.pt for run $RUN, found: $HEAD"; exit 1; }
mkdir -p "$PIPE/data/$(dirname "$HEAD")" "$PIPE/data/debug"
scp -q "$TARGET:$HPC_DIR/data/$HEAD" "$PIPE/data/$HEAD" 2> >(grep -v "${QUIET[@]}" >&2)
scp -r -q "$TARGET:$HPC_DIR/data/debug/$RUN" "$PIPE/data/debug/" 2> >(grep -v "${QUIET[@]}" >&2)
echo "copied to the laptop (git ignores data/):"
( cd "$PIPE" && ls -l "data/$HEAD" && ls -l "data/debug/$RUN" )
