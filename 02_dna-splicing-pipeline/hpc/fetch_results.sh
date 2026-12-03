#!/bin/bash
# Copies one results folder back from the cluster to the laptop's results/, from the laptop (Git Bash):
#     bash hpc/fetch_results.sh split_80_20          # ~/dna-splicing/results/split_80_20/ -> results/split_80_20/
#     bash hpc/fetch_results.sh split_80_20 -n       # dry run: only list the files on the cluster
# Files already on the laptop are overwritten by the cluster's copy; nothing is deleted.
# Uses scp (Windows has no rsync). Model weights (*.pt) come too, but .gitignore keeps them out of git.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PIPE="$(dirname "$HERE")"                      # 02_dna-splicing-pipeline/
[ $# -ge 1 ] || { echo "usage: bash hpc/fetch_results.sh <folder in results/> [-n]"; exit 1; }
RUN="${1%/}"
[[ "$RUN" =~ ^[A-Za-z0-9_.-]+$ ]] || { echo "folder name only, e.g. split_80_20"; exit 1; }
[ -f "$HERE/config.local" ] || { echo "missing hpc/config.local (copy hpc/config.local.example)"; exit 1; }
source "$HERE/config.local"
TARGET="${HPC_SSH:-$HPC_USER@$HPC_HOST}"
QUIET=(-e bash-completion -e slurm_completion -e 'Missing required source')

if [ "${2:-}" = "-n" ]; then
    ssh "$TARGET" "cd $HPC_DIR/results && find $RUN -type f | sort" 2> >(grep -v "${QUIET[@]}" >&2)
    exit 0
fi
mkdir -p "$PIPE/results"
scp -r -q "$TARGET:$HPC_DIR/results/$RUN" "$PIPE/results/" 2> >(grep -v "${QUIET[@]}" >&2)
echo "copied to results/$RUN/:"
( cd "$PIPE/results" && find "$RUN" -type f | sort )
