#!/bin/bash
# Copies one results folder back from the cluster to the laptop's results/, from the laptop:
#     bash hpc/fetch_results.sh split_80_20          # ~/dna-splicing/results/split_80_20/ -> results/split_80_20/
#     bash hpc/fetch_results.sh split_80_20 -n       # dry run
# Files already on the laptop are overwritten by the cluster's copy; nothing is deleted.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PIPE="$(dirname "$HERE")"                      # 02_dna-splicing-pipeline/
[ $# -ge 1 ] || { echo "usage: bash hpc/fetch_results.sh <folder in results/> [rsync options]"; exit 1; }
RUN="${1%/}"; shift
[[ "$RUN" =~ ^[A-Za-z0-9_.-]+$ ]] || { echo "folder name only, e.g. split_80_20"; exit 1; }
[ -f "$HERE/config.local" ] || { echo "missing hpc/config.local (copy hpc/config.local.example)"; exit 1; }
source "$HERE/config.local"
TARGET="${HPC_SSH:-$HPC_USER@$HPC_HOST}"
mkdir -p "$PIPE/results/$RUN"
rsync -av "$@" "$TARGET:$HPC_DIR/results/$RUN/" "$PIPE/results/$RUN/"
