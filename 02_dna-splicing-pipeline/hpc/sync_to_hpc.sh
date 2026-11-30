#!/bin/bash
# Copies the pipeline code, the genome Kaggle package and the ~80/20 chromosome split (with the
# label mapping) to the cluster, from the laptop:
#     bash hpc/sync_to_hpc.sh          # copy
#     bash hpc/sync_to_hpc.sh -n       # dry run: only list what would be copied
# Only the paths listed below are sent; everything else (dna-venv/, the rest of data/, results/,
# .docx files) stays on the laptop. Nothing on the cluster is deleted.
# hpc/config.local is sent too: hpc/submit.sh on the cluster reads the email address from it.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PIPE="$(dirname "$HERE")"                      # 02_dna-splicing-pipeline/
[ -f "$HERE/config.local" ] || { echo "missing hpc/config.local (copy hpc/config.local.example)"; exit 1; }
source "$HERE/config.local"
TARGET="${HPC_SSH:-$HPC_USER@$HPC_HOST}"

rsync -av --prune-empty-dirs "$@" \
    --exclude='__pycache__/' --exclude='*.pyc' --exclude='.ipynb_checkpoints/' \
    --exclude='*.docx' --exclude='dna-venv/' --exclude='*-venv/' \
    --include='/scripts/***' \
    --include='/kaggle/***' \
    --include='/hpc/***' \
    --include='/requirements-frozen.txt' \
    --include='/README_START_HERE.md' \
    --include='/data/' --include='/data/label_info.json' \
    --include='/data/genome/' --include='/data/genome/kaggle_upload/' \
    --include='/data/genome/kaggle_upload/genome-splice-sites/***' \
    --include='/data/genome/splice_sites_genome_80_20/***' \
    --exclude='*' \
    "$PIPE/" "$TARGET:$HPC_DIR/"
