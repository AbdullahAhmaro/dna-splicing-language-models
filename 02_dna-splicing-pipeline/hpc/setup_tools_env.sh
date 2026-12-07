#!/bin/bash
# Builds the conda env "tools" on the cluster: minimap2 and MMseqs2, for verification V4 (the leak check,
# scripts/27_leak_check.py, hpc/leak_check.sbatch). Run it once, on the login node:
#     bash ~/dna-splicing/02_dna-splicing-pipeline/hpc/setup_tools_env.sh
set -euo pipefail
CONDA_BASE=/storage/modules/packages/anaconda
source "$CONDA_BASE/etc/profile.d/conda.sh"
if ! conda env list | grep -qE "^tools[[:space:]]"; then
    conda create -y -n tools -c conda-forge -c bioconda --override-channels "minimap2>=2.28"   # the version used is written to the log and the report
fi
conda activate tools
command -v mmseqs >/dev/null || conda install -y -c conda-forge -c bioconda --override-channels mmseqs2
minimap2 --version
mmseqs version
