#!/bin/bash
# Builds the conda env "spliceai" on the cluster for verification V1 (docs/EXPERIMENTS.md): the
# published SpliceAI (Illumina, Keras models spliceai1-5.h5, 10,000-letter context) on TensorFlow,
# apart from the env "dna" so nothing there changes. Run it once, on the login node:
#     bash ~/dna-splicing/02_dna-splicing-pipeline/hpc/setup_spliceai_env.sh
# Then hpc/spliceai_genes.sbatch runs scripts/25_spliceai_genes.py in it. Safe to run again.
set -euo pipefail

CONDA_BASE=/storage/modules/packages/anaconda
ENV_NAME=spliceai
source "$CONDA_BASE/etc/profile.d/conda.sh"
if ! conda env list | grep -qE "^${ENV_NAME}[[:space:]]"; then
    conda create -y -n "$ENV_NAME" -c conda-forge --override-channels python=3.11
fi
conda activate "$ENV_NAME"
python -m pip install -q --upgrade pip
# TensorFlow 2.15 is the last version whose Keras (2.15) reads SpliceAI's Keras 2 .h5 files
# directly; [and-cuda] brings its CUDA libraries. numpy < 2 for TensorFlow 2.15. matplotlib and
# PyYAML: our pipeline modules (steps 10, 11, 21, 22), which script 25 imports for genes and scoring.
# setuptools < 81: spliceai 1.3.1 still imports pkg_resources, which newer setuptools left out.
python -m pip install "tensorflow[and-cuda]==2.15.1" "spliceai==1.3.1" "numpy<2" "setuptools<81" \
    "matplotlib<3.10" "PyYAML==6.0.3"

echo "---- installed ----"
python - <<'PY'
import sys, numpy, tensorflow as tf, keras, spliceai
from importlib.metadata import version
print("python", sys.version.split()[0], "| tensorflow", tf.__version__, "| keras", keras.__version__,
      "| spliceai", version("spliceai"), "| numpy", numpy.__version__)
PY
