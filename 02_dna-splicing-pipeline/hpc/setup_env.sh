#!/bin/bash
# Builds the conda env "dna" on the cluster. Run it once, on the login node (no GPU needed):
#     bash ~/dna-splicing/02_dna-splicing-pipeline/hpc/setup_env.sh
# Safe to run again: it only adds what is missing. Log: ~/dna-splicing/logs/setup_env.log
set -euo pipefail

CONDA_BASE=/storage/modules/packages/anaconda
ENV_NAME=dna
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# torch: the CUDA 12.6 build. It still contains Pascal (sm_60) code, which runs on the GTX 1080 Ti (6.1);
# the CUDA 12.8+ builds dropped Pascal. Its sm_75/sm_86 code covers the RTX 2080/3070 and the L40S (8.9).
TORCH_SPEC="torch==2.14.1"
TORCH_INDEX=https://download.pytorch.org/whl/cu126

source "$CONDA_BASE/etc/profile.d/conda.sh"
if ! conda env list | grep -qE "^${ENV_NAME}[[:space:]]"; then
    # Python only, from conda-forge; everything else comes from pip.
    conda create -y -n "$ENV_NAME" -c conda-forge --override-channels python=3.11
fi
conda activate "$ENV_NAME"

python -m pip install -q --upgrade pip
python -m pip install "$TORCH_SPEC" --index-url "$TORCH_INDEX"
python -m pip install -r "$HERE/requirements-hpc.txt"

echo "---- installed ----"
python - <<'PY'
import sys, torch, transformers, numpy, pandas, sklearn, pyarrow, matplotlib
print("python", sys.version.split()[0], "| torch", torch.__version__, "| CUDA", torch.version.cuda,
      "| transformers", transformers.__version__, "| numpy", numpy.__version__, "| pandas", pandas.__version__,
      "| sklearn", sklearn.__version__, "| pyarrow", pyarrow.__version__, "| matplotlib", matplotlib.__version__)
import re
arch = torch._C._cuda_getArchFlags()
print("GPU code built for:", arch)
# GPU code built for sm_XY runs on any GPU with the same X and a minor version of Y or more.
built = [int(n) for n in re.findall(r"sm_(\d+)", arch)]
runs_on = lambda cc: any(b // 10 == cc // 10 and b % 10 <= cc % 10 for b in built)
for cc, gpu in ((61, "GTX 1080 Ti"), (75, "RTX 2080"), (86, "RTX 3070"), (89, "L40S")):
    assert runs_on(cc), f"this torch build has no code that runs on the {gpu} (compute capability {cc / 10})"
print("has code for: GTX 1080 Ti, RTX 2080, RTX 3070, L40S")
assert transformers.__version__ == "4.49.0"
PY
python -m pip check || true
