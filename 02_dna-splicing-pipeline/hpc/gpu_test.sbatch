#!/bin/bash
# GPU test: 1 GPU for at most 5 minutes. Shows the GPU, whether PyTorch can use it, and whether
# the GPU node can reach Hugging Face (the models are downloaded from there). From ~/dna-splicing/02_dna-splicing-pipeline:
#     hpc/submit.sh hpc/gpu_test.sbatch            on rtx1080 (the default below)
#     hpc/submit.sh -p l40s hpc/gpu_test.sbatch    on another partition
# (hpc/submit.sh = sbatch + an email when the job ends or fails; plain sbatch works too, without it.)
# Log: ~/dna-splicing/logs/job-<job id>.out
#SBATCH --job-name=gpu-test
#SBATCH --partition=rtx1080
#SBATCH --gpus=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:05:00
#SBATCH --output=/home/%u/dna-splicing/logs/job-%j.out

# The login node's limit on virtual memory (2 GB, since 23 Dec 2026) comes into the job as a soft
# limit, and torch cannot load under it ("failed to map segment from shared object"). The hard
# limit on the compute nodes is unlimited, so the job puts its own soft limit back to that.
ulimit -Sv unlimited 2>/dev/null || true

echo "job $SLURM_JOB_ID on $(hostname), partition $SLURM_JOB_PARTITION, $(date '+%Y-%m-%d %H:%M')"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-not set}"
nvidia-smi

source /storage/modules/packages/anaconda/etc/profile.d/conda.sh
conda activate dna
python - <<'PY'
import time
import torch

print("torch", torch.__version__, "| CUDA build", torch.version.cuda)
print("torch.cuda.is_available():", torch.cuda.is_available())
if torch.cuda.is_available():
    name, cc = torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0)
    gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"GPU 0: {name}, compute capability {cc[0]}.{cc[1]}, {gb:.1f} GB")
    # A real calculation on the GPU, in full and in half precision, with a rough speed for each
    # (the genome job runs its models in half precision).
    for dtype in (torch.float32, torch.float16):
        x = torch.randn(4096, 4096, device="cuda", dtype=dtype)
        (x @ x).sum().item()
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(20):
            y = x @ x
        torch.cuda.synchronize()
        tflops = 20 * 2 * 4096 ** 3 / (time.time() - t0) / 1e12
        print(f"matrix multiply, {str(dtype).replace('torch.', '')}: ok, about {tflops:.1f} TFLOPS")
PY

echo "Hugging Face from this node: $(curl -sS -m 10 -o /dev/null -w '%{http_code}' https://huggingface.co 2>&1)"
