#!/usr/bin/env bash
# Alex pilot. Submit from the checkout root and use a shared output directory.
# CPU: sbatch -p a100mig --cpus-per-task=4 runs/drivers/cnn_checkpoint_alex.sbatch cpu SHARED_DIR PYTHON
# GPU slice: sbatch -p a100mig --gres=gpu:a100small:1 --cpus-per-task=4 --signal=USR1@60 \
#   runs/drivers/cnn_checkpoint_alex.sbatch gpu-slice SHARED_DIR PYTHON
# GPU resume: repeat the GPU submission with gpu-resume and omit --signal.
#SBATCH --job-name=cnn-resume-pilot
# Slurm sends the warning 60 to 120 s before the limit. Five minutes leave room for a slow job
# prologue, so the warning arrives after Python has installed its handler.
#SBATCH --time=00:05:00
#SBATCH --ntasks=1
set -euo pipefail

phase=${1:?pass cpu, gpu-slice, or gpu-resume}
output=${2:?pass a shared output directory}
python=${3:?pass a Python environment with CUDA-enabled PyTorch for GPU tests}
cd "${SLURM_SUBMIT_DIR:?submit from the framework checkout root}"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:?request the CPU count when submitting}
export SRUN_CPUS_PER_TASK=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=$OMP_NUM_THREADS MKL_NUM_THREADS=$OMP_NUM_THREADS
export PYTHONNOUSERSITE=1
if [[ $phase == cpu ]]; then
    export CUDA_VISIBLE_DEVICES=""
fi
srun "$python" -u runs/harnesses/cnn_checkpoint_pilot.py "$phase" "$output"
