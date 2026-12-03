#!/bin/bash
#SBATCH --job-name=build10

set -euo pipefail
: "${BUILD10:?Set BUILD10 to the prepared input directory}"
: "${OUT10:?Set OUT10 to a new output directory}"

# Submit from the framework checkout with its environment activated.
cd "${SLURM_SUBMIT_DIR:?Submit from the framework checkout}"
exec "${PYTHON_INTERPRETER:-python}" runs/harnesses/build_windows_10ms.py
