# UVA HPC (Rivanna/Afton) environment, sourced by every job in slurm/ before python runs.
# Also source it on the login node before prepare_data.py:  source slurm/env.sh
#
# PyTorch on UVA HPC is provided as an Apptainer container (do NOT load cuda/cudnn modules;
# they are inside the container). See `module spider pytorch` for other versions
# (2.7.0, 2.9.0, 2.11.0, 2.13.0 listed as of Jan 2026).
PYTORCH_VER=${PYTORCH_VER:-2.9.0}
module purge
module load apptainer/1.4.5 pytorch/$PYTORCH_VER

# All python calls in this repo go through $PY. `--nv` exposes the GPU inside the container
# (on the login node it just prints a harmless warning).
export PY="apptainer run --nv $CONTAINERDIR/pytorch-$PYTORCH_VER.sif"

# Dataset location. /scratch/$USER: 10 TB, not backed up, files unused for 90 days are purged.
# /home, /scratch, /standard, /project are all visible inside the container.
export DATA=${DATA:-/scratch/$USER/simclr_data}
