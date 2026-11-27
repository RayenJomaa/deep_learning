#!/bin/bash
#SBATCH --account=csc_8607
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --gres=gpu:nvidia_h100_nvl:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=14G
#SBATCH --time=00:10:00
#SBATCH -J tp6-ex0
#SBATCH -o logs/%x-%j.out
#SBATCH -e logs/%x-%j.err

set -euo pipefail

mkdir -p logs

source tp6_env.sh

echo "Job $SLURM_JOB_ID sur $SLURM_NODELIST"
nvidia-smi

python -u check_env.py