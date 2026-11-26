#!/bin/bash
#SBATCH --job-name=d3p_c10_da
#SBATCH --partition=small
#SBATCH --gres=gpu:a4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:40:00
#SBATCH --output=/nas/home/simonicsoliver-1000258/deep3r_pipeline/data/c10/slurm_da_%j.log
# C10 baseline 4: Depth Anything V2 Large on all window keyframes. Submit from nipg1: sbatch ~/deep3r_pipeline/scripts/c10_da_job.sbatch
mkdir -p ~/deep3r_pipeline/data/c10
cd ~/RoboCamStreamProcessing
echo "node $(hostname)  $(date +%T)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
.venv-cut3r/bin/python ~/deep3r_pipeline/scripts/c10_da_run.py ~/deep3r_pipeline/data/windows ~/deep3r_pipeline/data/c10/da depth-anything/Depth-Anything-V2-Large-hf d3p_20261125_1118 d3p_20261125_1122 d3p_20261125_1124 2>&1 | grep -vE "FutureWarning|warnings.warn"
echo "end $(date +%T)"
