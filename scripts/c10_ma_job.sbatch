#!/bin/bash
#SBATCH --job-name=d3p_c10_ma
#SBATCH --partition=small
#SBATCH --gres=gpu:a4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/nas/home/simonicsoliver-1000258/deep3r_pipeline/data/c10/slurm_ma_%j.log
# C10 baseline 5: MapAnything (CC-BY-NC checkpoint; pass the Apache one as the first argument of sbatch --export). Submit from nipg1: sbatch ~/deep3r_pipeline/scripts/c10_ma_job.sbatch
source ~/c10/venv/bin/activate
export PYTHONUNBUFFERED=1
MODEL=${MODEL:-facebook/map-anything}
TAG=${TAG:-ma}
echo "node $(hostname)  $(date +%T) model $MODEL"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python ~/deep3r_pipeline/scripts/c10_ma_run.py ~/deep3r_pipeline/data/windows ~/deep3r_pipeline/data/c10_inputs ~/deep3r_pipeline/data/c10/$TAG $MODEL d3p_20261125_1118 d3p_20261125_1122 d3p_20261125_1124 2>&1 | grep --line-buffered -vE "FutureWarning|warnings.warn"
echo "end $(date +%T)"
