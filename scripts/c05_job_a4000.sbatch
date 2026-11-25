#!/bin/bash
#SBATCH --job-name=d3p_c05_a4000
#SBATCH --partition=small
#SBATCH --gres=gpu:a4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/nas/home/simonicsoliver-1000258/deep3r_pipeline/data/c05_a4000/slurm_%j.log
# C5: VGGT-Omega on the windows of the three recordings. Submit from nipg1:  sbatch ~/deep3r_pipeline/scripts/c05_job.sbatch
mkdir -p ~/deep3r_pipeline/data/c05_a4000
cd ~/RoboCamStreamProcessing
export PYTHONPATH=$HOME/deep3r_pipeline/src:$HOME/deep3r_replay/third_party/vggt-omega
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "node $(hostname)  $(date +%T)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
.venv-cut3r/bin/python ~/deep3r_pipeline/scripts/c05_run_windows.py ~/deep3r_pipeline/data/windows ~/deep3r_pipeline/data/c05_a4000 \
  ~/deep3r_replay/models/vggt_omega_1b_512.pt d3p_20261125_1118 d3p_20261125_1122 d3p_20261125_1124 2>&1 | grep -vE "FutureWarning|torch.load|warnings.warn"
echo "end $(date +%T)"
