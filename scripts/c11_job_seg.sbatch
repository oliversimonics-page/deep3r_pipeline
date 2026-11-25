#!/bin/bash
#SBATCH --job-name=d3p_c11_seg
#SBATCH --partition=small
#SBATCH --gres=gpu:a4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/nas/home/simonicsoliver-1000258/deep3r_pipeline/data/c05_seg/slurm_%j.log
# C5: VGGT-Omega on the windows of the three recordings. Submit from nipg1:  sbatch ~/deep3r_pipeline/scripts/c05_job.sbatch
mkdir -p ~/deep3r_pipeline/data/c05_seg
cd ~/RoboCamStreamProcessing
export PYTHONPATH=$HOME/deep3r_pipeline/src:$HOME/deep3r_replay/third_party/vggt-omega
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "node $(hostname)  $(date +%T)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
.venv-cut3r/bin/python ~/deep3r_pipeline/scripts/c05_run_windows.py ~/deep3r_pipeline/data/windows_seg ~/deep3r_pipeline/data/c05_seg \
  ~/deep3r_replay/models/vggt_omega_1b_512.pt seg_1118_still_start seg_1118_still_end seg_1124_spin 2>&1 | grep -vE "FutureWarning|torch.load|warnings.warn"
echo "end $(date +%T)"
