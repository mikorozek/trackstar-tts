#!/bin/bash
#SBATCH -A plgxailnpw25-gpu-a100
#SBATCH -p plgrid-gpu-a100
#SBATCH -t 01:00:00
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=40G
#SBATCH --output=stdout_logs/logs_grad_%j.out
#SBATCH --error=stderr_logs/logs_grad_%j.err

set -ex
module load Miniconda3/23.3.1-0
module load CUDA/12.1

eval "$(conda shell.bash hook)"

conda activate /net/tscratch/people/plgmikorozek/conda_envs/trackstar

cd /net/tscratch/people/plgmikorozek/trackstar-tts

echo "Rozpoczynam analizę gradientu..."
python run_gradient_analysis.py \
	      --dataset-path train_data.txt \
	      --output-path projections.pt \
	      --proj-dim 2048 \
	      --proj-seed 42 \
	      --device cuda

echo "Zadanie zakończone."
