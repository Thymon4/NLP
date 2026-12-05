#!/bin/bash
#SBATCH --partition=gpu_mig
#SBATCH --cpus-per-task=9
#SBATCH --gpus=1
#SBATCH --time=00:15:00

module purge
module load 2025
module load Anaconda3/2025.06-1

source "$(conda info --base)/etc/profile.d/conda.sh"

conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r

cd "$HOME/NLP1/NLP/Project3/nlp1-student-tutorial3-2026"
conda create -n nlp1 python=3.12 pip -y
conda activate nlp1
python -m pip install -r requirements.txt

