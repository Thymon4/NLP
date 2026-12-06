#!/bin/bash
#SBATCH --time=00:10:00
#SBATCH --partition=gpu_mig
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=9
#SBATCH --gpus=1
#SBATCH --output=slurm-gen-ft-lr-%j.out
cd ${HOME}/NLP1/NLP/Project3/nlp1-student-tutorial3-2026
module purge
module load 2025
module load Anaconda3/2025.06-1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate nlp1
echo "LR = 3e-3"
/home/scur0053/.conda/envs/nlp1/bin/python -u part3/utils/generate.py --instruction_type 0-shot --model_name qwen-0.5b-instruct-ft-lora \
  --input_path part3/data/cross_validation_sets.pkl --fold 0 \
  --adapter_path ${HOME}/lora-models-lr3e-3 --output_path part3/predictions/lora-lr3e-3
