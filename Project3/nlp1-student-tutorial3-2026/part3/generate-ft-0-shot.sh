#!/bin/bash
#SBATCH --time=00:30:00
#SBATCH --partition=gpu_mig
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=9
#SBATCH --gpus=1
#SBATCH --output=slurm-gen-ft-%j.out

date '+[%H:%M:%S-%d/%m/%y]'
cd ${HOME}/NLP1/NLP/Project3/nlp1-student-tutorial3-2026
module purge
module load 2025
module load Anaconda3/2025.06-1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate nlp1

GEN="python -u part3/utils/generate.py --instruction_type 0-shot --model_name qwen-0.5b-instruct-ft-lora --input_path part3/data/cross_validation_sets.pkl"

echo "== Baseline LoRA (lr 2e-4), all 5 folds"
$GEN --adapter_path ${HOME}/lora-models --output_path part3/predictions/prompt1seed0

echo "== LoRA lr 5e-5, fold 0"
$GEN --fold 0 --adapter_path ${HOME}/lora-models-lr5e-5 --output_path part3/predictions/lora-lr5e-5

echo "== LoRA lr 1e-3, fold 0"
$GEN --fold 0 --adapter_path ${HOME}/lora-models-lr1e-3 --output_path part3/predictions/lora-lr1e-3

date '+[%H:%M:%S-%d/%m/%y]'
