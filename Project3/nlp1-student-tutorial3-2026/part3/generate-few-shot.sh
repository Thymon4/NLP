#!/bin/bash
#SBATCH --time=00:20:00
#SBATCH --partition=gpu_mig
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=9
#SBATCH --gpus=1
#SBATCH --output=slurm-fewshot-%j.out

cd ${HOME}/NLP1/NLP/Project3/nlp1-student-tutorial3-2026
/home/scur0053/.conda/envs/nlp1/bin/python -u part3/utils/generate.py \
  --instruction_type few-shot \
  --model_name qwen-0.5b-instruct \
  --input_path part3/data/cross_validation_sets.pkl \
  --output_path part3/predictions/prompt1seed0
