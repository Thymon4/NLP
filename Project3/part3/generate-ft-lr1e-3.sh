#!/bin/bash
#SBATCH --time=00:25:00
#SBATCH --partition=gpu_mig
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=9
#SBATCH --gpus=1
#SBATCH --output=slurm-gen-lr1e-3-%j.out
cd ${HOME}/NLP1/NLP/Project3
/home/scur0053/.conda/envs/nlp1/bin/python -u part3/utils/generate.py \
  --instruction_type 0-shot --model_name qwen-0.5b-instruct-ft-lora \
  --input_path part3/data/cross_validation_sets.pkl \
  --adapter_path ${HOME}/lora-models-lr1e-3 --output_path part3/predictions/lora-lr1e-3
