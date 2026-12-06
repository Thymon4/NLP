#!/bin/bash
#SBATCH --time=00:30:00
#SBATCH --partition=gpu_mig
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=9
#SBATCH --gpus=1
#SBATCH --output=slurm-ft-lr1e-3-%j.out
# usage: sbatch part3/fine-tuning-lr1e-3-fold.sh <fold>
cd ${HOME}/NLP1/NLP/Project3
/home/scur0053/.conda/envs/nlp1/bin/python -u part3/utils/fine_tuning.py \
  --model_name qwen-0.5b-instruct --input_path part3/data/cross_validation_sets.pkl \
  --output_dir ${HOME}/lora-models-lr1e-3 --use_bf16 \
  --per_device_train_batch_size 64 --per_device_eval_batch_size 64 \
  --fold $1 --learning_rate 1e-3 --logging_steps 50 --eval_steps 200 --save_strategy no
