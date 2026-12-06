#!/bin/bash
#SBATCH --time=00:15:00
#SBATCH --partition=gpu_mig
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=9
#SBATCH --gpus=1
#SBATCH --output=slurm-robust-lr1e-3-%j.out
cd ${HOME}/NLP1/NLP/Project3
GEN="/home/scur0053/.conda/envs/nlp1/bin/python -u part3/utils/generate.py --instruction_type 0-shot --model_name qwen-0.5b-instruct-ft-lora --adapter_path ${HOME}/lora-models-lr1e-3"
$GEN --fold 0 --input_path part3/data/ood_yelp.pkl      --output_path part3/predictions/ood_yelp_lr1e-3
$GEN --fold 0 --input_path part3/data/stress_clean.pkl  --output_path part3/predictions/stress_clean_lr1e-3
$GEN --fold 0 --input_path part3/data/stress_typos.pkl  --output_path part3/predictions/stress_typos_lr1e-3
$GEN --input_path part3/data/paraphrases/DipperParaphraser/0/paraphrases_for_generation.pkl --output_path part3/predictions/paraphrases_lr1e-3
