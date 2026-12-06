#!/bin/bash
#SBATCH --time=00:20:00
#SBATCH --partition=gpu_mig
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=9
#SBATCH --gpus=1
#SBATCH --output=slurm-ood-%j.out

cd ${HOME}/NLP1/NLP/Project3/nlp1-student-tutorial3-2026
PY=/home/scur0053/.conda/envs/nlp1/bin/python
GEN="$PY -u part3/utils/generate.py --instruction_type 0-shot --input_path part3/data/ood_yelp.pkl --fold 0 --output_path part3/predictions/ood_yelp"

echo "== 0-shot on Yelp"
$GEN --model_name qwen-0.5b-instruct
echo "== LoRA (fold 0, lr 2e-4) on Yelp"
$GEN --model_name qwen-0.5b-instruct-ft-lora --adapter_path ${HOME}/lora-models
