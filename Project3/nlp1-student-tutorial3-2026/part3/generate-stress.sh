#!/bin/bash
#SBATCH --time=00:20:00
#SBATCH --partition=gpu_mig
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=9
#SBATCH --gpus=1
#SBATCH --output=slurm-stress-%j.out

cd ${HOME}/NLP1/NLP/Project3/nlp1-student-tutorial3-2026
PY=/home/scur0053/.conda/envs/nlp1/bin/python
for SET in stress_clean stress_typos; do
  GEN="$PY -u part3/utils/generate.py --instruction_type 0-shot --input_path part3/data/${SET}.pkl --fold 0 --output_path part3/predictions/${SET}"
  echo "== ${SET}: 0-shot";  $GEN --model_name qwen-0.5b-instruct
  echo "== ${SET}: LoRA";    $GEN --model_name qwen-0.5b-instruct-ft-lora --adapter_path ${HOME}/lora-models
done
