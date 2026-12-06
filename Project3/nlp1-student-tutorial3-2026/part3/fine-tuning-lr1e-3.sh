#!/bin/bash
#SBATCH --time=00:20:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --gpus=1
#SBATCH --output=slurm-ft-%j.out

date '+[%H:%M:%S-%d/%m/%y]'

PROJECT_HOME=${HOME}/NLP1/NLP/Project3/nlp1-student-tutorial3-2026
MODEL_NAME="qwen-0.5b-instruct"
INPUT_PATH="part3/data/cross_validation_sets.pkl"
OUTPUT_DIR="${HOME}/lora-models-lr1e-3"

cd "$PROJECT_HOME"
module purge
module load 2025
module load Anaconda3/2025.06-1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate nlp1
python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'

echo "Starting fine-tuning"
python -u part3/utils/fine_tuning.py \
  --model_name "${MODEL_NAME}" \
  --input_path "${INPUT_PATH}" \
  --output_dir "${OUTPUT_DIR}" \
  --use_bf16 \
  --per_device_train_batch_size 64 \
  --per_device_eval_batch_size 64 --fold 0 --learning_rate 1e-3 --logging_steps 50 --eval_steps 200

date '+[%H:%M:%S-%d/%m/%y]'
