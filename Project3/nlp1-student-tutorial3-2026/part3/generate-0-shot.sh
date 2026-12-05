#!/bin/bash
#SBATCH --time=00:55:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus=1

date '+[%H:%M:%S-%d/%m/%y]'

#Change the directories to correspond to the ones you have saved the project and data
PROJECT_HOME=${HOME}/NLP1/NLP/Project3/nlp1-student-tutorial3-2026
INSTRUCTION_TYPE="0-shot"
MODEL_NAME="llama-3b-instruct"
INPUT_ID_PATH="part3/data/cross_validation_sets.pkl"
OUTPUT_ID_PATH="part3/predictions/prompt1seed0"

cd "$PROJECT_HOME"
echo "Activating environment"
#Add the path to the virtual environment you have created
module purge
module load 2025
module load Anaconda3/2025.06-1

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate nlp1

#python -m pip install transformers peft

which python
python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'

echo "Executing python script"
#Generating the in-distribution predictions
python3 part3/utils/generate.py \
  --instruction_type "${INSTRUCTION_TYPE}" \
  --model_name "${MODEL_NAME}" \
  --input_path "${INPUT_ID_PATH}" \
  --output_path "${OUTPUT_ID_PATH}"

date '+[%H:%M:%S-%d/%m/%y]'
