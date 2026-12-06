#!/bin/bash
#SBATCH --time=01:00:00
#SBATCH --partition=gpu_h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus=1
#SBATCH --output=slurm-para-%j.out

date '+[%H:%M:%S-%d/%m/%y]'
cd ${HOME}/NLP1/NLP/Project3/nlp1-student-tutorial3-2026
module purge
module load 2025
module load Anaconda3/2025.06-1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate nlp1

export HF_HOME=/scratch-shared/${USER}/hf_cache
export NLTK_DATA=${HOME}/nltk_data
mkdir -p ${HF_HOME}

echo "Starting paraphrasing"
python -u part3/utils/paraphrase.py \
  --paraphrase_model DipperParaphraser \
  --fold 0 \
  --input_path part3/data/cross_validation_sets.pkl \
  --output_path part3/data/paraphrases \
  --num_samples_per_class 100

date '+[%H:%M:%S-%d/%m/%y]'
