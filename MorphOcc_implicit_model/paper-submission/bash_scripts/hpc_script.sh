#!/bin/bash
#SBATCH -t 2-00:00:00
#SBATCH -o outfiles/outfile_training.out
#SBATCH -p gpu
#SBATCH -G rtx5000:1

module load anaconda3/2020.11
module load python/3.8.6
module load cuda/11.1.0

source activate mssm

python3 experiment_scripts/train.py --config configs/1shape.ini