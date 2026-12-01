#!/bin/bash
#SBATCH -t 2-00:00:00
#SBATCH -o outfiles/01_depth-splits-2025-02-28.out
#SBATCH -p grete:shared
#SBATCH -G A100:1
#SBATCH --constraint=inet


module load anaconda3/2020.11
module load cuda/11.2

source activate /scratch/usr/nimpede1/.conda/envs/tsmincne

python3 experiment_scripts/plot.py --log_dir logs/01_depth-splits-2025-02-28