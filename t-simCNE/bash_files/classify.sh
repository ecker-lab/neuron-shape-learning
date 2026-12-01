#!/bin/bash
#SBATCH -t 2-00:00:00
#SBATCH -o outfiles/01_depth-splits-2025-02-28_classify.out
#SBATCH -p grete:shared
#SBATCH -G A100:1
#SBATCH --constraint=inet

export PREFERRED_SOFTWARE_STACK=nhr-lmod
source /sw/etc/profile/profile.sh

module load gcc/9.5.0
module load miniforge3

source activate /scratch/usr/nimpede1/.conda/envs/tsmincne2

python3 experiment_scripts/classification.py --log_dir logs/01_depth-splits-2025-02-28