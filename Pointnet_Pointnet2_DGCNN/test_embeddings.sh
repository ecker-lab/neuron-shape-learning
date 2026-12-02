#!/bin/bash
#SBATCH -p grete:shared
#SBATCH -G A100:1
#SBATCH --constraint "inet&80gb"

export PREFERRED_SOFTWARE_STACK=nhr-lmod
source /sw/etc/profile/profile.sh

module load gcc/9.5.0
module load miniforge3

source activate /scratch/usr/nimpede1/.conda/envs/pointnet_env

python test_embeddings_neurons.py --log_dir pointnet
python test_embeddings_neurons_ablation.py --log_dir pointnet
python external/classification_pipeline/ccp/runner_histogram.py --log_dir log/neurons/pointnet