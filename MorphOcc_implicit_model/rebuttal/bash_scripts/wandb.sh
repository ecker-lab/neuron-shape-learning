#!/bin/bash
#SBATCH -t 2-00:00:00
#SBATCH -o outfiles/wandb/sweep_%A.out
#SBATCH -p gpu
#SBATCH -G v100:1

module load anaconda3/2020.11
module load python/3.9.0
module load cuda/11.1.0
module load gcc/10.2.0

source deactivate
source activate /usr/users/pede1/miniconda3/envs/test_implicit_env2

# started sweep with
# > cd /usr/users/pede1/morphology/lib/implicit_neuron_morphologies/configs
# > wandb sweep sweep.yaml

wandb agent lhansel/implicit_neuron_morphologies-configs_experiment_scripts/i3dmkr77

# n_jobs = 3*3*6=54
# start with: sbatch -a 0-53 bash_scripts/wandb.sh