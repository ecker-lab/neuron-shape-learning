ENV_NAME='/scratch/usr/nimpede1/.conda/envs/tsmincne'
conda env remove -p $ENV_NAME
conda create -p $ENV_NAME python=3.11 -y
conda activate $ENV_NAME

conda install pytorch==1.11.0 torchvision==0.12.0 torchaudio==0.11.0 cudatoolkit=11.3 -c pytorch -y
pip install -r requirements.txt
pip install jupyter

pip install .

conda deactivate


conda create -p /scratch/usr/nimpede1/.conda/envs/tsmincne2 python=3.11 -y