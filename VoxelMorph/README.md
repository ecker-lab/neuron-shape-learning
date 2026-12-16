# VoxelMorph: Voxel-based Approaches for Neuronal Morphology Learning

## Overview
This project is part of Lucas Mohrhagen's master's thesis, supervised by Laura Hansel and Alexander Ecker, and focusing on learning the morphology of neurons using voxel-based approaches.


## Setup
1. Navigate to the project directory
```
cd VoxelMorph
```

2. Create the conda environment:

In `setup.sh`, replace `<PATH>` with the location where you want the Conda environment to be created.
```
chmod 755 setup.sh
source setup.sh
```

3. Activate the new environment:
```
conda activate <PATH>/voxel_env
```
4. Verify that the new environment was installed correctly:
```
conda env list
```


## Reproducing experiments
The `training_scripts` directory contains the training files for all four model variations.

For monitoring progress, you can either check the outfiles or connect your WandB.ai account and adjust the logging settings accordingly.

To start training, execute the script `bash_scripts/hpc_script.sh`, replacing the path for the error and output files as well as your user credentials beforehand.

Update the `save_checkpoint` function in the respective training scripts to specify the correct path for saving the model.


## Inference and Visualization

The `notebooks` directory contains four notebooks, one for each of the model variations (VoxelMorph Dense and nLat at grid sizes 64 and 128). Each notebook allows you to run inference on test, validation, and train data, and visualize reconstructed neurons.
To visualize the latent embeddings of the training neurons, use the additional notebook `latent_embeddings_tsne.ipynb`, which generates t-SNE plots of the latent space. In the `embeddings` directory, two scripts—one for each resolution—are available, which were used to create the latent embeddings.

## Neuronal Morphologies

To reproduce figures in the dissertation, install the classification pipeline as a submodule and run the script with the respective embeddings generated in the step before using, i.e. for the 64dense variant:
```
python test_embeddings_neurons.py --log_dir df_latent_label_64dense
```

![VoxelMorph results on neuronal morphologies](VoxelMorph_neuronal_morphologies.png)
**Figure: VoxelMorph trained unsupervised on the MICrONS dataset.** Captions and figures reproduced and adapted from the manuscript. 
**A** Network architecture of VoxelMorph. The point cloud is voxelized into 64^3 or 128^3 voxels of sizes. VoxelMorph encodes the neuron into a compressed latent representation and reconstructs it by predicting the occupancy of voxels. Focal loss is utilized to train the network. VoxelMorph Dense encodes the neuron into a latent vector and utilizes the full vector to reconstruct (second row, left), while VoxelMorph nLat samples 10 cubes and only reconstructs the corresponding parts of the neuron, which reduces complexity significantly (second row, right). 
**B** 3D reconstruction of a neuron from the test set comparing the two model variants Dense and nLat in the two resolutions of grid size 64^3 (first row) and grid size 128^3 (second row). 
**C** t-SimCNE embedding of excitatory neurons, with points (embeddings) filtered and colored by assigned cortical layer of Weis et al. (2025). 
**D** t-SimCNE embedding from (C) colored by the soma depth of the respective neuron (in µm) relative to the pia.

## References
Check out Lucas' repository at https://github.com/lucas-mohrhagen/VoxelMorph.git. 
This repository builds upon it with slight alterations to match the model results of the dissertation.

If you use the code, please cite the dissertation in which the manuscript in preparation about this project is published:
```text
@phdthesis{hansel2025learning,
  title  = {Learning the shape of neurons: Representation learning, generative modeling and hierarchical clustering},
  author = {Hansel, Laura},
  school = {Georg-August-Universit{\"a}t G{\"o}ttingen},
  year   = {2025},
  doi    = {10.53846/goediss-11691}
}
```