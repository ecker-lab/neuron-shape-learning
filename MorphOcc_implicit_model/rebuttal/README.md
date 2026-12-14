# Implicit Neuronal Morphologies Model

## Setup

Create the environment from the environment.yaml file:
```
conda env create -f environment.yaml
```
The first line of the yml file sets the new environment's name `implicit_env`.

Activate the new environment:
```
conda activate implicit_env
```
Verify that the new environment was installed correctly:
```
conda env list
```

Install repo with
```
pip install -e .
```

Install libmesh
```
cd src/implicitmorph/mesh_utils/libmesh
mkdir libmesh
python setup.py build_ext --inplace
move file from libmesh/libmesh to libmesh
```

Installation of splashsurf is required.
If you have a [Rust toolchain](https://www.rust-lang.org/tools/install) installed you can install splashsurf with the command
```
cargo install splashsurf
```
See [SplashSurf](https://github.com/w1th0utnam3/splashsurf#installation) for details.

## Reproducing experiments
The directory `experiment_scripts` contains a train and a test file.

To monitor progress, the training code writes tensorboard summaries into a "summaries" subdirectory in the logging_root.

To start training an MSSM, run:
```
python experiment_scripts/train.py --config configs/config.ini
```

To inspect a SDF fitted to a 3D point cloud, we can create a mesh from the zero-level set of the SDF. 
This is performed with another script that uses a marching cubes algorithm (adapted from the DeepSDF github repo) 
and creates the mesh saved in a .ply file format. It can be called with:
```
python experiment_scripts/test.py --config logs/<experiment_name>/config.ini
```

This will save the .ply file in `logs/<experiment_name>/summaries` (be patient, the marching cube meshing step takes some time ;) )
If there is not enough RAM, running test script will likely freeze. If this is the case, please use the option resolution=512 in the config file (set to 1600 by default) that will reconstruct the mesh at a lower spatial resolution.

The .ply file can be visualized using a software such as [Meshlab](https://www.meshlab.net/#download) (a cross-platform visualizer and editor for 3D models).

If one wants to reproduce experiments with Point-MAE as encoder, one has to additionally install PointNet++ and kNN.
```
# PointNet++
pip install "git+https://github.com/erikwijmans/Pointnet2_PyTorch.git#egg=pointnet2_ops&subdirectory=pointnet2_ops_lib"
# GPU kNN
pip install --upgrade https://github.com/unlimblue/KNN_CUDA/releases/download/0.2/KNN_CUDA-0.2-py3-none-any.whl
```

## Contact
If you have any questions, please feel free to email the authors.
