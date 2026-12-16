# Learning the Shape of Neurons

Code for the dissertation **_Learning the shape of neurons: Representation learning, generative modeling and hierarchical clustering_** (Laura Hansel, University of Göttingen, 2025; [doi:10.53846/goediss-11691](https://dx.doi.org/10.53846/goediss-11691)).

This repository brings together the models used in the dissertation to learn representations of 3D neuronal morphologies from the [MICrONS](https://www.microns-explorer.org/) dataset. The models use different input formats (point clouds, implicit surfaces, voxel grids and 2D projections) and different training goals (supervised classification, self-supervised pretraining, generative reconstruction and contrastive learning). All of them produce a per-neuron embedding. A shared pipeline then evaluates every embedding the same way, by classifying cell types and cortical layers and by visualising the embedding space.

---

## Models at a glance

| Folder | Model | Input representation | Learning paradigm | Based on |
|---|---|---|---|---|
| [`Pointnet_Pointnet2_DGCNN/`](Pointnet_Pointnet2_DGCNN) | PointNet, PointNet++, DGCNN | Point cloud (1,024 points) | Supervised cell-type classification | [Pointnet_Pointnet2_pytorch](https://github.com/yanx27/Pointnet_Pointnet2_pytorch) |
| [`Point-MAE/`](Point-MAE) | Point-MAE | Point cloud (8,192 points, 512 patches) | Self-supervised masked autoencoding, then fine-tuning | [Point-MAE](https://github.com/Pang-Yatian/Point-MAE) |
| [`MorphOcc_implicit_model/`](MorphOcc_implicit_model) | MorphOcc | Implicit occupancy function (SIREN decoder) | Generative auto-decoder / encoder–decoder | [SIREN](https://github.com/vsitzmann/siren), [DeepSDF](https://github.com/facebookresearch/DeepSDF) |
| [`VoxelMorph/`](VoxelMorph) | VoxelMorph Dense & nLat | Sparse voxel grid (64³ or 128³) | Unsupervised reconstruction (focal loss) | [lucas-mohrhagen/VoxelMorph](https://github.com/lucas-mohrhagen/VoxelMorph) |
| [`t-simCNE/`](t-simCNE) | t-SimCNE | 2D projections of meshes (`color` or `depth`) | Contrastive learning + 2D visualisation | [t-SimCNE](https://github.com/berenslab/t-simcne) |
| [`classification_pipeline/`](classification_pipeline) | `ccp` | Embeddings from any model above | Downstream evaluation | [Unsupervised neuronal map](https://github.com/marissaweis/unsupervised_neuronal_map) |

Each model folder has its own README with installation steps and full commands. This page gives an overview and the information shared by all of them.


---

## Data

All models are trained on neuronal morphologies from the **MICrONS** cubic-millimetre dataset of mouse visual cortex (materialisation v7). Neurons are identified by a `segment_split` ID, e.g. `864691134884871930_0`. Labels come from Weis et al. (2025) and include:

- **coarse cell type**: excitatory / inhibitory (`cell_type_coarse`)
- **cortical layer** (`layer`)
- **cell type**: `23P`, `4P`, `5P-IT`, `5P-NP`, `5P-PT`, `6P-CT`, `6P-IT`, `BC`, `BPC`, `MC`, `NGC` (`cell_type`)

The full dataset is **not included** in this repository. `MorphOcc_implicit_model/*/data/neurons/` contains three example neurons (point clouds, normals, compartment labels and renderings) together with the train/val/test ID splits and normalising constants, so the expected format can be checked.

The point-cloud models expect a directory laid out roughly as follows:

```text
pcs_v7_volume_rotation/
├── coords/                      # one .npz point cloud per segment_split
├── splits/                      # train.npy / val.npy / test.npy
├── df_labels_Microns_v7.pkl     # labels per segment_split
├── idsplit2soma.pkl             # soma positions (used for centering)
└── normalizing_constants.pkl    # constant factor across neurons (used for scaling)
```

t-SimCNE uses 2D PNG projections of the meshes instead (see [`t-simCNE/readme.md`](t-simCNE/readme.md) and `t-simCNE/data/dataset_creation.py`).

> **Paths:** the scripts and configs still contain the absolute paths of the HPC cluster where the experiments ran (for example `/scratch-emmy/usr/...`, `/scratch/usr/...`). Before running anything, point them to your own data location: the `--datapath` / `--data_path` / `--labelfile` arguments, `DATA_PATH` and `PC_PATH` in `Point-MAE/cfgs/dataset_configs/*.yaml`, and `pointcloud_path` / `info_file` in the MorphOcc `.ini` configs. The `*.sh` files are SLURM job scripts for the GWDG/NHR cluster and need adapting to other systems.

---

## Shared evaluation: `classification_pipeline` (`ccp`)

Every model writes its embeddings to a pandas DataFrame (`embeddings.pkl`) with one row per `segment_split` and an `embeddings` column. The `ccp` package reads this file, merges it with the labels and runs:

- **classification**: cross-validated logistic-regression / SVM classifiers for excitatory vs. inhibitory, cortical layer (excitatory cells only) and cell type, with confusion matrices;
- **clustering and visualisation**: 2D t-SNE embeddings (openTSNE) coloured by labels and soma depth;
- **ablations**: comparisons with UMAP and PaCMAP, embedding quality as a function of the number of neurons and of method parameters, plus histograms.

Install it once into the environment of the model you are evaluating:

```bash
pip install -e classification_pipeline
```

Then, import the code accordingly in your scripts:
```python
from ccp import classify_run_net, cluster_run_net
```

---

## Quick start per model

Each model has its own dependencies (PyTorch versions range from 1.6 to 1.11+), so use a **separate environment for each model**. The commands below are the main entry points; see each folder's README for details.

### PointNet / PointNet++ / DGCNN — supervised baselines

```bash
cd Pointnet_Pointnet2_DGCNN
python train_classification_neurons.py --model pointnet2_cls_ssg --epoch 300   # or pointnet_cls, dgcnn_cls
python test_classification_neurons.py  --log_dir <LOG_DIR>
python test_embeddings_neurons.py      --log_dir <LOG_DIR>   # extract embeddings + run ccp
```

Trained checkpoints for all three networks are in `log/neurons/{pointnet,pointnet++,dgcnn}/`.

### Point-MAE — self-supervised point-cloud transformer

```bash
cd Point-MAE
# build the CUDA extensions first (see Point-MAE/README.md)
python main.py --config cfgs/pretrain.yaml --exp_name <name>                                   # pretraining
python main.py --config cfgs/finetune.yaml --finetune_model --exp_name <name> --ckpts <ckpt>   # fine-tuning
python main_vis.py --cluster  --ckpts <ckpt> --config cfgs/cluster.yaml  --exp_name <name>     # embeddings + t-SNE
python main_vis.py --classify --ckpts <ckpt> --config cfgs/finetune.yaml --exp_name <name>     # classification
```

### MorphOcc — implicit generative model

```bash
cd MorphOcc_implicit_model/<snapshot>
# build libmesh and install splashsurf (see the folder README)
python experiment_scripts/train.py --config configs/config.ini            # training
python experiment_scripts/test.py  --config logs/<experiment>/config.ini  # mesh reconstruction (.ply)
```

Other scripts in `experiment_scripts/` cover generating new neurons (`run_generation.py`), interpolating in latent space (`run_interpolation.py`), retrieving neurons (`neuron_retrieval.py`), evaluating meshes (`eval_meshes.py`) and classifying latent codes (`run_classifier.py`).

Trained checkpoint for paper submission model is in `logs/MorphOcc/`.

### VoxelMorph — sparse voxel autoencoders

```bash
cd VoxelMorph
python training_scripts/dense64.py              # or dense128 / nLat64 / nLat128
python embeddings/64embeddings.py               # extract latent embeddings
python test_embeddings_neurons.py --log_dir df_latent_label_64dense
```

The notebooks in `notebooks/` reconstruct and visualise neurons and plot t-SNE maps of the latent space.

### t-SimCNE — contrastive learning on 2D projections



```bash
cd t-simCNE
python data/dataset_creation.py                                  # render 2D projections (set pointcloud_path in the script)
python experiment_scripts/train.py --projection depth            # or color
python experiment_scripts/classification.py --log_dir logs/<experiment>
python experiment_scripts/plot.py --log_dir logs/<experiment>
```

---

## Citation

If you use this code, please cite the dissertation:

```bibtex
@phdthesis{hansel2025learning,
  title  = {Learning the shape of neurons: Representation learning, generative modeling and hierarchical clustering},
  author = {Hansel, Laura},
  school = {Georg-August-Universit{\"a}t G{\"o}ttingen},
  year   = {2025},
  doi    = {10.53846/goediss-11691}
}
```

If you use a specific model, please also cite the original method (PointNet/PointNet++/DGCNN, Point-MAE, SIREN/DeepSDF, t-SimCNE). The folder READMEs list the references.

---
## Acknowledgements

This work was carried out in the Ecker Lab at the University of Göttingen. Several components build on open-source implementations (listed above). The morphology data come from the [MICrONS](https://www.microns-explorer.org/) consortium.
