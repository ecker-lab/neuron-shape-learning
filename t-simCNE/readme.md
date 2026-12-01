# Unsupervised visualization of image datasets using contrastive learning

This code originated from the paper [Unsupervised visualization of image datasets using contrastive learning](https://arxiv.org/abs/2210.09879) (ICLR 2023).

We modified the code to process three-dimensional neuronal morphology mesh data rather than Cifar datasets.

## Installation

After cloning the repository, installation is executed with

```bash
cd t-simCNE
pip install .
```

## Neuronal Morphologies

![](./docs/source/_static/tsimcne_neuronal_morphologies.png)
**A** t-SimCNE trained unsupervised on the MICrONS dataset. A Network architecture and training strategy of t-SimCNE for unsupervised representation learning and dimensionality reduction. Figure reproduced from Böhm et al. (2023) @ ICLR 2023.
**B** Four example 2D images of neuronal morphologies that are input to the t-SimCNE network. 
**C** t-SimCNE embedding of excitatory neurons, with points (embeddings) filtered and colored by assigned cortical layer of Weis et al. (2025). 
**D** t-SimCNE embedding from (C) colored by the soma depth of the respective neuron (in µm) relative to the pia. 
**E** t-SimCNE embedding from (C) colored by expert-defined excitatory cell types.


## Data

To apply this method to neuronal morphology data, we generate two-dimensional projections of the three-dimensional meshes. We evaluate two projection approaches. 

In projection `color`, we render each neuron from a fixed orientation: a standardized side view is captured under fixed rotation and scaling, showing the morphology aligned with the apical dendrite pointing upward. This yields consistent 2D silhouettes across neurons.

In projection `depth`, we retain partial 3D information by encoding the depth (z-axis) of each vertex through a continuous color map (dark-to-light gradient).

Data is expected to be in the following format for the two projection variants:

```text
data
├── dataset/
│   ├── color/
│   │   ├── 864691134884741370_0.png
│   │   ├── 864691134884741626_0.png
│   │   └── ...
│   └── depth/
│       ├── 864691134884741370_0.png
│       ├── 864691134884741626_0.png
│       └── ...
├── dataset_creation.py
```

## Reference

If you use the code, please cite the original paper and the dissertation:

```text
@inproceedings{boehm2023unsupervised,
  title={Unsupervised visualization of image datasets using contrastive learning},
  author={B{\"o}hm, Jan Niklas and Berens, Philipp and Kobak, Dmitry},
  booktitle={International Conference on Learning Representations},
  year={2023},
}

@article{hansel2025learning,
  title={Learning the shape of neurons: Representation learning, generative modeling and hierarchical clustering},
  author={Hansel, Laura},
  year={2025}
}
```