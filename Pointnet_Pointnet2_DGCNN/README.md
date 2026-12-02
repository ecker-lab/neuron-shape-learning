# Pytorch Implementation of PointNet, PointNet++ and DGCNN

This repo is the implementation for [PointNet](http://openaccess.thecvf.com/content_cvpr_2017/papers/Qi_PointNet_Deep_Learning_CVPR_2017_paper.pdf) and [PointNet++](http://papers.nips.cc/paper/7095-pointnet-deep-hierarchical-feature-learning-on-point-sets-in-a-metric-space.pdf) and [DGCNN](https://dl.acm.org/doi/epdf/10.1145/3326362) in pytorch for neuronal morphologies.

The repo is based on [Pointnet_Pointnet2_pytorch](https://github.com/yanx27/Pointnet_Pointnet2_pytorch).

## Install

The latest codes are tested on Ubuntu 16.04, CUDA10.1, PyTorch 1.6 and Python 3.7:
```
conda install pytorch==1.6.0 cudatoolkit=10.1 -c pytorch
```

## Run

```
python train_classification_neurons.py --model pointnet2_cls_ssg --epoch 300
python test_classification_neurons.py --log_dir <LOG_DIR>
python test_embeddings_neurons.py --log_dir <LOG_DIR>
python test_embeddings_neurons_ablation.py --log_dir <LOG_DIR>
```


## References

If you find the code useful, please consider citing the original code and papers, as well as the dissertation:

```
@article{Pytorch_Pointnet_Pointnet2,
      Author = {Xu Yan},
      Title = {Pointnet/Pointnet++ Pytorch},
      Journal = {https://github.com/yanx27/Pointnet_Pointnet2_pytorch},
      Year = {2019}
}

@article{hansel2025learning,
  title={Learning the shape of neurons: Representation learning, generative modeling and hierarchical clustering},
  journal = {https://dx.doi.org/10.53846/goediss-11691},
  author={Hansel, Laura},
  year={2025}
}
```