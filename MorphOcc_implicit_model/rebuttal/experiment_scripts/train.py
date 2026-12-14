from os.path import join
import random
import torch
import numpy as np
import torch.multiprocessing as mp
import torch.distributed as dist
from torch.utils.data import DataLoader, DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP

from implicitmorph import utils, dataio, modules, modules_baselines, training
from implicitmorph.loss_functions import ImplicitLoss, OccupancyKLDLoss, OccupancyLoss, SirenLoss, OccupancyNetworkLoss, DeepSDFLoss


def main():
    opt = utils.get_args()

    summaries_dir = join(opt.root_path, 'summaries')
    checkpoints_dir = join(opt.root_path, 'checkpoints')
    utils.cond_mkdir(opt.root_path)
    utils.cond_mkdir(summaries_dir)
    utils.cond_mkdir(checkpoints_dir)
    print('create new repo at', opt.root_path)

    opt = dataio.check_n_files(opt)
    
    # opt = utils.check_git(opt)
    utils.save_config(opt)

    init_seeds(opt.seed)

    mp.spawn(start,
        args=(opt.world_size, opt),
        nprocs=opt.world_size,
        join=True)


def start(rank, world_size, opt):
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    device = f'cuda:{rank}'

    train_dataset = dataio.create_dataset('train', opt, rank)
    sampler = DistributedSampler(train_dataset)
    train_dataloader = DataLoader(train_dataset, batch_size=opt.batch_size, pin_memory=False, sampler=sampler, num_workers=0)

    print('dataset length', len(train_dataset), 'dataloader length', len(train_dataloader))

    val_dataset = dataio.create_dataset('val', opt, rank)
    val_dataloader = DataLoader(val_dataset, batch_size=10, shuffle=False, num_workers=0)
    
    torch.cuda.set_device(device)

    if opt.model == 'wiesner':
        model = modules_baselines.Wiesner2022DeepSDF(n_shapes=train_dataset.n_files, shape_dim=opt.shape_dim, hidden_features=opt.hidden_features, num_hidden_layers=opt.num_hidden_layers)
    elif opt.model == 'encoder-decoder':
        model = modules.EncoderDecoder(nonlinearity=opt.nonlinearity, mode=opt.mode, in_features=3, hidden_features=opt.hidden_features, num_hidden_layers=opt.num_hidden_layers, shape_dim=opt.shape_dim, normalize_embeddings=opt.normalize_embeddings, encoder=opt.encoder, variational=opt.variational, use_amp=opt.use_amp)
    elif opt.model == 'deepsdf':
        model = modules_baselines.DeepSDF(n_shapes=train_dataset.n_files, hidden_features=opt.hidden_features, num_hidden_layers=opt.num_hidden_layers, shape_dim=opt.shape_dim)
    elif opt.model == 'occnet':
        model = modules_baselines.OccupancyNetwork(hidden_features=opt.hidden_features, shape_dim=opt.shape_dim)
    elif opt.model == 'occnet_unconditional':
        model = modules_baselines.OccupancyNetwork_unconditional(hidden_features=opt.hidden_features, shape_dim=opt.shape_dim)
    else:
        model = modules.SirenAutoDecoder(nonlinearity=opt.nonlinearity, mode=opt.mode, n_shapes=train_dataset.n_files, hidden_features=opt.hidden_features, num_hidden_layers=opt.num_hidden_layers, shape_dim=opt.shape_dim, normalize_embeddings=opt.normalize_embeddings, use_amp=opt.use_amp)

    model = model.to(device)
    model = DDP(model, device_ids=[device], output_device=device, find_unused_parameters=True)

    print('model device', model.device, device, rank)

    losses = {
        'sdf':SirenLoss(),
        'occupancy_kld':OccupancyKLDLoss(),
        'occupancy_loss_wo_latent':OccupancyLoss(),
        'occnet_loss':OccupancyNetworkLoss(),
        'occnet_loss_unconditional':OccupancyNetworkLoss(unconditional=True),
        'deepsdf_loss':DeepSDFLoss(),
        'loss':ImplicitLoss(bce_loss=opt.bce_loss, latent_kld_loss=opt.latent_kld_loss, latent_kld_prior_loss=opt.latent_kld_prior_loss, latent_norm_loss=opt.latent_norm_loss, latent_norm_siren_loss=opt.latent_norm_siren_loss, normals_loss=opt.normals_loss, occ_boundary_loss=opt.occ_boundary_loss, inter_loss=opt.inter_loss, grad_loss=opt.grad_loss)
        }
    loss_fn = losses[opt.loss]

    training.train(opt, rank=rank, model=model, train_dataloader=train_dataloader, val_dataloader=val_dataloader, train_dataset=train_dataset, val_dataset=val_dataset, sampler=sampler, loss_fn=loss_fn, clip_grad=True)


def init_seeds(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


if __name__ == '__main__':
    main()
