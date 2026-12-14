from os.path import join

from implicitmorph import modules, utils, sdf_meshing, dataio


def main():
    opt = utils.get_args()
    opt = dataio.check_n_files(opt)

    checkpoints_dir = join(opt.root_path, 'checkpoints')
    checkpoint_path = join(checkpoints_dir, opt.checkpoint)

    decoder = modules.NeuronDecoder(opt, checkpoint_path)
    decoder.eval()

    neuron_id = [int(item) for item in opt.neuron_id.split(',')]
    # change mode to test for test reconstructions
    mode = 'train'
    out_dir = join(opt.root_path, 'tsne', mode)
    dataset, id_list = dataio.create_dataset(mode, opt, rank=0, return_id_list=True)

    # clustering
    if opt.n_shapes > 1:
        for perplexity in [12, 20, 30, 50]:
            utils.clustering_plot(decoder, dataset, id_list[:opt.n_shapes], opt, perplexity, path=out_dir)

    # reconstruction
    for nid in neuron_id:
        print(f'[INFO] starting to reconstruct neuron {nid}.')
        out = f'{(opt.experiment_name).split("/")[-1]}_{mode}_{nid}_{opt.resolution}'
        out_dir = join(opt.root_path, 'reconstructions', mode)
        print('[INFO] create mesh.')
        sdf_meshing.create_mesh_bb(decoder, dataset, opt, out+'_mesh', N=opt.resolution, neuron_id=nid, path=out_dir)
        sdf_meshing.refine_mesh(out_dir, out+'_mesh', percentage_threshold=0.75)
        print('[INFO] create GT pointcloud.')
        sdf_meshing.create_gt_pointcloud(dataset, opt, out+'_GT', neuron_id=nid, path=out_dir)


if __name__ == '__main__':
    main()
