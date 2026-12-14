from os.path import join
import numpy as np
import pandas as pd
import pickle
from scipy.spatial.distance import cdist

from implicitmorph import modules, utils, sdf_meshing, dataio


def main():
    opt = utils.get_args()
    opt = dataio.check_n_files(opt)

    checkpoints_dir = join(opt.root_path, 'checkpoints')
    checkpoint_path = join(checkpoints_dir, opt.checkpoint)

    model = modules.NeuronDecoder(opt, checkpoint_path)
    model.eval()

    summaries_dir = join(opt.root_path, 'neuron_retrieval')

    # load and reconstruct query neurons
    mode = 'test'

    neuron_ids = [int(item) for item in opt.neuron_id.split(',')]
    test_dataset, _ = dataio.create_dataset(mode, opt, rank=0, return_id_list=True)

    shape_codes = np.zeros((len(neuron_ids), opt.shape_dim))
    for i, nid in enumerate(neuron_ids):
        pointcloud = test_dataset.__getsinglepointcloud__(nid)
        shape_codes[i] = model.module.encoder(pointcloud)['shape_code'].detach().cpu()

    # reconstruction
    for nid in neuron_ids:
        out_dir = join(summaries_dir, f'neuron_retrieval_of_neuron_{nid}')
        utils.cond_mkdir(out_dir)
        print(f'[INFO] starting to reconstruct neuron {nid}.')
        out = f'{(opt.experiment_name).split("/")[-1]}_{mode}_{nid}_{opt.resolution}'
        print('[INFO] create mesh.')
        sdf_meshing.create_mesh_bb(model, test_dataset, opt, out+'_mesh', N=opt.resolution, neuron_id=nid, path=out_dir)
        print('[INFO] create GT pointcloud.')
        sdf_meshing.create_gt_pointcloud(test_dataset, opt, out+'_GT', neuron_id=nid, path=out_dir)

    
    # load train shapes and retrieve most similar neurons for query neurons
    mode = 'train'

    train_dataset, train_id_list = dataio.create_dataset(mode, opt, rank=0, return_id_list=True)

    df = pd.read_pickle(join(opt.root_path, 'tsne', mode, 'tsne_30_df.pkl'))
    latents = np.stack(df['shape_codes'].values).astype(float)

    train_neighbor_neuron_id = []
    for i, nid in enumerate(neuron_ids):
        ref_code = shape_codes[i]
        dists_sc = cdist([ref_code], latents, metric='cosine')
        min5_sc = np.argsort(dists_sc)[0,1:6]
        train_neighbor_neuron_id.append(min5_sc)

    # reconstruction
    for org_id, nids in zip(neuron_ids, train_neighbor_neuron_id):
        nid = nids[0]
        print(f'[INFO] starting to reconstruct neuron {nid}.')
        out = f'{(opt.experiment_name).split("/")[-1]}_{mode}_orgid_{org_id}_{nid}_{opt.resolution}'
        print('[INFO] create mesh.')
        sdf_meshing.create_mesh_bb(model, train_dataset, opt, out+'_mesh', N=opt.resolution, neuron_id=nid, path=out_dir)
        for nid in nids:
            print('[INFO] create GT pointcloud.')
            out = f'{(opt.experiment_name).split("/")[-1]}_{mode}_orgid_{org_id}_{nid}_{opt.resolution}'
            sdf_meshing.create_gt_pointcloud(train_dataset, opt, out+'_GT', neuron_id=nid, path=out_dir)

    # labels
    labels = {}
    for i, (nid, idx) in enumerate(zip(neuron_ids, train_neighbor_neuron_id)):
        neighbor_segment_splits = train_id_list[idx]
        labels_nid = {}
        for neigid, id in zip(neighbor_segment_splits, idx):
            labels_nid[str(id)] = df[df['segment_split'] == neigid]['cell_type'].item()
        labels[nid] = labels_nid

    with open(join(out_dir,'labels.pkl'), 'wb') as f:
        pickle.dump(labels, f)


if __name__ == '__main__':
    main()
