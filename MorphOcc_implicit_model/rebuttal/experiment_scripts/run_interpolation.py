import torch
import numpy as np
import pandas as pd
from sklearn.manifold import TSNE
from os.path import join
from sklearn.metrics.pairwise import cosine_distances

from implicitmorph import modules, utils, sdf_meshing, dataio


def main():
    opt = utils.get_args()
    opt = dataio.check_n_files(opt)

    checkpoints_dir = join(opt.root_path, 'checkpoints')
    checkpoint_path = join(checkpoints_dir, opt.checkpoint)

    decoder = modules.NeuronDecoder(opt, checkpoint_path)
    decoder.eval()

    dataset, id_list = dataio.create_dataset('train', opt, rank=0, return_id_list=True)

    # pkl file is created in experiment_scripts/test.py
    perplexity = 30
    mode = 'train'
    pkl_file = f'tsne_{perplexity}_df.pkl'
    pkl_path = join(opt.root_path, 'tsne', mode, pkl_file)

    try:
        df = pd.read_pickle(pkl_path)
    except FileNotFoundError:
        print('Dataframe does not exist. Run experiment_scripts/test.py first!')
        exit()

    summaries_dir = join(opt.root_path, 'interpolation')

    # reconstruction of first neuron in list
    neuron_ids = [int(item) for item in opt.neuron_id.split(',')]

    for neuron_id in neuron_ids:
        segment_split = id_list[neuron_id]

        out_dir = join(summaries_dir, f'interpolation_of_neuron_{neuron_id}')
        utils.cond_mkdir(out_dir)

        ref_code = np.array(df[df['segment_split'] == segment_split]['shape_codes'].item())

        shape_codes = []
        for _, row in df['shape_codes'].items():
            shape_codes.append(np.array(row))
        shape_codes = np.array(shape_codes)

        dists = cosine_distances(shape_codes, [ref_code])
        dists[neuron_id] = np.inf
        # dists[neuron_id] = -np.inf

        neighbor_segment_split, neighbor_id = id_list[np.argmin(dists)], np.argmin(dists)
        # neighbor_segment_split, neighbor_id = id_list[np.argmax(dists)], np.argmax(dists)
        neighbor_code = df[df['segment_split'] == neighbor_segment_split]['shape_codes'].item()

        codes = np.zeros_like(ref_code)
        factors = np.arange(0,1.1,0.05)
        for a in factors:
            codes = np.vstack((codes, (1-a) * ref_code + a * neighbor_code))
        codes = codes[1:]

        # clustering
        stacked_shape_codes = np.vstack((shape_codes, ref_code, neighbor_code, codes))

        perplexity = 30
        clustering = TSNE(n_components=2, perplexity=perplexity).fit_transform(stacked_shape_codes)

        df_tsne = pd.DataFrame()
        df_tsne['codes'] = list(stacked_shape_codes)
        df_tsne['tsne_x'] = clustering[:,0]
        df_tsne['tsne_y'] = clustering[:,1]
        df_tsne['color'] = ['latent code'] * len(shape_codes) + ['reference', 'neighbor'] + ['interpolated'] * len(codes)
        utils.plot_tsne(df_tsne, name='color', savepath=join(out_dir, f'tsne_interpolated_neuron_{neuron_id}_and_{neighbor_id}'))
        df_tsne.to_pickle(join(out_dir, f'df_interpolation_neuron_{neuron_id}_and_{neighbor_id}.pkl'))

        # reconstruct interpolated shapes
        for a, code in zip(factors, codes):
            print(f'[INFO] starting to reconstruct neuron {a:.3f}.')
            out = f'{(opt.experiment_name).split("/")[-1]}_interpolation_neuron_{neuron_id}_and_{neighbor_id}_{a:.3f}_{opt.resolution}'
            print('[INFO] create mesh.')
            sdf_meshing.create_mesh_bb(decoder, dataset, opt, out+'_mesh', N=opt.resolution, shape_code=torch.Tensor([code]), neuron_id=neuron_id, neuron_id2=neighbor_id, path=out_dir)

            # refine mesh
            sdf_meshing.refine_mesh(out_dir, out+'_mesh', percentage_threshold=0.75)

if __name__ == '__main__':
    main()
