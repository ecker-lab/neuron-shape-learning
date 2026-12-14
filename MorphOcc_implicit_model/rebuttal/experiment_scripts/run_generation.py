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

    decoder = modules.NeuronDecoder(opt, checkpoint_path)
    decoder.eval()

    dataset, id_list = dataio.create_dataset('train', opt, rank=0, return_id_list=True)

    # reconstruction of first neuron in list
    neuron_ids = [int(item) for item in opt.neuron_id.split(',')]

    shape_codes = []
    for _, row in df['shape_codes'].items():
        shape_codes.append(np.array(row))
    shape_codes = np.array(shape_codes)

    for neuron_id in neuron_ids:
        out_dir = join(opt.root_path, 'generation', f'generation_of_neuron_{neuron_id}')
        utils.cond_mkdir(out_dir)

        segment_split = id_list[neuron_id]
        ref_code = np.array(df[df['segment_split'] == segment_split]['shape_codes'].item())

        dists = cosine_distances(shape_codes, [ref_code])
        dists[neuron_id] = np.inf
        # dists[neuron_id] = -np.inf

        neighbor_segment_split, min_dist = id_list[np.argmin(dists)], np.min(dists)
        # neighbor_segment_split, neighbor_id = id_list[np.argmax(dists)], np.argmax(dists)
        neighbor_code = df[df['segment_split'] == neighbor_segment_split]['shape_codes'].item()

        # add noise
        gen_code_noise = ref_code + np.random.uniform(-min_dist, min_dist, ref_code.shape)

        # add noise to one dimension
        codes = np.zeros_like(ref_code)
        dims = [0,1,2,-2,-1]
        for dim in dims:
            code = ref_code.copy()
            code[dim] = neighbor_code[dim]
            codes = np.vstack((codes, code))
        codes = codes[1:]

        # clustering
        stacked_shape_codes = np.vstack((shape_codes, ref_code, gen_code_noise, codes))
        colors = ['latent code'] * len(shape_codes) + ['reference', 'generated'] + ['generated_dim'] * len(dims)

        perplexity = 30
        clustering = TSNE(n_components=2, perplexity=perplexity).fit_transform(stacked_shape_codes)

        df_tsne = pd.DataFrame()
        df_tsne['codes'] = list(stacked_shape_codes)
        df_tsne['tsne_x'] = clustering[:,0]
        df_tsne['tsne_y'] = clustering[:,1]
        df_tsne['color'] = colors
        utils.plot_tsne(df_tsne, name='color', savepath=join(out_dir, f'tsne_generated_neuron_{neuron_id}'))
        df_tsne.to_pickle(join(out_dir, f'df_generated_neuron_{neuron_id}.pkl'))

        # reconstruct original shape
        out = f'{(opt.experiment_name).split("/")[-1]}_original_neuron_{neuron_id}_{opt.resolution}'
        print('[INFO] create mesh.')
        sdf_meshing.create_mesh_bb(decoder, dataset, opt, out+'_mesh', N=opt.resolution, shape_code=torch.Tensor([ref_code]), neuron_id=neuron_id, path=out_dir)
        sdf_meshing.refine_mesh(out_dir, out+'_mesh', percentage_threshold=0.75)

        # reconstruct generated shapes
        out = f'{(opt.experiment_name).split("/")[-1]}_generated_neuron_{neuron_id}_{opt.resolution}'
        print('[INFO] create mesh.')
        sdf_meshing.create_mesh_bb(decoder, dataset, opt, out+'_mesh', N=opt.resolution, shape_code=torch.Tensor([gen_code_noise]), neuron_id=neuron_id, path=out_dir)
        # refine mesh
        sdf_meshing.refine_mesh(out_dir, out+'_mesh', percentage_threshold=0.75)

        for a, code in zip(dims, codes):
            print(f'[INFO] starting to reconstruct neuron with dim {a:.1f} changed.')
            out = f'{(opt.experiment_name).split("/")[-1]}_generated_neuron_{neuron_id}_dim_{a:.1f}_{opt.resolution}'
            print('[INFO] create mesh.')
            sdf_meshing.create_mesh_bb(decoder, dataset, opt, out+'_mesh', N=opt.resolution, shape_code=torch.Tensor([code]), neuron_id=neuron_id, path=out_dir)

            # refine mesh
            sdf_meshing.refine_mesh(out_dir, out+'_mesh', percentage_threshold=0.75)

if __name__ == '__main__':
    main()
