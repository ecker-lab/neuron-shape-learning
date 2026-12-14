from os.path import join, exists
import pandas as pd

from implicitmorph import modules, utils, classifiers, dataio


def main():
    opt = utils.get_args()

    checkpoints_dir = join(opt.root_path, 'checkpoints')
    checkpoint_path = join(checkpoints_dir, opt.checkpoint)
    classifier_dir = join(opt.root_path, 'classifier')
    utils.cond_mkdir(classifier_dir)

    decoder = modules.NeuronDecoder(opt, checkpoint_path)
    decoder.eval()

    latent_df_path = join(classifier_dir, 'df_latent_label.pkl')
    if exists(latent_df_path):
        latent_df = pd.read_pickle(latent_df_path)
    else:
        dataset, id_list = dataio.create_dataset('train', opt, rank=0, return_id_list=True)
        if opt.model == 'encoder-decoder' or opt.model == 'occnet':
            latent_embeddings = utils.get_embeddings_encdec(decoder, dataset, id_list)
        elif opt.model == 'occnet_unconditional':
            latent_embeddings = decoder.module.get_z_from_prior((opt.n_shapes,))
        else:
            latent_embeddings = decoder.module.means.detach().cpu()
        print(len(latent_embeddings), len(id_list))
        latent_df = pd.DataFrame(data={'latent_emb':list(latent_embeddings),'segment_split': id_list})

        # label_df = pd.read_pickle('/usr/users/pede1/morphology/data/neuron_morphology_baylor/df_labels_Microns_v7.pkl')
        label_df = pd.read_pickle('/usr/users/pede1/morphology/data/neuron_morphology_baylor/df_labels_spine_densitites.pkl')
        latent_df = latent_df.merge(label_df, on='segment_split')
        latent_df.to_pickle(latent_df_path)

    # layer classifier
    df_erg = classifiers.run_layer_classifier(latent_df, latent_df, opt.root_path)
    df_erg.to_pickle(join(classifier_dir, 'df_layer_classifier.pkl'))

    # cell type classifier
    df_erg = classifiers.run_cell_type_classifier(latent_df, latent_df, opt.root_path)
    df_erg.to_pickle(join(classifier_dir, 'df_cell_type_classifier.pkl'))

    # # coarse cell type classifier
    df_erg = classifiers.run_ei_classifier(latent_df, latent_df, opt.root_path)
    df_erg.to_pickle(join(classifier_dir, 'df_cell_type_coarse_classifier.pkl'))


if __name__ == '__main__':
    main()
