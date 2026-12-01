import os
from skimage import io
import torch
from matplotlib import pyplot as plt
from os.path import join
import numpy as np
import seaborn as sns
import pandas as pd
from torchvision import transforms
from torch.utils.data import Dataset
from tsimcne.tsimcne import TSimCNE
import argparse
import datetime

label2int = {
                '23P':0,
                '4P':1,
                '5P-IT':2,
                '5P-NP':3,
                '5P-PT':4,
                '6P-CT':5,
                '6P-IT':6,
                'BC':7,
                'BPC':8,
                'MC':9,
                'NGC':10,
                'None':11
            }
int2label = {
                0:'23P',
                1:'4P',
                2:'5P-IT',
                3:'5P-NP',
                4:'5P-PT',
                5:'6P-CT',
                6:'6P-IT',
                7:'BC',
                8:'BPC',
                9:'MC',
                10:'NGC',
                11:'None',
            }


def parse_args():
    '''PARAMETERS'''
    parser = argparse.ArgumentParser('Testing')
    parser.add_argument('--log_dir', type=str, default='logs', help='path where experiment is stored')
    parser.add_argument('--data_path', type=str, default='/scratch/usr/nimpede1', help='path where data is stored')
    parser.add_argument('--projection', type=str, required=True, default='color', help='Options: "color" and "depth".')
    parser.add_argument('--id_list', type=str, default='splits-2025-02-28', help='Split folder.')
    return parser.parse_args()


def main(args):
    # get the neurons dataset
    imgs = f'{args.data_path}/single_view_volume_rotation/{args.projection}'
    ####

    pointcloud_path = f'{args.data_path}/pcs_v7_volume_rotation'
    train_ids = np.load(join(pointcloud_path, args.id_list, 'train.npy'), allow_pickle=True)
    test_ids = np.load(join(pointcloud_path, args.id_list, 'test.npy'), allow_pickle=True)

    label_file = f'{pointcloud_path}/df_labels_Microns_v7.pkl'
    label_type = 'cell_type'

    timestr = str(datetime.datetime.now().strftime('%Y-%m-%d_%H-%M'))
    experiment_name = f'{timestr}_{args.projection}-{args.id_list}'
    out_dir = join(args.log_dir, experiment_name)
    if not os.path.exists(out_dir):
        os.makedirs(out_dir)


    class SingleView2dDataset(Dataset):
        """Neuron single view 2D dataset."""

        def __init__(self, root_dir, id_list, label_file, label_type, transform=None):
            """
            Arguments:
                csv_file (string): Path to the csv file with annotations.
                root_dir (string): Directory with all the images.
                transform (callable, optional): Optional transform to be applied
                    on a sample.
            """
            self.root_dir = root_dir
            self.transform = transform
            self.neuron_ids = id_list
            self.labels = self.get_labels(label_file, label_type)

        def __len__(self):
            return len(self.neuron_ids)
        
        def get_label_df(self, df, label, segment_split):
            try:
                label = df[df['segment_split'] == segment_split][label].item()
            except ValueError:
                label = 'None'
            return label

        def get_labels(self, label_file, label_type):
            df = pd.read_pickle(label_file)
            labels = np.array([self.get_label_df(df, label_type, segment_split) for segment_split in self.neuron_ids])
            labels_int = np.array([label2int[label] for label in labels])
            return labels_int

        def __getitem__(self, idx):
            img_name = os.path.join(self.root_dir,
                                    f'{self.neuron_ids[idx]}.png')
            image = io.imread(img_name)
            image = image[:,:,:3]

            if self.transform:
                image = self.transform(image)

            label = self.labels[idx]

            return image, label


    dataset_train = SingleView2dDataset(root_dir=imgs, id_list=train_ids, label_file=label_file, label_type=label_type, transform=
        transforms.Compose([
        transforms.ToTensor(),
        transforms.Resize(128),
        transforms.RandomCrop(112),
        transforms.ToPILImage()
    ]))
    dataset_test = SingleView2dDataset(root_dir=imgs, id_list=test_ids, label_file=label_file, label_type=label_type, transform=
        transforms.Compose([
        transforms.ToTensor(),
        transforms.Resize(128),
        transforms.RandomCrop(112),
        transforms.ToPILImage()
    ]))
    dataset_full = torch.utils.data.ConcatDataset([dataset_train, dataset_test])

    # create the object (here we run t-SimCNE with fewer epochs
    # than in the paper; there we used [1000, 50, 450]).
    # tsimcne = TSimCNE(total_epochs=[1, 1, 1], batch_size=256)
    tsimcne = TSimCNE(total_epochs=[1000, 50, 450], batch_size=256)

    # train on the augmented/contrastive dataloader (this takes the most time)
    tsimcne.fit(dataset_full)

    # map the original images to 2D
    Y, backbone_features = tsimcne.transform(dataset_full, return_backbone_feat=True)

    # get the original labels from the dataset
    labels = [lbl for img, lbl in dataset_full]
    neuron_ids = np.concatenate([dataset_train.neuron_ids, dataset_test.neuron_ids])

    df = pd.DataFrame()
    df['segment_split'] = neuron_ids
    df['tsimcne_x'] = Y[:,0]
    df['tsimcne_y'] = Y[:,1]
    df['label'] = labels
    label_names = [int2label[l] for l in df['label'].values]
    df['label_names'] = label_names
    df.to_pickle(join(out_dir, "df.pkl"))

    # plot the data
    fig = plt.figure()
    sns.scatterplot(data=df[df['label'] == 11], x='tsimcne_x', y='tsimcne_y', hue='label_names', alpha=0.1, palette="tab20")
    sns.scatterplot(data=df[df['label'] != 11], x='tsimcne_x', y='tsimcne_y', hue='label_names', alpha=1.0, palette="tab20", hue_order=sorted(df[df['label_names']!='None']['label_names']))
    plt.legend(bbox_to_anchor=(1.05, 1), loc=2, borderaxespad=0.)
    fig.savefig(join(out_dir, "tsimcne_all.png"), bbox_inches='tight')

    fig.clear()
    
    sns.scatterplot(data=df[df['label'] != 11], x='tsimcne_x', y='tsimcne_y', hue='label_names', palette="tab20", hue_order=sorted(df[df['label_names']!='None']['label_names']))
    plt.legend(bbox_to_anchor=(1.05, 1), loc=2, borderaxespad=0.)
    fig.savefig(join(out_dir, "tsimcne_labelids.png"), bbox_inches='tight')


if __name__=="__main__": 
    args = parse_args()
    main(args)