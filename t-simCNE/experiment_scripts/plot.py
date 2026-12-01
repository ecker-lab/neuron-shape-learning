
import argparse
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np


def parse_args():
    '''PARAMETERS'''
    parser = argparse.ArgumentParser('Testing')
    parser.add_argument('--num_category', default=12, type=int, choices=[10, 40, 12],  help='training on ModelNet10/40 or Neurons')
    parser.add_argument('--log_dir', type=str, required=True, help='Experiment root')
    parser.add_argument('--num_votes', type=int, default=3, help='Aggregate classification scores with voting')
    parser.add_argument('--datapath', type=str, default='/scratch-emmy/usr/nimpede1/pcs_v7_volume_rotation', help='path where data is stored')
    parser.add_argument('--labeltype', type=str, default='cell_type', help='Label type')
    return parser.parse_args()


def plot(args, df):
    unique_labels = sorted(df['label_names'].dropna().unique())

    fig, ax = plt.subplots(1, 1, figsize=(8, 8))
    palette = 'Paired'

    sns.scatterplot(
        data=df[df['label'] == 11], 
        x='tsimcne_x', 
        y='tsimcne_y', 
        hue='label_names', 
        alpha=0.1, 
        palette=palette,
        linewidth=0,
        legend='full',
        s=20
        )
    sns.scatterplot(
        data=df[df['label'] != 11],
        x='tsimcne_x',
        y='tsimcne_y',
        hue='label_names',
        hue_order=unique_labels[:-1],
        ax=ax,
        palette=palette,
        # style='mode',
        alpha=1.0,
        linewidth=0,
        legend='full',
        s=20,
        )

    ax.set_aspect('equal')
    ax.axis('off')
    plt.legend(bbox_to_anchor=(1.05, 1), loc=2, borderaxespad=0.)
    # plt.tight_layout()
    plt.savefig(f'{args.log_dir}/tsimcne_all_{args.labeltype}.pdf')

    fig.clear()

    fig, ax = plt.subplots(1, 1, figsize=(8, 8))
    palette = 'Paired'

    sns.scatterplot(
        data=df[df['label'] != 11],
        x='tsimcne_x',
        y='tsimcne_y',
        hue='label_names',
        hue_order=unique_labels[:-1],
        ax=ax,
        palette=palette,
        # style='mode',
        alpha=1.0,
        linewidth=0,
        legend='full',
        s=20,
        )

    ax.set_aspect('equal')
    ax.axis('off')
    plt.legend(bbox_to_anchor=(1.05, 1), loc=2, borderaxespad=0.)
    # plt.tight_layout()
    plt.savefig(f'{args.log_dir}/tsimcne_labelids_{args.labeltype}.pdf')

def main(args):
    df = pd.read_pickle(f'{args.log_dir}/df.pkl')
    plot(args, df)


if __name__ == '__main__':
    args = parse_args()
    main(args)