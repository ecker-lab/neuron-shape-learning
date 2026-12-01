import os
import argparse
import pandas as pd

from ccp import classify_run_net, cluster_run_net



def parse_args():
    '''PARAMETERS'''
    parser = argparse.ArgumentParser('Testing')
    parser.add_argument('--log_dir', type=str, required=True, default='logs/experiment_name', help='path where experiment is stored')
    parser.add_argument('--data_path', type=str, default='/scratch/usr/nimpede1/pcs_v7_volume_rotation', help='path where data is stored')
    return parser.parse_args()


def prepare_df(args, df):
    df['embeddings'] = df.apply(lambda row: [row['tsimcne_x'], row['tsimcne_y']], axis=1)
    df.rename(columns={'label': 'gt'}, inplace=True)
    df.rename(columns={'tsimcne_x': 'tsne_x'}, inplace=True)
    df.rename(columns={'tsimcne_y': 'tsne_y'}, inplace=True)
    df.drop(columns=['label_names'], inplace=True)
    df['pred'] = 11
    # insert columns for mode and mode_finetune
    df_mode = pd.read_pickle(f'{args.data_path}/df_mode_mode-finetune.pkl')
    df = df.merge(df_mode, on='segment_split')
    return df


def main(args):
    print(f'Run classsification for {args.log_dir}..')
    if not os.path.exists(f'{args.log_dir}/embeddings.pkl'):
        df = pd.read_pickle(f'{args.log_dir}/df.pkl')
        df = prepare_df(args, df)
        df.to_pickle(f'{args.log_dir}/embeddings.pkl')
    else:
        df = pd.read_pickle(f'{args.log_dir}/embeddings.pkl')

    classify_run_net(args.log_dir, args.data_path)
    cluster_run_net(args.log_dir, args.data_path)


if __name__ == '__main__':
    args = parse_args()
    main(args)