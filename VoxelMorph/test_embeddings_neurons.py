
import argparse
import os
import pandas as pd

from ccp import classify_run_net, cluster_run_net, cluster_run_net_ablation_parameter


def parse_args():
    '''PARAMETERS'''
    parser = argparse.ArgumentParser('Testing')
    parser.add_argument('--log_dir', type=str, required=True, help='Experiment root')
    parser.add_argument('--datapath', type=str, default='/scratch/usr/nimpede1/pcs_v7_volume_rotation', help='path where data is stored')
    return parser.parse_args()


def main(args):
    log_dir = 'embeddings/' + args.log_dir

    if not os.path.exists('%s/embeddings.pkl' % log_dir):
        print('Embeddings do not exist!')
        exit()
    
    df = pd.read_pickle('%s/embeddings.pkl' % log_dir)
    df.rename(columns={"latent_emb": "embeddings"}, inplace=True)
    df.to_pickle(os.path.join(log_dir, 'embeddings.pkl'))

    # NOTE: to reproduce all results, run one after the other
    classify_run_net(args.log_dir, args.datapath)
    # cluster_run_net(log_dir, args.datapath)
    # cluster_run_net_ablation_parameter(args.datapath, log_dir)

if __name__ == '__main__':
    args = parse_args()
    main(args)