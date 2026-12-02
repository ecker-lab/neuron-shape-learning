import argparse

from ccp import cluster_run_net_ablation, cluster_run_net_ablation_parameter, cluster_run_net_n_neurons


def parse_args():
    '''PARAMETERS'''
    parser = argparse.ArgumentParser('Testing')
    parser.add_argument('--log_dir', type=str, required=True, help='Experiment root')
    parser.add_argument('--datapath', type=str, default='/scratch/usr/nimpede1/pcs_v7_volume_rotation', help='path where data is stored')
    return parser.parse_args()


def main(args):
    experiment_dir = 'log/neurons/' + args.log_dir
    cluster_run_net_ablation(experiment_dir)
    cluster_run_net_ablation_parameter(args.datapath, experiment_dir)
    cluster_run_net_n_neurons(experiment_dir, args.datapath)

if __name__ == '__main__':
    args = parse_args()
    main(args)
