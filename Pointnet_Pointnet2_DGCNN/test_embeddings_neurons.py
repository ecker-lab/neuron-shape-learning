"""
Author: Benny
Date: Nov 2019
"""
from data_utils.NeuronDataLoader import NeuronDataLoader
import argparse
import numpy as np
import pandas as pd
import os
import torch
import logging
from tqdm import tqdm
import sys
import importlib

from ccp import classify_run_net, cluster_run_net


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = BASE_DIR
sys.path.append(os.path.join(ROOT_DIR, 'models'))


def parse_args():
    '''PARAMETERS'''
    parser = argparse.ArgumentParser('Testing')
    parser.add_argument('--use_cpu', action='store_true', default=False, help='use cpu mode')
    parser.add_argument('--gpu', type=str, default='0', help='specify gpu device')
    parser.add_argument('--batch_size', type=int, default=24, help='batch size in training')
    parser.add_argument('--num_category', default=12, type=int, choices=[10, 40, 12],  help='training on ModelNet10/40 or Neurons')
    parser.add_argument('--num_point', type=int, default=1024, help='Point Number')
    parser.add_argument('--log_dir', type=str, required=True, help='Experiment root')
    parser.add_argument('--use_normals', action='store_true', default=False, help='use normals')
    parser.add_argument('--use_uniform_sample', action='store_true', default=False, help='use uniform sampiling')
    parser.add_argument('--num_votes', type=int, default=3, help='Aggregate classification scores with voting')
    parser.add_argument('--datapath', type=str, default='/scratch/usr/nimpede1/pcs_v7_volume_rotation', help='path where data is stored')
    parser.add_argument('--labelfile', type=str, default='/scratch/usr/nimpede1/pcs_v7_volume_rotation/df_labels_Microns_v7.pkl', help='experiment root')
    parser.add_argument('--labeltype', type=str, default='cell_type', help='Label type')
    return parser.parse_args()


def main(args):
    def log_string(str):
        logger.info(str)
        print(str)

    '''HYPER PARAMETER'''
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    '''CREATE DIR'''
    experiment_dir = 'log/neurons/' + args.log_dir

    '''LOG'''
    args = parse_args()
    logger = logging.getLogger("Model")
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    file_handler = logging.FileHandler('%s/eval.txt' % experiment_dir)
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    log_string('PARAMETER ...')
    log_string(args)

    if not os.path.exists('%s/embeddings.pkl' % experiment_dir):
        df = run_embedding_extraction(experiment_dir, logger)
        df.to_pickle('%s/embeddings.pkl' % experiment_dir)

    classify_run_net(experiment_dir, args.datapath)
    cluster_run_net(experiment_dir, args.datapath)



def extract_embeddings(model, loader, num_class=12, vote_num=1):
    classifier = model.eval()

    embeddings, targets, predictions, neuron_ids = [], [], [], []

    for j, (points, target, neuron_id) in tqdm(enumerate(loader), total=len(loader)):
        if not args.use_cpu:
            points = points.cuda()
        for t in target:
            targets.append(t)

        points = points.transpose(2, 1)
        B, _, _ = points.shape

        vote_pool = torch.zeros(target.size()[0], num_class).cuda()

        for _ in range(vote_num):
            pred, _, embs = classifier(points)
            vote_pool += pred
        pred = vote_pool / vote_num
        pred_choice = pred.data.max(1)[1]

        # embs = embs.view(B, 1024).cpu().numpy()     # pointnet++
        # embs = embs.view(B, 4096).cpu().numpy()   # pointnet
        embs = embs.cpu().numpy()
        preds = pred_choice.cpu().numpy()
        for pred, emb, nid in zip(preds, embs, neuron_id):
            embeddings.append(emb)
            predictions.append(pred)
            neuron_ids.append(nid)

    return np.array(embeddings), np.array(targets), np.array(predictions), np.array(neuron_ids)

def run_embedding_extraction(experiment_dir, logger):
    def log_string(str):
        logger.info(str)
        print(str)

    '''MODEL LOADING'''
    num_class = args.num_category
    model_name = os.listdir(experiment_dir + '/logs')[0].split('.')[0]
    model = importlib.import_module(model_name)

    classifier = model.get_model(num_class, normal_channel=args.use_normals)
    if not args.use_cpu:
        classifier = classifier.cuda()

    checkpoint = torch.load(str(experiment_dir) + '/checkpoints/best_model.pth')
    classifier.load_state_dict(checkpoint['model_state_dict'])

    columns=['segment_split', 'embeddings', 'mode', 'gt', 'pred']
    df = pd.DataFrame(columns=columns)

    '''DATA LOADING'''
    for mode in ['val', 'train']:
        log_string(f'Load dataset {mode}...')
        
        args.id_list = 'splits-2025-02-28'
        dataset = NeuronDataLoader(root=args.datapath, args=args, split=mode, process_data=False)
        dataLoader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, shuffle=False, drop_last=False, num_workers=10)

        with torch.no_grad():
            embeddings, gt_labels, preds, segment_splits = extract_embeddings(classifier.eval(), dataLoader, vote_num=args.num_votes, num_class=num_class)
            log_string(f'Embeddings for {mode} set are extracted. {segment_splits.shape}, {embeddings.shape}, {gt_labels.shape}, {preds.shape}')

        df_mode = pd.DataFrame(data={'segment_split':list(segment_splits),'embeddings':list(embeddings),'mode': [mode]*len(embeddings), 'mode_finetune':['None']*len(embeddings), 'gt':gt_labels, 'pred':preds})
        df = pd.concat([df, df_mode], axis=0)

    for mode_finetune in ['val', 'train', 'test']:
        log_string(f'Load dataset {mode_finetune} of test dataset...')
        
        args.id_list = 'labels_splits_80-10-10'
        dataset = NeuronDataLoader(root=args.datapath, args=args, split=mode_finetune, process_data=False)
        dataLoader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, shuffle=False, drop_last=False, num_workers=10)

        with torch.no_grad():
            embeddings, gt_labels, preds, segment_splits = extract_embeddings(classifier.eval(), dataLoader, vote_num=args.num_votes, num_class=num_class)
            log_string(f'Embeddings for {mode_finetune} set are extracted. {segment_splits.shape}, {embeddings.shape}, {gt_labels.shape}, {preds.shape}')

        df_mode = pd.DataFrame(data={'segment_split':list(segment_splits),'embeddings':list(embeddings),'mode': ['test']*len(embeddings), 'mode_finetune':[mode_finetune]*len(embeddings), 'gt':gt_labels, 'pred':preds})
        df = pd.concat([df, df_mode], axis=0)

    return df


if __name__ == '__main__':
    args = parse_args()
    main(args)
