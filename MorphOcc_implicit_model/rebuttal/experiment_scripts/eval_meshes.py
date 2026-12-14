import os
import torch
import trimesh
import numpy as np
from os.path import join
import pandas as pd
from tqdm import tqdm

from implicitmorph import modules, utils, dataio
from implicitmorph.mesh_utils.eval import MeshEvaluator
from implicitmorph.mesh_utils import sample_mesh, generate_mesh, mesh_utils
    

def evaluate(test_loader, surface_level, out_file, out_file_class, mesh_dir, pointcloud_dir, points_dir, points_hard_neg_dir):
    '''
    From Occupancy Networks repository: https://github.com/autonomousvision/occupancy_networks
    '''
    # Evaluator
    evaluator = MeshEvaluator(surface_level=surface_level, n_points=100000)
    base_mesh_dir = mesh_dir
    base_pointcloud_dir = pointcloud_dir
    base_points_dir = points_dir
    base_points_hard_neg_dir = points_hard_neg_dir

    # Evaluate all classes
    eval_dicts = []
    for it, data in enumerate(tqdm(test_loader)):
        if data is None:
            print('Invalid data.')
            continue

        # Get index etc.
        idx = data['idx'].item()
        modelname = data['model'][0]
        category_id = data['category'][0]
        category_name = data['category_name'][0]

        mesh_dir = join(base_mesh_dir, category_id)
        pointcloud_dir = join(base_pointcloud_dir, category_id)
        points_dir = join(base_points_dir, category_id)
        points_hard_neg_dir = join(base_points_hard_neg_dir, category_id)

        # Evaluate
        pointcloud_tgt = data['pointcloud_chamfer'].squeeze(0).numpy()
        normals_tgt = data['pointcloud_chamfer_normals'].squeeze(0).numpy()
        points_tgt = data['points_iou'].squeeze(0).numpy()
        occ_tgt = data['points_iou_occ'].squeeze(0).numpy()
        points_hard_neg_tgt = data['points_hard_neg_iou'].squeeze(0).numpy()
        occ_hard_neg_tgt = data['points_hard_neg_iou_occ'].squeeze(0).numpy()

        # Evaluating mesh and pointcloud
        # Start row and put basic information inside
        eval_dict = {
            'idx': idx,                     # id of object in [0, N]
            'class id': category_id,        # ShapeNet: yes, Neurons: do not have categories -> all 0
            'class name': category_name,    # ShapeNet: yes, Neurons: do not have categories -> all 'neuron'
            'modelname': modelname,         # Neurons: segment_split
        }
        eval_dicts.append(eval_dict)

        # Evaluate reconstructed mesh
        mesh_file = join(mesh_dir, '%s.off' % modelname)

        if os.path.exists(mesh_file):
            mesh = trimesh.load(mesh_file, process=False)
            eval_dict_mesh = evaluator.eval_mesh(
                mesh, pointcloud_tgt, normals_tgt, points_tgt, occ_tgt, points_hard_neg_tgt, occ_hard_neg_tgt)
            for k, v in eval_dict_mesh.items():
                eval_dict[k + ' (mesh)'] = v
        else:
            print('Warning: mesh does not exist: %s' % mesh_file)

        # Evaluate point cloud
        # pointcloud_file = os.path.join(
        #     pointcloud_dir, '%s.ply' % modelname)

        # if os.path.exists(pointcloud_file):
        #     pointcloud = mesh_utils.load_pointcloud(pointcloud_file)
        #     eval_dict_pcl = evaluator.eval_pointcloud(
        #         pointcloud, pointcloud_tgt)
        #     for k, v in eval_dict_pcl.items():
        #         eval_dict[k + ' (pcl)'] = v
        # else:
        #     print('Warning: pointcloud does not exist: %s'
        #             % pointcloud_file)
            
        # Evaluate points
        # points_file = os.path.join(
        #     points_dir, '%s.npz' % modelname)

        # if os.path.exists(points_file):
        #     points_dict = np.load(points_file)
        #     points, occ = points_dict['points'], points_dict['occupancy']
        #     eval_dict_pcl = evaluator.eval_points(points, occ, occ_tgt)
        #     for k, v in eval_dict_pcl.items():
        #         eval_dict[k + ' (points)'] = v
        # else:
        #     print('Warning: points does not exist: %s'
        #             % points_file)

    # Create pandas dataframe and save
    eval_df = pd.DataFrame(eval_dicts)
    eval_df.set_index(['idx'], inplace=True)
    eval_df.to_pickle(out_file)

    # Create CSV file  with main statistics
    eval_df_class = eval_df.groupby(by=['class name']).mean()
    eval_df_class.to_csv(out_file_class)

    # Print results
    eval_df_class.loc['mean'] = eval_df_class.mean()
    print(eval_df_class)


def main():
    opt = utils.get_args()
    opt = dataio.check_n_files(opt)

    print(f'[INFO] Number of shape codes in training: {opt.n_shapes}.')

    out_data_dir = join('./data', opt.dataset, opt.centering)
    utils.cond_mkdir(out_data_dir)

    checkpoints_dir = join(opt.root_path, 'checkpoints')
    checkpoint_path = join(checkpoints_dir, opt.checkpoint)

    # Output folders
    generation_dir = join(opt.root_path, 'eval_meshes_100')
    utils.cond_mkdir(generation_dir)
    out_file = os.path.join(generation_dir, 'eval_meshes_full.pkl')
    out_file_class = os.path.join(generation_dir, 'eval_meshes.csv')
    mesh_dir = join(generation_dir, 'meshes')
    pointcloud_dir = join(generation_dir, 'pointclouds')
    point_dir = join(generation_dir, 'points')
    point_hard_neg_dir = join(generation_dir, 'points_hard_neg')
    utils.cond_mkdir(mesh_dir)
    utils.cond_mkdir(pointcloud_dir)
    utils.cond_mkdir(point_dir)
    utils.cond_mkdir(point_hard_neg_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    decoder = modules.NeuronDecoder(opt, checkpoint_path)
    decoder.to(device)
    decoder.eval()

    dataset = dataio.create_dataset('train', opt, rank=0, n_shapes=opt.test_n_shapes)

    print('[INFO] Generate GT samples and pointclouds.')
    sample_mesh.sample_mesh(dataset, out_data_dir)

    print('[INFO] Generate reconstructed meshes and pointclouds.')
    generate_mesh.generate(opt, decoder, dataset, out_data_dir, point_dir, point_hard_neg_dir, mesh_dir, pointcloud_dir)

    # Test Dataset and Loader for evaluation
    test_dataset = dataio.TestDataset(n_files=opt.test_n_shapes, ids=dataset.local_ids, files=dataset.local_files, category_ids=dataset.local_classes, category_names=dataset.local_labels, data_dir=out_data_dir)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=1, num_workers=0, shuffle=False)

    print('[INFO] Evaluate meshes.')
    evaluate(test_loader, opt.surface_level, out_file, out_file_class, mesh_dir, pointcloud_dir, point_dir, point_hard_neg_dir)


if __name__ == '__main__':
    main()
