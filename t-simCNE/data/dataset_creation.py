import numpy as np
from os.path import join
import trimesh
import pickle
import matplotlib.pyplot as plt
import os
from pathlib import Path
from tqdm import tqdm
import multiprocessing as mp

mask_dir = "/usr/users/agecker/datasets/neuron_morphology_baylor/mnt/dj-stor01/microns/minnie65/auto_proof_meshes_v7"
mesh_dir = "/usr/users/agecker/datasets/neuron_morphology_baylor/mnt/dj-stor01/microns/minnie65/decimated_meshes"
pointcloud_path = (
    "/usr/users/agecker/datasets/neuron_morphology_baylor/pcs_v7_volume_rotation"
)


def load_mask(segment_split, mask_type):
    path = Path(
        join(
            mask_dir,
            f"{segment_split}_auto_proof_v7_{mask_type}_mesh_faces_proofread.npz",
        )
    )
    if path.exists():
        with np.load(path) as mask_file:
            mask = [mask_file["data"]]
        return mask
    else:
        return np.array([])


def load_mesh(mesh_dir, segment_split):
    segment_id = segment_split.split("_")[0]
    mesh_path = [
        filename for filename in os.listdir(mesh_dir) if filename.startswith(segment_id)
    ][0]
    import h5py

    with h5py.File(join(mesh_dir, mesh_path), "r") as f:
        vertices = f["vertices"][()].astype(np.float64)
        faces = f["faces"][()].reshape(-1, 3).astype(np.uint32)
        assert len(faces.shape) == 2
    return vertices, faces


def calculate_mask_wo_axon(f):
    neuron_mask = load_mask(f, "neuron")[0]
    axon_mask = load_mask(f, "axon")[0]
    mask_wo_axon = np.setdiff1d(neuron_mask, axon_mask)
    return [np.array(mask_wo_axon, dtype="uint32")]


def load_and_remove_axon(mesh_dir, segment_split):
    import trimesh

    vertices, faces = load_mesh(mesh_dir, segment_split)
    mask_wo_axon = calculate_mask_wo_axon(segment_split)[0]
    faces = np.array(faces[mask_wo_axon])
    mesh = trimesh.Trimesh(vertices, faces)
    mesh.remove_unreferenced_vertices()
    return mesh.vertices, mesh.faces


def center_coords(coords, soma_dict, center_type="soma", **kwargs):
    if center_type == "mean":
        return coords - np.mean(coords, axis=0, keepdims=True)
    else:
        neuron_id = str(kwargs.get("neuron_id"))
        if center_type == "soma":
            return coords - soma_dict[neuron_id]
        elif center_type == "soma_xz":
            soma = soma_dict[neuron_id]
            soma_xz = np.array([soma[0], 0, soma[2]])
            return coords - soma_xz


def norm_coords(coords, normalizing_constants, center_type="soma", per_shape=True):
    if per_shape:
        coord_max = np.amax(coords)
        coord_min = np.amin(coords)
    else:
        coord_max = normalizing_constants[center_type]["max"]
        coord_min = normalizing_constants[center_type]["min"]

    # soma/mean are shifted to optimally use the full volume
    coords = (coords - coord_min) / (coord_max - coord_min)
    coords -= 0.5
    coords *= 2.0
    # rotate y-axis
    coords = coords * -1
    return coords


def plot_mesh2d(mesh, nid):
    px = 1 / plt.rcParams["figure.dpi"]  # pixel in inches
    plt.subplots(figsize=(512 * px, 512 * px))
    plt.axis("scaled")
    plt.xlim((-1, 1))
    plt.ylim((-1, 1))
    plt.axis("off")

    p = f"dataset"
    if not os.path.exists(p):
        os.mkdir(p)
        os.mkdir(join(p, "color"))
        os.mkdir(join(p, "depth"))

    plt.axis("off")
    plt.scatter(mesh.vertices[:, 0], mesh.vertices[:, 1], s=1)
    plt.savefig(join(p, "color", f"{nid}.png"))
    plt.scatter(mesh.vertices[:, 0], mesh.vertices[:, 1], c=mesh.vertices[:, 2], s=1)
    plt.savefig(join(p, "depth", f"{nid}.png"))
    plt.close()


def _plot_write(*id_list):
    centering = "soma"
    normalization_per_shape = False

    with open(join(pointcloud_path, "normalizing_constants.pkl"), "rb") as f:
        normalizing_constants = pickle.load(f)

    with open(join(pointcloud_path, "idsplit2soma.pkl"), "rb") as f:
        soma_dict = pickle.load(f)

    for nid in tqdm(id_list):
        vertices, faces = load_and_remove_axon(mesh_dir, nid)
        vertices = center_coords(
            vertices, soma_dict, center_type=centering, neuron_id=nid
        )
        vertices = norm_coords(
            vertices,
            normalizing_constants,
            center_type=centering,
            per_shape=normalization_per_shape,
        )
        vertices = vertices * -1
        mesh = trimesh.Trimesh(vertices, faces)
        plot_mesh2d(mesh, nid)


def main():
    id_list = "splits"
    id_list = np.load(join(pointcloud_path, id_list, f"all.npy"), allow_pickle=True)

    nProc = 10

    batch_data = np.array_split(id_list, nProc)

    with mp.Pool(nProc) as p:
        res = p.starmap(_plot_write, batch_data)


if __name__ == "__main__":
    main()
