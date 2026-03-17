### System
import sys
import h5py
import nmslib
import pandas as pd
from tqdm import tqdm
import torch, os
import numpy as np

class Hnsw:
    def __init__(self, space='cosinesimil', index_params=None,
                 query_params=None, print_progress=True):
        self.space = space
        self.index_params = index_params
        self.query_params = query_params
        self.print_progress = print_progress

    def fit(self, X):
        index_params = self.index_params
        if index_params is None:
            index_params = {'M': 16, 'post': 0, 'efConstruction': 400}

        query_params = self.query_params
        if query_params is None:
            query_params = {'ef': 90}

        # this is the actual nmslib part, hopefully the syntax should
        # be pretty readable, the documentation also has a more verbiage
        # introduction: https://nmslib.github.io/nmslib/quickstart.html
        index = nmslib.init(space=self.space, method='hnsw')
        index.addDataPointBatch(X)
        index.createIndex(index_params, print_progress=self.print_progress)
        index.setQueryTimeParams(query_params)

        self.index_ = index
        self.index_params_ = index_params
        self.query_params_ = query_params
        return self

    def query(self, vector, topn):
        # the knnQuery returns indices and corresponding distance
        # we will throw the distance away for now
        indices, dist = self.index_.knnQuery(vector, k=topn)
        return indices

def to_percentiles(scores):
    from scipy.stats import rankdata
    scores = rankdata(scores, 'average')/len(scores)
    return scores

def pt2graph(wsi_h5, cls_pth, wsi_attention=None, mask=0.0, radius=9):
    from torch_geometric.data import Data as geomData
    from itertools import chain
    coords, features = np.array(wsi_h5['coords']), np.array(wsi_h5['features'])
    if wsi_attention:

        attention = np.array(wsi_attention["attention_scores"])

        percent_attens = to_percentiles(attention)
        index = np.where((percent_attens > mask) | (percent_attens <= 0.2))[0]
        coords = coords[index]
        features = features[index]
    assert coords.shape[0] == features.shape[0]
    num_patches = coords.shape[0]

    # node types from data_preparation/classfication_CONCH.py
    if cls_pth is not None:
        clss = torch.load(cls_pth)
        coords_cls, cls = clss.centroid, clss.patch_classify_type
        assert np.array_equal(coords, coords_cls)
        cls = torch.Tensor(cls)
    else:
        cls = None

    model = Hnsw(space='l2')
    model.fit(coords)
    a = np.repeat(range(num_patches), radius - 1)
    b = np.fromiter(chain(*[model.query(coords[v_idx], topn=radius)[1:] for v_idx in range(num_patches)]), dtype=int)
    edge_spatial = torch.Tensor(np.stack([a, b])).type(torch.LongTensor)

    model = Hnsw(space='l2')
    model.fit(features)
    a = np.repeat(range(num_patches), radius - 1)
    b = np.fromiter(chain(*[model.query(coords[v_idx], topn=radius)[1:] for v_idx in range(num_patches)]), dtype=int)
    edge_latent = torch.Tensor(np.stack([a, b])).type(torch.LongTensor)

    G = geomData(x=torch.Tensor(features),
                 edge_index=edge_spatial,
                 edge_latent=edge_latent,
                 centroid=torch.Tensor(coords),
                 patch_classify_type=cls,
                 )
    return G


def createDir_h5toPyG(h5_path, node_type_path, save_path, clinical_data_path, name, mask):
    clinical_data = pd.read_csv(clinical_data_path)
    clinical_data = clinical_data[clinical_data["cohert_name"] == name]
    slide_ids = list(clinical_data["slide_id"])
    # pbar = tqdm(os.listdir(h5_path))
    pbar = tqdm(slide_ids)
    for h5_fname in pbar:
        pbar.set_description('%s - Creating Graph' % (h5_fname))
        # try:
        if os.path.isfile(os.path.join(save_path, h5_fname + '.pt')):
            continue

        wsi_h5 = h5py.File(os.path.join(h5_path, h5_fname, f'{h5_fname}.h5'), "r")
        wsi_attention = h5py.File(os.path.join(h5_path, h5_fname, f'{h5_fname}_blockmap.h5'), "r")
        h5_fname_p = h5_fname.rstrip('.pt').replace('.h5', '')

        if node_type_path is not None:
            cls_pth = f"{node_type_path}/{h5_fname_p}.pt"
        else:
            cls_pth = None

        G = pt2graph(wsi_h5, cls_pth, wsi_attention, mask, radius=5)
        torch.save(G, os.path.join(save_path, h5_fname + '.pt'))
        wsi_h5.close()
        # except OSError:
        #     pbar.set_description('%s - Broken H5' % (h5_fname[:12]))
        #     print(h5_fname, 'Broken')


if __name__ == "__main__":
    for name in ["TCGA", "KMMUFH", "ZZH", "ZJFH", "ZJH", "GDPH"]:
        for mask in [ 0.7]:
            h5_path = f'/media/oasis/DATA_1/diagnosis_guided_prognosis/HCC/{name}/tumor_tissue'
            save_path = f'/media/oasis/DATA_1/diagnosis_guided_prognosis/HCC/{name}/graph_files_0.2_{mask}'

            clinical_data_path = "/media/oasis/DATA_1/DGP_Finder/dataset_csv/HCC/prognosis_MIX_HCC.csv"
            # set node_type_path=None when you want to create graphes without node types
            node_type_path = None
            # node_type_path = 'path/to/data_root_dir/classfication/'

            os.makedirs(save_path, exist_ok=True)

            createDir_h5toPyG(h5_path, node_type_path, save_path, clinical_data_path, name, mask)
