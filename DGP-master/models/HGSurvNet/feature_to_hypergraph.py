import dhg
import torch
from tqdm import tqdm
import h5py
import os
import numpy as np
from sklearn.neighbors import NearestNeighbors
for name in ["GDPH", "XY", "TCGA"]:
    feature_path = f'/media/oasis/DATA_1/diagnosis_guided_prognosis/LUAD/{name}/tumor_tissue'  # load x, y coordinates and features of patches in each WSI
    output_path = f'/media/oasis/DATA_1/diagnosis_guided_prognosis/LUAD/{name}/tumor_tissue'

    for slide_id in tqdm(os.listdir(feature_path)):
        print(slide_id)
        ifile = os.path.join(output_path, slide_id, slide_id + '.pt')
        ofile = os.path.join(output_path, slide_id, slide_id + '.npz')
        if os.path.isfile(ofile):
            continue
        features = torch.load(ifile).numpy()
        N = features.shape[0]
        prob = 2000 / N + 0.001
        if prob > 1.0:
            prob = 1.0
        bernoulli_mask = np.random.binomial(n=1, p=prob , size=N).astype(bool)
        # data = h5py.File(ifile)
        selected_features = features[bernoulli_mask][:2000, :]
        print(selected_features.shape)
        nbrs = NearestNeighbors(n_neighbors=100, metric='euclidean')
        nbrs.fit(features)
        distances, construction_list = nbrs.kneighbors(selected_features)
        np.savez(file=ofile,
                 construction=construction_list,
                 features=selected_features
                 )
