import pickle
import torch
import numpy as np
import torch.nn as nn
import pdb

import torch
import numpy as np
import torch.nn as nn
from torchvision import transforms
from torch.utils.data import DataLoader, Sampler, WeightedRandomSampler, RandomSampler, SequentialSampler, sampler
import torch.optim as optim
import pdb
import torch.nn.functional as F
import math
import h5py
from itertools import islice
import collections



device=torch.device("cuda" if torch.cuda.is_available() else "cpu")

class SubsetSequentialSampler(Sampler):
	"""Samples elements sequentially from a given list of indices, without replacement.

	Arguments:
		indices (sequence): a sequence of indices
	"""
	def __init__(self, indices):
		self.indices = indices

	def __iter__(self):
		return iter(self.indices)

	def __len__(self):
		return len(self.indices)

def normalize_slide_level_feature(x_slide):
	mean = x_slide.mean(dim=0, keepdim=True)
	std = x_slide.std(dim=0, keepdim=True)
	eps = 1e-8
	normalized_x = (x_slide - mean) / (std + eps)
	return normalized_x

def collate_MIL(batch):

	img = torch.cat([item[0] for item in batch], dim = 0)
	# G = [item[0] for item in batch]
	label = torch.LongTensor([item[1] for item in batch])
	Censorship = torch.LongTensor([item[2] for item in batch])
	Event_time = torch.FloatTensor([item[3] for item in batch])
	attention_scores = [item[4] for item in batch]
	# construction = [item[5] for item in batch]
	slide_id = [item[5] for item in batch]
	coords = [item[6] for item in batch]

	# print(img.shape)
	return [img, label, Censorship, Event_time, attention_scores, slide_id, coords]
	# return [G, label, Censorship, Event_time, slide_id]

def collate_features(batch):
	img = torch.cat([item[0] for item in batch], dim = 0)
	coords = np.vstack([item[1] for item in batch])
	return [img, coords]

def save_hdf5(output_path, asset_dict, attr_dict= None, mode='a', chunk_size=32):
    with h5py.File(output_path, mode) as file:
        for key, val in asset_dict.items():
            data_shape = val.shape
            if key not in file:
                data_type = val.dtype
                chunk_shape = (chunk_size, ) + data_shape[1:]
                maxshape = (None, ) + data_shape[1:]
                dset = file.create_dataset(key, shape=data_shape, maxshape=maxshape, chunks=chunk_shape, dtype=data_type)
                dset[:] = val
                if attr_dict is not None:
                    if key in attr_dict.keys():
                        for attr_key, attr_val in attr_dict[key].items():
                            dset.attrs[attr_key] = attr_val
            else:
                dset = file[key]
                dset.resize(len(dset) + data_shape[0], axis=0)
                dset[-data_shape[0]:] = val
    return output_path

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def find_max(nested_list):
    max_val = float('-inf')  # 初始化为负无穷
    for element in nested_list:
        if isinstance(element, list):  # 如果是列表，递归处理
            current_max = find_max(element)
        else:
            current_max = element
        if current_max > max_val:
            max_val = current_max
    return max_val

def to_percentiles(scores):
    from scipy.stats import rankdata
    scores = rankdata(scores, 'average')/len(scores)
    return scores


def hyperedge_construction(even_bin_edges, length, overlap_ratio):
    hyperedge_list = []
    step = length * (1 - overlap_ratio)
    edge_start = even_bin_edges[0]
    end = even_bin_edges[-1]
    while edge_start + length < end + 1e-6:
        edge_end = edge_start + length

        hyperedge_list.append([edge_start, edge_end])
        edge_start += step
    if end - edge_end >= length * 0.1:
        hyperedge_list.append([edge_start, end])
    else:
        hyperedge_list[-1][-1] = end
    return hyperedge_list


def get_indices_in_overlapping_bins(values, bins):
    """
    向量化方法找到每个值落在哪些区间
    """

    construction = []
    edge_weights = []
    region_atten_scores = []
    for bin_start, bin_end in bins:
        # 找到在当前区间内的元素索引
        indices = np.where((values >= bin_start) & (values < bin_end))[0]
        if len(indices) > 0:  # 确保该区间内有数据

            bin_mean = np.mean(values[indices])
            # if bin_mean < args.mask_value:
            construction.append(indices.tolist())
            edge_weights.append(1)
            region_atten_scores.append(bin_mean)

    return construction, edge_weights, region_atten_scores


def hypergraph_construction(attention_scores, features, coords=None, args=None):
    patch_raw_attention_scores = np.array([score[0] for score in attention_scores])  # 构造超图
    percent_attens = to_percentiles(patch_raw_attention_scores)

    # index = np.where((percent_attens > args.mask_value) | (percent_attens <= 0.3))[0] #选出置信度前n
    index = np.where((percent_attens > args.mask_value))[0]
    # norm_attens = norm_attens[index]
    coords = coords[index]
    assert coords.shape[1] == 2, f""
    # print(features.shape[0])
    features = features[index]
    # print(features.shape[0])
    patch_raw_attention_scores = patch_raw_attention_scores[index]
    assert features.shape[0] == patch_raw_attention_scores.shape[
        0], f"{features.shape[0], patch_raw_attention_scores.shape[0]}"

    even_bin_edges = np.linspace(np.min(patch_raw_attention_scores), np.max(patch_raw_attention_scores) + 1e-6,
                                 args.Num_hyperedge + 1)
    bin_length = even_bin_edges[1] - even_bin_edges[0]
    hyperedge_bins = hyperedge_construction(even_bin_edges, bin_length, args.overlap_ratio)
    construction, edge_weights, region_atten_scores = get_indices_in_overlapping_bins(patch_raw_attention_scores,
                                                                                      hyperedge_bins)

    assert len(construction) == len(edge_weights), f"{len(construction)}, {len(edge_weights)}"
    assert features.shape[0] - 1 == find_max(construction), f"{features.shape[0], find_max(construction)}"
    return features, construction, edge_weights, patch_raw_attention_scores, region_atten_scores, coords



def get_simple_loader(dataset, batch_size=1, num_workers=1):
	kwargs = {'num_workers': 4, 'pin_memory': False, 'num_workers': num_workers} if device.type == "cuda" else {}
	loader = DataLoader(dataset, batch_size=batch_size, sampler = sampler.SequentialSampler(dataset), collate_fn = collate_MIL, **kwargs)
	return loader 

def get_split_loader(split_dataset, training = False, testing = False, weighted = False):
	"""
		return either the validation loader or training loader 
	"""
	# when train slidegraph+, the num_workers should be set as 0.
	kwargs = {'num_workers': 2, 'pin_memory': True} if device.type == "cuda" else {}
	if not testing:
		if training:
			if weighted:
				weights = make_weights_for_balanced_classes_split(split_dataset)
				loader = DataLoader(split_dataset, batch_size=1, sampler = WeightedRandomSampler(weights, len(weights)), collate_fn = collate_MIL, **kwargs)	
			else:
				loader = DataLoader(split_dataset, batch_size=1, sampler = RandomSampler(split_dataset), collate_fn = collate_MIL, **kwargs)
		else:
			loader = DataLoader(split_dataset, batch_size=1, sampler = SequentialSampler(split_dataset), collate_fn = collate_MIL, **kwargs)
	
	else:
		ids = np.random.choice(np.arange(len(split_dataset), int(len(split_dataset)*0.1)), replace = False)
		loader = DataLoader(split_dataset, batch_size=1, sampler = SubsetSequentialSampler(ids), collate_fn = collate_MIL, **kwargs )

	return loader

def get_optim(model, args):
	if args.opt == "adam":
		optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr, weight_decay=args.reg)
	elif args.opt == 'sgd':
		optimizer = optim.SGD(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr, momentum=0.9, weight_decay=args.reg)
	else:
		raise NotImplementedError
	return optimizer

def print_network(net):
	num_params = 0
	num_params_train = 0
	print(net)
	
	for param in net.parameters():
		n = param.numel()
		num_params += n
		if param.requires_grad:
			num_params_train += n
	
	print('Total number of parameters: %d' % num_params)
	print('Total number of trainable parameters: %d' % num_params_train)



def generate_split(cls_ids, val_num, test_num, samples, n_splits = 5,
	seed = 7, label_frac = 1.0, custom_test_ids = None):
	indices = np.arange(samples).astype(int)
	
	if custom_test_ids is not None:
		indices = np.setdiff1d(indices, custom_test_ids)

	np.random.seed(seed)
	test_sample_mask = np.ones_like(indices)
	print(len(test_sample_mask))
	for i in range(n_splits):

		all_val_ids = []
		all_test_ids = []
		sampled_train_ids = []
		
		if custom_test_ids is not None: # pre-built test split, do not need to sample
			all_test_ids.extend(custom_test_ids)

		for c in range(len(val_num)):
			if custom_test_ids is None: # sample test split
				# keep each sample be used for testing
				useful_indices = [indices[i] for i in range(len(test_sample_mask)) if test_sample_mask[i] == 1]
				# print("len(useful_indices):", len(useful_indices))
				possible_indices = np.intersect1d(cls_ids[c], useful_indices) #all useful indices of this class
				# print(len(possible_indices))
				test_sample_num = test_num[c]
				if i == n_splits - 1:
					test_sample_num = len(possible_indices)
				# print(test_sample_num)
				test_ids = np.random.choice(possible_indices, test_sample_num, replace = False) # test ids
				test_sample_mask[test_ids] = 0

				class_indices = np.intersect1d(cls_ids[c], indices)
				remaining_ids = np.setdiff1d(class_indices, test_ids) #indices of this class left after test
				all_test_ids.extend(test_ids)
				# print(len(all_test_ids))

			val_ids = np.random.choice(remaining_ids, val_num[c], replace=False)
			remaining_ids = np.setdiff1d(remaining_ids, val_ids)
			all_val_ids.extend(val_ids)
			# if custom_test_ids is None: # sample test split
			#
			# 	test_ids = np.random.choice(remaining_ids, test_num[c], replace = False)
			# 	remaining_ids = np.setdiff1d(remaining_ids, test_ids)
			# 	all_test_ids.extend(test_ids)

			if label_frac == 1:
				sampled_train_ids.extend(remaining_ids)
			
			else:
				sample_num  = math.ceil(len(remaining_ids) * label_frac)
				slice_ids = np.arange(sample_num)
				sampled_train_ids.extend(remaining_ids[slice_ids])
		print(np.sum(test_sample_mask))
		yield sampled_train_ids, all_val_ids, all_test_ids



def nth(iterator, n, default=None):
	if n is None:
		return collections.deque(iterator, maxlen=0)
	else:
		return next(islice(iterator,n, None), default)

def calculate_error(Y_hat, Y):
	error = 1. - Y_hat.float().eq(Y.float()).float().mean().item()

	return error

def make_weights_for_balanced_classes_split(dataset):
	N = float(len(dataset))                                           
	weight_per_class = [N/len(dataset.slide_cls_ids[c]) for c in range(len(dataset.slide_cls_ids))]                                                                                                     
	weight = [0] * int(N)                                           
	for idx in range(len(dataset)):   
		y = dataset.getlabel(idx)                        
		weight[idx] = weight_per_class[y]                                  

	return torch.DoubleTensor(weight)

def initialize_weights(module):
	for m in module.modules():
		if isinstance(m, nn.Linear):
			nn.init.xavier_normal_(m.weight)
			m.bias.data.zero_()
		
		elif isinstance(m, nn.BatchNorm1d):
			nn.init.constant_(m.weight, 1)
			nn.init.constant_(m.bias, 0)

