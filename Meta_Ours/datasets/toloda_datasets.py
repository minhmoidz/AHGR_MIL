from torch.utils.data import Dataset
import pandas as pd
import h5py, os
import numpy as np
import torch

class h5file_Dataset(Dataset):
    def __init__(self, csv_file, h5file_dir, datatype):
        self.csv_file = pd.read_csv(csv_file)
        self.h5file_dir = h5file_dir
        self.datatype = datatype
        if self.datatype == 'train':
            self.csv_index = [self.csv_file.columns.get_loc('train'),self.csv_file.columns.get_loc('train_label')]
            self.lenth = self.csv_file['train'].count()
        elif self.datatype == 'test':
            self.csv_index = [self.csv_file.columns.get_loc('test'),self.csv_file.columns.get_loc('test_label')]
            self.lenth = self.csv_file['test'].count()
        elif self.datatype == 'val':
            self.csv_index = [self.csv_file.columns.get_loc('val'),self.csv_file.columns.get_loc('val_label')]
            self.lenth = self.csv_file['val'].count()
    def __len__(self):
        return self.lenth
    
    def __getitem__(self, index):
        data_dir = os.path.join(self.h5file_dir, self.csv_file.iloc[index, self.csv_index[0]])
        with h5py.File(data_dir+'.h5', 'r') as data:
            features = np.array(data['features'])
            coords = np.array(data['coords'])
        # Some feature stores keep a redundant singleton batch dim ([1,N,D]).
        # The dataset returns RAW per-slide arrays ([N,D]/[N,2]); the
        # DataLoader collate restores the batch dim, and the canonical
        # grouping contract validates rank {2,3} downstream.
        if features.ndim == 3 and features.shape[0] == 1:
            features = features[0]
        if coords.ndim == 3 and coords.shape[0] == 1:
            coords = coords[0]
        label = self.csv_file.iloc[index, self.csv_index[1]]
        return coords, features, label, data_dir


class h5file_Dataset_with_Cluster_index(Dataset):
    def __init__(self, csv_file, h5file_dir, clusteridx_dir,datatype):
        self.csv_file = pd.read_csv(csv_file)
        self.h5file_dir = h5file_dir
        self.datatype = datatype
        self.clusteridx_dir = clusteridx_dir
        if self.datatype == 'train':
            self.csv_index = [self.csv_file.columns.get_loc('train'),self.csv_file.columns.get_loc('train_label')]
            self.lenth = self.csv_file['train'].count()
        elif self.datatype == 'test':
            self.csv_index = [self.csv_file.columns.get_loc('test'),self.csv_file.columns.get_loc('test_label')]
            self.lenth = self.csv_file['test'].count()
        elif self.datatype == 'val':
            self.csv_index = [self.csv_file.columns.get_loc('val'),self.csv_file.columns.get_loc('val_label')]
            self.lenth = self.csv_file['val'].count()

    def __len__(self):
        return self.lenth
    
    def __getitem__(self, index):
        data_dir = os.path.join(self.h5file_dir, self.csv_file.iloc[index, self.csv_index[0]])
        data_group_idx_dir = os.path.join(self.clusteridx_dir, self.csv_file.iloc[index, self.csv_index[0]])
        with h5py.File(data_dir+'.h5', 'r') as data:
            features = np.array(data['features'])
        data_group_idx = np.load(data_group_idx_dir+'.npy')
        label = self.csv_file.iloc[index, self.csv_index[1]]
        return data_group_idx, features, label, data_dir
    
