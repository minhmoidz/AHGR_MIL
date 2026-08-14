import h5py
import numpy as np

def check():
    file = "data/TCGA-Lung/all_features/TCGA-05-4244-01Z-00-DX1.h5"
    with h5py.File(file, 'r') as f:
        print("Keys:", list(f.keys()))
        features = f['features'][:]
        print("Features shape:", features.shape)
        print("Mean:", np.mean(features))
        print("Std:", np.std(features))
        print("Min:", np.min(features))
        print("Max:", np.max(features))
        
if __name__ == '__main__':
    check()
