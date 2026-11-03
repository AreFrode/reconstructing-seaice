import torch
import zarr
import pathlib
import pandas as pd
import numpy as np

from torchvision import transforms
from torch.utils.data import Dataset, DataLoader


def read_normalization_file(file_path):
    df = pd.read_csv(file_path, index_col = [0])
    df.index.names = ['fields']

    return df

class ToTensor(object):
    """Convert ndarrays to Tensors"""

    def __call__(self, arr):
        return torch.from_numpy(arr)

class Normalize_12(object):
    """Z-score normalization, N(0, 1)
    """

    def __init__(self, normalization_constants):
        ssmi_channels = ['ssmi_tb19v', 'ssmi_tb19h', 'ssmi_tb23v', 'ssmi_tb37v']
        amsr_channels = ['amsr_tb19v', 'amsr_tb19h', 'amsr_tb23v', 'amsr_tb37v']

        fields = ssmi_channels + amsr_channels
        # Hardcode in the two landmasks
        n_fields = len(fields) + 2

        # Insert operation preserves nanmask channel
        self.means = torch.tensor(
            np.insert(normalization_constants['mean_values'].loc[fields].values, [4, 8], 0),
            dtype = torch.float32
        ).reshape(n_fields, 1, 1)

        self.stds = torch.tensor(
            np.insert(normalization_constants['std_values'].loc[fields].values, [4, 8], 1),
            dtype = torch.float32
        ).reshape(n_fields, 1, 1)
    
    def __call__(self, sample):
        sample_normalized = ((sample - self.means) / self.stds)
        return sample_normalized

class CDR_Normalize_12(object):
    """Z-score normalization, N(0, 1)
    """

    def __init__(self, normalization_constants):
        ssmi_channels = ['ssmi_tb19v', 'ssmi_tb19h', 'ssmi_tb23v', 'ssmi_tb37v']

        fields = ssmi_channels
        # Hardcode in the two landmasks
        n_fields = len(fields) + 1

        # Insert operation preserves nanmask channel
        self.means = torch.tensor(
            np.insert(normalization_constants['mean_values'].loc[fields].values, 4, 0),
            dtype = torch.float32
        ).reshape(n_fields, 1, 1)

        self.stds = torch.tensor(
            np.insert(normalization_constants['std_values'].loc[fields].values, 4, 1),
            dtype = torch.float32
        ).reshape(n_fields, 1, 1)
    
    def __call__(self, sample):
        sample_normalized = ((sample - self.means) / self.stds)
        return sample_normalized

class Normalize_6(object):
    """Z-score normalization, N(0, 1)
    """

    def __init__(self, normalization_constants):
        ssmi_channels = ['ssmi_tb89v']
        amsr_channels = ['amsr_tb89v']

        fields = ssmi_channels + amsr_channels
        # Hardcode in the three landmasks
        n_fields = len(fields) + 2

        # Insert operation preserves nanmask channel
        self.means = torch.tensor(
            np.insert(normalization_constants['mean_values'].loc[fields].values, [1, 2], 0),
            dtype = torch.float32
        ).reshape(n_fields, 1, 1)

        self.stds = torch.tensor(
            np.insert(normalization_constants['std_values'].loc[fields].values, [1, 2], 1),
            dtype = torch.float32
        ).reshape(n_fields, 1, 1)

    def __call__(self, sample):
        sample_normalized = ((sample - self.means) / self.stds)
        return sample_normalized

class CDR_Normalize_6(object):
    """Z-score normalization, N(0, 1)
    """

    def __init__(self, normalization_constants):
        ssmi_channels = ['ssmi_tb89v']

        fields = ssmi_channels
        # Hardcode in the three landmasks
        n_fields = len(fields) + 1

        # Insert operation preserves nanmask channel
        self.means = torch.tensor(
            np.insert(normalization_constants['mean_values'].loc[fields].values, 1, 0),
            dtype = torch.float32
        ).reshape(n_fields, 1, 1)

        self.stds = torch.tensor(
            np.insert(normalization_constants['std_values'].loc[fields].values, 1, 1),
            dtype = torch.float32
        ).reshape(n_fields, 1, 1)

    def __call__(self, sample):
        sample_normalized = ((sample - self.means) / self.stds)
        return sample_normalized

def extract_channels(ssmi, amsr, idx):
    ssmi = [ssmi[idx]]
    amsr = [amsr[idx]]

    return ssmi, amsr


class ZarrDataset(Dataset):
    def __init__(self,
                 zarr_path
                 ):

        normalization_constants = f"{pathlib.Path(*pathlib.Path(zarr_path).parts[:-2])}/normalization_constants_train.csv"

        self.zarr_store = zarr.open(zarr_path, mode = 'r')
        self.samples_12 = self.zarr_store['samples_12.5km']
        self.samples_6 = self.zarr_store['samples_6.25km']
        self.labels = self.zarr_store['labels']

        self.transform_12 = transforms.Compose([
            ToTensor(),
            Normalize_12(
                read_normalization_file(
                    normalization_constants,
                )
            )
        ])

        self.transform_6 = transforms.Compose([
            ToTensor(),
            Normalize_6(
                read_normalization_file(
                    normalization_constants,
                )
            )
        ])

        self.split_idx_12 = -5
        self.split_idx_6 = -2

    def __len__(self):
        return self.zarr_store['labels'].shape[0]

    def __getitem__(self, idx):
        X_12 = self.samples_12[idx]
        X_6 = self.samples_6[idx]

        lab = self.labels[idx]
        X_12 = self.transform_12(X_12)
        X_6 = self.transform_6(X_6)

        return lab, X_12[:self.split_idx_12], X_6[:self.split_idx_6], X_12[self.split_idx_12:], X_6[self.split_idx_6:]

class CDRZarrDataset(Dataset):
    def __init__(self,
                 zarr_path,
                 custom_norm_constants = None
                 ):

        if custom_norm_constants is not None:
            normalization_constants = custom_norm_constants

        else:
            normalization_constants = f"{pathlib.Path(*pathlib.Path(zarr_path).parts[:-2])}/normalization_constants_train.csv"

        self.zarr_store = zarr.open(zarr_path, mode = 'r')
        self.samples_12 = self.zarr_store['samples_12.5km']
        self.samples_6 = self.zarr_store['samples_6.25km']
        self.labels = self.zarr_store['labels']

        self.transform_12 = transforms.Compose([
            ToTensor(),
            CDR_Normalize_12(
                read_normalization_file(
                    normalization_constants,
                )
            )
        ])

        self.transform_6 = transforms.Compose([
            ToTensor(),
            CDR_Normalize_6(
                read_normalization_file(
                    normalization_constants,
                )
            )
        ])

    def __len__(self):
        return self.zarr_store['labels'].shape[0]

    def __getitem__(self, idx):
        X_12 = self.samples_12[idx]
        X_6 = self.samples_6[idx]

        lab = self.labels[idx]
        X_12 = self.transform_12(X_12)
        X_6 = self.transform_6(X_6)

        return lab, X_12, X_6

class ZarrDataset_subset(Dataset):
    def __init__(self,
                 zarr_path,
                 ):

        normalization_constants = f"{pathlib.Path(*pathlib.Path(zarr_path).parts[:-2])}/normalization_constants_train.csv"

        self.zarr_store = zarr.open(zarr_path, mode = 'r')
        self.samples_12 = self.zarr_store['samples_12.5km']
        self.labels = self.zarr_store['labels']

        self.transform_12 = transforms.Compose([
            ToTensor(),
            Normalize_12(
                read_normalization_file(
                    normalization_constants,
                )
            )
        ])

        self.split_idx_12 = -5

    def __len__(self):
        return self.zarr_store['labels'].shape[0]

    def __getitem__(self, idx):
        X_12 = self.samples_12[idx]

        lab = self.labels[idx]
        X_12 = self.transform_12(X_12)

        return lab, X_12[:self.split_idx_12], X_12[self.split_idx_12:]

class CDRZarrDataset_subset(Dataset):
    def __init__(self,
                 zarr_path,
                 ):

        normalization_constants = f"{pathlib.Path(*pathlib.Path(zarr_path).parts[:-2])}/normalization_constants_train.csv"

        self.zarr_store = zarr.open(zarr_path, mode = 'r')
        self.samples_12 = self.zarr_store['samples_12.5km']
        self.labels = self.zarr_store['labels']

        self.transform_12 = transforms.Compose([
            ToTensor(),
            CDR_Normalize_12(
                read_normalization_file(
                    normalization_constants,
                )
            )
        ])

    def __len__(self):
        return self.zarr_store['labels'].shape[0]

    def __getitem__(self, idx):
        X_12 = self.samples_12[idx]

        lab = self.labels[idx]
        X_12 = self.transform_12(X_12)

        return lab, X_12


def make_dataloader_train(DATA_PATH, BATCH_SIZE, mode, shuffle = True, num_workers = 2):

    if mode == "19-23-37":
        train_dataset = ZarrDataset_subset(
            f"{DATA_PATH}/SRSample_{mode}-89.zarr"
        )

    else:
        train_dataset = ZarrDataset(
            f"{DATA_PATH}/SRSample_{mode}.zarr"
        )

    trainloader = DataLoader(
        train_dataset,
        batch_size = BATCH_SIZE,
        shuffle = shuffle,
        num_workers = num_workers,
        pin_memory = True
    )

    return trainloader


def make_dataloader_val(DATA_PATH, BATCH_SIZE, mode, shuffle = False, num_workers = 2):

    if mode == "19-23-37":
        val_dataset = ZarrDataset_subset(
            f"{DATA_PATH}/SRSample_{mode}-89.zarr"
        )

    else:
        val_dataset = ZarrDataset(
            f"{DATA_PATH}/SRSample_{mode}.zarr"
        )

    valloader = DataLoader(
        val_dataset,
        batch_size = BATCH_SIZE,
        shuffle = shuffle,
        num_workers = num_workers,
        pin_memory = True
    )

    return valloader

def make_dataloader_test(DATA_PATH, mode, num_workers = 1):

    if mode == "19-23-37":
        test_dataset = ZarrDataset_subset(
            f"{DATA_PATH}/SRSample_{mode}-89.zarr"
        )

    else:
        test_dataset = ZarrDataset(
            f"{DATA_PATH}/SRSample_{mode}.zarr"
        )

    testloader = DataLoader(
        test_dataset,
        batch_size = 1,
        shuffle = False,
        num_workers = num_workers,
    )

    return testloader

def make_dataloader_cdr(DATA_PATH, mode, custom_norm_constants = None, num_workers = 1):
    if mode == "19-23-37":
        cdr_dataset = CDRZarrDataset_subset(
            f"{DATA_PATH}/SRSample_{mode}.zarr"
        )

    else:
        cdr_dataset = CDRZarrDataset(
            f"{DATA_PATH}/SRSample_{mode}.zarr",
            custom_norm_constants
        )

    cdrloader = DataLoader(
        cdr_dataset,
        batch_size = 1,
        shuffle = False,
        num_workers = num_workers
    )

    return cdrloader

def make_dataloader(DATA_PATH, batch_size = 8, split = 'train', mode = 'dual_channels', custom_norm_constants = None, num_workers = 2, shuffle = True):

    if split == 'train':
        return make_dataloader_train(f"{DATA_PATH}/zarr-train",
                                     batch_size,
                                     mode,
                                     num_workers = num_workers,
                                     shuffle = shuffle
                                    )

    elif split == 'val':
        return make_dataloader_val(f"{DATA_PATH}/zarr-validation",
                                   batch_size,
                                   mode = mode,
                                   num_workers = num_workers
                                  )

    elif split == 'test':
        return make_dataloader_test(f"{DATA_PATH}/zarr-test",
                                    mode = mode,
                                    num_workers = num_workers
                                   )

    elif split == 'cdr':
        if mode == '19-23-37':
            data_path = f"{DATA_PATH}/zarr-cdr-no89"

        else:
            data_path = f"{DATA_PATH}/zarr-cdr"

        return make_dataloader_cdr(data_path,
                                   mode,
                                   num_workers = num_workers,
                                   custom_norm_constants=custom_norm_constants)


def main():
    import sys
    import pathlib
    PROJECT_ROOT = str(pathlib.Path(__file__).resolve().parent.parent)
    sys.path.insert(0, PROJECT_ROOT)

    from config.paths import NSIDC_HR_DATA_ROOT

    mode = '19-23-37'

    '''
    path_dataset = f"{NSIDC_HR_DATA_ROOT}"

    trainloader = make_dataloader(path_dataset,
                                  batch_size = 8,
                                  mode = mode,
                                  num_workers = 1)

    path_dataset = f"{NSIDC_HR_DATA_ROOT}"

    testloader = make_dataloader(path_dataset,
                                split = 'test',
                                mode = mode,
                                num_workers = 1)

    for i, x_12, x_6, y_12, y_6 in trainloader:
        print(f"{i=}")
        print(f"{x_12.size()=}")
        print(f"{y_12.size()=}")
        print(f"{x_6.size()=}")
        print(f"{y_6.size()=}")

        exit()
    '''
    cdrloader = make_dataloader(NSIDC_HR_DATA_ROOT,
                                split = 'cdr',
                                mode = mode,
                                num_workers=1)

    for i, x_12 in cdrloader:
        print(f"{i=}")
        print(f"{x_12.size()=}")

        exit()

if __name__ == "__main__":
    main()
