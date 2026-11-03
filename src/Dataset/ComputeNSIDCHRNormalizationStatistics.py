import sys
import pathlib
PROJECT_ROOT = str(pathlib.Path(__file__).resolve().parent.parent)
sys.path.insert(0, PROJECT_ROOT)

import zarr

import numpy as np
import pandas as pd

from tqdm import tqdm

from config.paths import NSIDC_HR_DATA_ROOT, NSIDC_REDUCED_TRAINING, NSIDC_TRAIN_F13, NSIDC_TRAIN_F13F17, NSIDC_TRAIN_F17, NSIDC_TRAIN_F18

def ComputeNormalization(zarr_path,
                         fields_12,
                         fields_6,
                         outpath,
                         outfname):

    samples_12 = zarr.open_group(zarr_path, mode = 'r')['samples_12.5km']
    samples_6 = zarr.open_group(zarr_path, mode = 'r')['samples_6.25km']
    means = {}
    stds = {}

    for field in fields_12:
        means[field] = []
        stds[field] = []

    for field in fields_6:
        means[field] = []
        stds[field] = []

    for sample_12, sample_6 in tqdm(zip(samples_12, samples_6), total = samples_12.shape[0]):
        for data, field in zip(sample_12, fields_12):
            means[field].append(np.mean(data))
            stds[field].append(np.var(data))

        for data, field in zip(sample_6, fields_6):
            means[field].append(np.mean(data))
            stds[field].append(np.var(data))


    for field in fields_12:
        means[field] = np.mean(means[field])
        stds[field] = np.sqrt(np.mean(stds[field]))

    for field in fields_6:
        means[field] = np.mean(means[field])
        stds[field] = np.sqrt(np.mean(stds[field]))


    df = pd.DataFrame({
        'mean_values': means,
        'std_values': stds
    })

    df.index = pd.MultiIndex.from_product([fields_12 + fields_6], names = ['field'])

    df.to_csv(f"{outpath}/{outfname}")


def main():
    fname = f"normalization_constants_train.csv"

    fields_12 = [
        'ssmi_tb19v',
        'ssmi_tb19h',
        'ssmi_tb23v',
        'ssmi_tb37v',
        'ssmi_nanmask_1937',
        'amsr_tb19v',
        'amsr_tb19h',
        'amsr_tb23v',
        'amsr_tb37v',
        'amsr_nanmask_1937'
    ]

    fields_6 = [
        'ssmi_tb89v',
        'ssmi_nanmask_89',
        'amsr_tb89v',
        'amsr_nanmask_89'
    ]

    ComputeNormalization(
        # f"{NSIDC_HR_DATA_ROOT}/zarr-train/SRSample_19-23-37-89.zarr",
        f"{NSIDC_TRAIN_F13F17}/zarr-train/SRSample_19-23-37-89.zarr",
        fields_12,
        fields_6,
        # NSIDC_HR_DATA_ROOT,
        # NSIDC_REDUCED_TRAINING,
        NSIDC_TRAIN_F13F17,
        fname
    )


if __name__ == "__main__":
    main()