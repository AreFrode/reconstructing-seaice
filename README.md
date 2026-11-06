# Reconstructing SeaIce

This repository containes the code following the paper *Reconstructing high-resolution Arctic Sea Ice back to 1992 with Generative Machine Learning*. It includes instructions to reproduce the study, as well as code necessary to download the data sets used to train and validate the model. Pretrained model weights are also provided, in order to generate the results from this study. Finally, scripts to reproduce the figures are provided.

![Overview Fig.](figures/extended_data_diffusion_uvit.png)

This software is provided as is. Running inference with a Diffusion model requires access to a GPU, and VRAM requirements scales with the desired number of ensemble members generated in one pass.

## Structure
```
src/
Dataset/
|- ComputeNSIDCHRNormalizationStatistics.py
|- CreateNSIDCSRHRZarrDataset.py
|- NSIDCSRHRZarrDataloader.py
|- PrepareNSIDCCDR.py
|- PrepareNSIDCCDR_no89.py
|- PrepareNSIDCData_lrhr.py

Inference/
|- RealizeNSIDCHRCDR.py
|- RealizeNSIDCHRDeterministicCDR.py
|- RealizeNSIDCHRDeterministicScene.py
|- RealizeNSIDCHRScene.py
|- RealizeNSIDCHR_trainscene.py

LeadAnalysis/
|- DetectLeads.py
|- LeadFrequency_difference.py
|- LeadGeometry.py
|- LeadGeometrySubdomain.py
|- download_modis.py
|- inspect_regional_results.py
|- overlay_TIC_MODIS.py

Manuscript_figures/
|- Fig1.py
|- Fig2.py
|- Fig3.py
|- Fig4.py
|- figure_utils.py

Models/
|- NSIDC_HR_diffusion_sde.py
|- NSIDC_HR_uvit.py
|- loss_functions.py
|- samplers.py

NSIDC/
|- download_nsidc0001.py
|- download_nsidc0001_625.py
|- download_nsidc0026.sh
|- download_nsidcau_si125.py
|- download_nsidcau_si625.py
|- inspect_nsidc0026.py

SIC_Retrievals/
|- nasateam.py

Training/
|- train_NSIDC_HR_SR_sde_diffusion.py
|- train_NSIDC_HR_uvit.py
|- train_NSIDC_SR_sde_diffusion.py

Validation/
|- PSD/compute_psd.py
|- PSD/psd_statistics.py
|- RMSE/bulk_rmse.py
|- RMSE/inspect_rmse_spread.py
|- SIC/sic_statistics.py
|- SpreadSkillIceEdge/IIEE_clustering.py
|- WassersteinDistance/wd.py

Visualization/
|- dataset_and_lead_product_timeline.py
|- northern_hemisphere_polar_plot.py
|- visualize_sic.py
|- visualize_tb37v.py

config/
|- paths.py
```

## Setup
`environment.yml` contains a prebuilt mamba environment designed to run a x86_64 system with an NVIDIA GPU.

```
git clone https://github.com/AreFrode/reconstructing-seaice.git
cd reconstructing-seaice
mamba env create -f environment.yml
mamba activate reconstructing-seaice
```

This project also depends on the [DiffusICE](https://github.com/AreFrode/DiffusICE) diffusion framework.

```
git clone https://github.com/AreFrode/DiffusICE.git
cd DiffusICE
export PYTHONPATH=$PWD:$PYTHONPATH
```

## Data preparation
The `NSIDC/` directory contains Python scripts for downloading the raw NSIDC data sets [NSIDC-0001](https://nsidc.org/data/nsidc-0001/versions/6) and [NSIDC-AU](https://nsidc.org/data/amsru), required for training and inference.
- `download_nsidc0001.py`. Downloads 25km SSM/IS radiances biliearly interpolated to 12.5km.
- `download_nsidc0001_625.py`. Downloads 12.5km SSM/IS radiances biliearly interpolated to 6.25km.
- `download_nsidcau_si125.py`. Downloads 12.5km AMSR radiances.
- `download_nsidcau_si625.py`. Downloads 6.25km AMSR radiances

The `Dataset/` directory consist of scripts that prepare the dataset by pairing, converting to Zarr arrays split into train/val/test folds and computing normalization constants.

- `PrepareNSIDCData_lrhr.py`. Pairs matching SSM/IS and AMSR scenes, thresholds bad samples and processes valid samples, which are stored as new NetCDF4 files.
- `PrepareNSIDCCDR.py`. Same as above, but prepares SSM/I data retrieved before the start of the training period.
- `PrepareNSIDCCDR_no89.py`. Same as above, but also processes SSMI-F8 which did not provide valid 89GHz radiances.
- `CreateNSIDCSRHRZarrDataset.py`. Converts the paired NetCDF files to .Zarr format.
- `ComputeNSIDCHRNormalizationStatistics`. Computes the normalization constants from the .Zarr training fold.

## Training
The training script is configured to run in a SLURM allocation. The script also requires that a .json configuration file is pointed to. Training can also be resumed if a valid checkpoint is supplied, and configs otherwise is identical.

- `train_NSIDC_HR_SR_sde_diffusion.py`. The main training script that trains a model which predicts all radiances. 
- `train_NSIDC_HR_uvit.py`. Trains a determinstic baseline, in a similar manner to the diffusion model.
- `train_NSIDC_SR_sde_diffusion.py`. Trains a diffusion model without the 89GHz radiance.

## Inference
We provide pre-trained model weights in order to run inference with the Diffusion or baseline model.

- `RealizeNSIDCHRScene.py`. Runs inference on the entire test-fold of the .Zarr array
- `RealizeNSIDCHRDeterministicScene.py`. Same as above, but for the deterministic baseline.
- `RealizeNSIDCHRCDR.py`. Generates the historical reconstructions for the period up until the beginning of the training-dataset.
- `RealizeNSIDCHRDeterministicCDR.py`. Same as above, but for the deterministic baseline.
- `RealizeNSIDCHR_trainscene.py`. Runs the diffusion model in inference mode over the training and validation folds.

## Contact
[Are Frode Kvanum](mailto:arefk@met.no?subject=Issue/suggestion%20for%20GitHub%20repository%20reconstructing-seaice)
