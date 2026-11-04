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

This project also depends on the external [DiffusICE](https://github.com/AreFrode/DiffusICE) diffusion framework.

```
git clone https://github.com/AreFrode/DiffusICE.git
cd DiffusICE
export PYTHONPATH=$PWD:$PYTHONPATH
```


## Contact
[Are Frode Kvanum](mailto:arefk@met.no?subject=Issue/suggestion%20for%20GitHub%20repository%20reconstructing-seaice)
