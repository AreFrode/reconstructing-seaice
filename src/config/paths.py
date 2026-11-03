# This file is a skeleton. Set the paths below to match your system.
import sys
from pathlib import Path

# Auto-detect repository root. Overwrite if needed
PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)

# Default paths are provided, overwrite if needed
NSIDC_ROOT = f"{PROJECT_ROOT}/NSIDC"
NSIDC_RAW_DATA = f"{PROJECT_ROOT}/NSIDC/Data"

DATA_ROOT = f"{PROJECT_ROOT}/Dataset/Data"
NSIDC_HR_DATA_ROOT = f"{PROJECT_ROOT}/Dataset/NSIDC_HR_Data"
NSIDC_CDR = f"{PROJECT_ROOT}/Dataset/NSIDC_CDR"
NSIDC_PAIRED_DATA_HR = f"{PROJECT_ROOT}/Dataset/NSIDC_HR_Data"
OUTPUT_ROOT = f"{PROJECT_ROOT}/Training/outputs"

# Paths used across the project
PATH_DATASET = f"{PROJECT_ROOT}/Dataset"
PATH_MODELS = f"{PROJECT_ROOT}/Models"
PATH_TRAINING = f"{PROJECT_ROOT}/Training"
PATH_INFERENCE = f"{PROJECT_ROOT}/Inference"
PATH_VALIDATION = f"{PROJECT_ROOT}/Validation"
PATH_VISUALIZATION = f"{PROJECT_ROOT}/Visualization"
PATH_SIC_RETS = f"{PROJECT_ROOT}/SIC_Retrievals"
PATH_LEADS = f"{PROJECT_ROOT}/LeadAnalysis"

# Add key modules to sys.path for easy import
for p in [PATH_DATASET, PATH_MODELS, PATH_SIC_RETS]:
    if p not in sys.path:
        sys.path.insert(0, p)
