import sys
import pathlib
PROJECT_ROOT = str(pathlib.Path(__file__).resolve().parent.parent)
sys.path.insert(0, PROJECT_ROOT)

import torch
import csv
import os
import json

import lightning.pytorch as L
from datetime import datetime
from math import sqrt

from config.paths import NSIDC_HR_DATA_ROOT, OUTPUT_ROOT, PATH_TRAINING, NSIDC_RAW_DATA

from NSIDCSRHRZarrDataloader import make_dataloader
from Models.NSIDC_HR_uvit import LitMultiResUVIT


def config_writer(config_path, config):
    with open(f"{config_path}{config['model_name']}.csv", "w") as config_out:
        w = csv.DictWriter(config_out, config.keys())
        w.writeheader()
        w.writerow(config)


def get_default_config():
    return {
        # Model settings
        'model_name': None,
        'channels': [16, 32, 64, 128, 256],
        'encoder_block_multiples': 2,
        'decoder_block_multiples': 2,
        'padding_mode': 'reflect',

        # Dataloader settings
        'mode': '19-23-37-89',                # Currently 19-37-89 (all data)

        # Optimizer settings
        # Scale LR with the square root of GPU count
        'base_learning_rate': 1e-4,
        'weight_decay': 1e-4,
        'accumulating_grad_batches': 3,
        'loss_mode': 'simple',

        # lr-schdeduler settings
        'min_lr': 1e-6,
        'check_val_every_epoch': 1,

        # Regularization settings
        'max_drop_path_rate': .1,
        'attn_dropout': .1,
        'mlp_dropout': .1,

        # Misc.
        'lowestloss_epoch': 'N/A',
        'lowestvalloss_epoch': 'N/A',
    }

def main():
    torch.set_float32_matmul_precision("high")
    current_time = datetime.now().strftime("%d%m%H%M")
    experiment_config = sys.argv[1]
    write_config = False
    dev_run = True

    resume_ckpt = sys.argv[2] if len(sys.argv) > 2 else None

    if not os.path.exists(OUTPUT_ROOT):
        os.makedirs(OUTPUT_ROOT)

    config = get_default_config()

    if resume_ckpt:
        config['model_name'] = pathlib.Path(resume_ckpt).parent.name

    else:
        config["model_name"] = f"{experiment_config}_{config['mode']}_{current_time}"

    with open(f"{PATH_TRAINING}/inputs/experiments/{experiment_config}.json") as f:
        experiment = json.load(f)

    for k, v in experiment.items():
        config[k] = v

    num_gpus = int(os.environ.get("SLURM_GPUS_ON_NODE"))
    num_nodes = int(os.environ.get("SLURM_NNODES"))
    total_gpus = int(num_gpus * num_nodes)

    config['num_workers'] = int(os.environ.get("SLURM_CPUS_PER_TASK"))

    # This might become relevant, I will keep it for now
    # In order to be consistent with previous model runs, add a factor of 2
    # Prev model trained on 16 GPUs, now 2 GPUs with grad_batch = 4.
    # config['learning_rate'] = config['base_learning_rate'] * sqrt(2 * total_gpus * config['accumulating_grad_batches'])
    # Hardcoding this factor, it is set to 16 as diffusion on LUMI was trained on 16 GPUs
    config['learning_rate'] = config['base_learning_rate'] * sqrt(16)

    with open(f"{NSIDC_HR_DATA_ROOT}/zarr-train/SRSample_{config['mode']}.zarr/samples_12.5km/zarr.json") as f:
        config['latent_y_dim'] = int(json.load(f)["shape"][2] * (0.5 ** (len(config['channels']) - 1)))

    with open(f"{NSIDC_HR_DATA_ROOT}/zarr-train/SRSample_{config['mode']}.zarr/samples_12.5km/zarr.json") as f:
        config['latent_x_dim'] = int(json.load(f)["shape"][3] * (0.5 ** (len(config['channels']) - 1)))

    config["epochs"] = 100
    config["warmup_epochs"] = 5
    
    config['fields_12.5km'] = [
        'ssmi_tb19v',
        'ssmi_tb19h',
        'ssmi_tb23v',
        'ssmi_tb37v',
        'ssmi_nanmask_1937',
    ]

    config['fields_6.25km'] = [
        'ssmi_tb89v',
        'ssmi_nanmask_89'
    ]

    config['target_12.5km'] = [
        'amsr_tb19v',
        'amsr_tb19h',
        'amsr_tb23v',
        'amsr_tb37v',
        'amsr_nanmask_1937',
    ]

    config['target_6.25km'] = [
        'amsr_tb89v',
        'amsr_nanmask_89'
    ]

    print(f"\n{'='*80}")
    print(f"Training experiment: {config['model_name']=}")
    print(f"\n{'='*80}")

    config_path = f"{OUTPUT_ROOT}/configs/"
    models_path = f"{OUTPUT_ROOT}/models/"


    if not os.path.exists(config_path):
        os.makedirs(config_path)

    if not os.path.exists(models_path):
        os.makedirs(models_path)

    train_dataloader = make_dataloader(NSIDC_HR_DATA_ROOT, config['batch_size'], split = 'train', mode = config['mode'], num_workers = config['num_workers'])

    val_dataloader = make_dataloader(NSIDC_HR_DATA_ROOT, config['batch_size'], split = 'val', mode = config['mode'], num_workers = config['num_workers'])

    model = LitMultiResUVIT(
        config = config
    )

    config["num_parameters_model"] = sum([p.numel() for p in model.parameters()])

    tensorboard_path = f"{OUTPUT_ROOT}/tensorboard/"

    if not os.path.exists(tensorboard_path):
        os.makedirs(tensorboard_path)

    
    logger = L.loggers.TensorBoardLogger(
        save_dir = tensorboard_path,
        name = config['model_name'],
        version = 'version_0'
    )

    if not write_config:
        logger = None

    # Checkpoint callbacks

    last_checkpoint_callback = L.callbacks.ModelCheckpoint(
        dirpath = f"{models_path}{config['model_name']}/",
        filename = '{epoch}-last',
        every_n_epochs = 1,
        save_on_train_epoch_end = True
    )

    train_checkpoint_callback = L.callbacks.ModelCheckpoint(
        monitor = 'train_loss',
        dirpath = f"{models_path}{config['model_name']}/",
        filename = "{epoch}-{step}-lowestloss",
        save_top_k = 1,
        every_n_epochs = 1,
        save_on_train_epoch_end = True
    )

    val_checkpoint_callback = L.callbacks.ModelCheckpoint(
        monitor = 'val_loss',
        dirpath = f"{models_path}{config['model_name']}/",
        filename = "{epoch}-{step}-lowestvalloss",
        save_top_k = 3
    )

    # Learning rate monitor callback

    lr_monitor = L.callbacks.LearningRateMonitor(logging_interval = 'step')

    # Early stopping callback
    # Temporarily disable early stopping for diffusion, since I am not sure how to make sense of it
    # early_stopping = L.callbacks.EarlyStopping(
    #     monitor = 'val_loss',
    #     patience = config['early_stopping_patience'],
    #     mode = 'min',
    #     verbose = True
    # )

    callbacks = [L.callbacks.TQDMProgressBar()]

    # Only store models if writing config
    if write_config == True:
        callbacks.append(last_checkpoint_callback)
        callbacks.append(train_checkpoint_callback)
        callbacks.append(val_checkpoint_callback)
        callbacks.append(lr_monitor)

    trainer = L.Trainer(accelerator = "auto",
                        default_root_dir = f"{models_path}{config["model_name"]}/",
                        logger = logger,
                        fast_dev_run = dev_run,
                        max_epochs = config['epochs'],
                        precision = "bf16-mixed",
                        log_every_n_steps = 1,
                        devices = int(os.environ.get("SLURM_GPUS_ON_NODE")),
                        num_nodes = int(os.environ.get("SLURM_NNODES")),
                        check_val_every_n_epoch=config["check_val_every_epoch"],
                        accumulate_grad_batches=config["accumulating_grad_batches"],
                        gradient_clip_val = 1.0,
                        strategy="ddp",
                        callbacks=callbacks
    )

    if write_config:
        config_writer(config_path, config)

    trainer.fit(model, train_dataloader, val_dataloader, ckpt_path=resume_ckpt)


if __name__ == "__main__":
    main()