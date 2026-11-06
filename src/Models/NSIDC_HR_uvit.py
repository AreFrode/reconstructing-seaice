import torch

import lightning.pytorch as L

from diffusice.backbone.uvit import MultiResUVIT
from loss_functions import EDMLoss

class LitMultiResUVIT(L.LightningModule):
    def __init__(self, config):
        super().__init__()
        self.config = config

        self.model = MultiResUVIT(
            in_fields_lr = len(config['fields_12.5km']),
            in_fields_hr = len(config['fields_6.25km']),
            channels = config['channels'],
            hr_channels = config['hr_channels'],
            encoder_multiples = config['encoder_block_multiples'],
            decoder_multiples = config['decoder_block_multiples'],
            n_bottleneck = config['num_transformer_blocks'],
            latent_dims = [config['latent_y_dim'], config['latent_x_dim']],
            out_fields_lr = len(config['target_12.5km']) - 1,
            out_fields_hr = len(config['target_6.25km']) - 1,
            max_drop_path_rate = config['max_drop_path_rate'],
            attn_dropout = config['attn_dropout'],
            mlp_dropout = config['mlp_dropout'],
            padding_mode = config['padding_mode']
        )

        self.learning_rate = config['learning_rate']
        self.warmup_epochs = config['warmup_epochs']
        self.epochs = config['epochs']
        self.weight_decay = config['weight_decay']
        self.min_lr = config['min_lr']

        self.loss_fn = EDMLoss(
            mode = config['loss_mode'],
            mask_freq=None,
            polehole_mask=None,
            scale_factor=None
        )

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(),
                                      lr = self.learning_rate,
                                      weight_decay = self.weight_decay)

        warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=0.01,
            end_factor=1.0,
            total_iters=self.warmup_epochs
        )

        cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max = self.epochs - self.warmup_epochs,
            eta_min = self.min_lr
        )

        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[warmup_scheduler, cosine_scheduler],
            milestones=[self.warmup_epochs]
        )

        lr_scheduler_config = {
            "scheduler": scheduler,
            "interval": "epoch",
            "frequency": 1,
            "name": "CosineWamrup"
        }

        return {"optimizer": optimizer, "lr_scheduler": lr_scheduler_config}


    def training_step(self, train_batch):
        _, x_12, x_6, target_12, target_6 = train_batch

        y_12 = target_12[:, :-1]
        y_6 = target_6[:, :-1]

        valid_mask_12 = (1 - target_12[:, -1:])
        valid_mask_6 = (1 - target_6[:, -1:])

        F_out_lr, F_out_hr = self.model(x_12, x_6)

        per_channel_loss_lr = self.loss_fn(
            F_out_lr, y_12, valid_mask_12, 1, target_12
        )

        per_channel_loss_hr = self.loss_fn(
            F_out_hr, y_6, valid_mask_6, 1, target_6
        )

        loss = torch.cat([per_channel_loss_lr, per_channel_loss_hr]).mean()
        self.log("train_loss", loss, logger = True, prog_bar = True, sync_dist = True)

        for i, name in enumerate(self.config['target_12.5km'][:-1]):
            self.log(f"train_loss_{name}", per_channel_loss_lr[i], logger = True, sync_dist = True)

        for i, name in enumerate(self.config['target_6.25km'][:-1]):
            self.log(f"train_loss_{name}", per_channel_loss_hr[i], logger = True, sync_dist = True)

        return loss


    def validation_step(self, val_batch):
        _, x_12, x_6, target_12, target_6 = val_batch

        y_12 = target_12[:, :-1]
        y_6 = target_6[:, :-1]

        valid_mask_12 = (1 - target_12[:, -1:])
        valid_mask_6 = (1 - target_6[:, -1:])

        F_out_lr, F_out_hr = self.model(x_12, x_6)

        per_channel_loss_lr = self.loss_fn(
            F_out_lr, y_12, valid_mask_12, 1, target_12
        )

        per_channel_loss_hr = self.loss_fn(
            F_out_hr, y_6, valid_mask_6, 1, target_6
        )

        loss = torch.cat([per_channel_loss_lr, per_channel_loss_hr]).mean()

        self.log("val_loss", loss, logger = True, prog_bar = True, sync_dist = True)

        for i, name in enumerate(self.config["target_12.5km"][:-1]):
            self.log(f"val_loss_{name}", per_channel_loss_lr[i], logger = True, sync_dist = True)

        for i, name in enumerate(self.config['target_6.25km'][:-1]):
            self.log(f"val_loss_{name}", per_channel_loss_hr[i], logger = True, sync_dist = True)

    def forward(self, x_12, x_6):
        pred_12, pred_6 = self.model(x_12, x_6)
        return pred_12, pred_6