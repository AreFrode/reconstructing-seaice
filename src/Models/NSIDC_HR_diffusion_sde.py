import torch

import lightning.pytorch as L


from diffusice.backbone.uvit_backbone_sde import MultiResUVITbackbone
from diffusice.backbone.unet_backbone_sde import MultiResUNETbackbone
from diffusice.edm import sample_sigma, precondition, loss_weight
from samplers import MultiResHeunStochasticSampler
from loss_functions import EDMLoss


class LitDiffusionEDM(L.LightningModule):
    # EDM (Karras2022)
    def __init__(self, config):
        super().__init__()
        self.config = config
        # Assert that config is either UVIT or UNET
        assert ("num_transformer_blocks" in self.config) ^ ("num_bottleneck_blocks" in self.config)

        if "num_transformer_blocks" in self.config:

            self.backbone = MultiResUVITbackbone(
                in_fields_lr  = len(config['fields_12.5km']) + len(config['target_12.5km']) - 1,
                in_fields_hr  = len(config['fields_6.25km'])  + len(config['target_6.25km'])  - 1,
                channels      = config['channels'],
                hr_channels   = config['hr_channels'],
                n_embedding   = config['embedding_dim'],
                n_time_hidden = config['embedding_hidden_dim'],
                encoder_multiples = config['encoder_block_multiples'],
                decoder_multiples = config['decoder_block_multiples'],
                n_bottleneck      = config['num_transformer_blocks'],
                latent_dims = [config['latent_y_dim'], config['latent_x_dim']],
                out_fields_lr = len(config['target_12.5km']) - 1,   # 4
                out_fields_hr = len(config['target_6.25km'])  - 1,   # 1
                max_drop_path_rate = config['max_drop_path_rate'],
                attn_dropout  = config['attn_dropout'],
                mlp_dropout   = config['mlp_dropout'],
                adaln_zero    = config['adaln_zero'],
                padding_mode  = config['padding_mode']
            )

        else:
            self.backbone = MultiResUNETbackbone(
                in_fields_lr  = len(config['fields_12.5km']) + len(config['target_12.5km']) - 1,
                in_fields_hr  = len(config['fields_6.25km'])  + len(config['target_6.25km'])  - 1,
                channels      = config['channels'],
                hr_channels   = config['hr_channels'],
                n_embedding   = config['embedding_dim'],
                n_time_hidden = config['embedding_hidden_dim'],
                encoder_multiples = config['encoder_block_multiples'],
                decoder_multiples = config['decoder_block_multiples'],
                n_bottleneck      = config['num_bottleneck_blocks'],
                out_fields_lr = len(config['target_12.5km']) - 1,   # 4
                out_fields_hr = len(config['target_6.25km'])  - 1,   # 1
                max_drop_path_rate = config['max_drop_path_rate'],
                padding_mode  = config['padding_mode']
            )

        self.learning_rate = config['learning_rate']
        self.warmup_epochs = config['warmup_epochs']
        self.epochs = config['epochs']
        self.weight_decay = config['weight_decay']
        self.min_lr = config['min_lr']
        self.P_mean = -1.2
        self.P_std = 1.2

        # self.sigma_data = read_normalization_file(config['train_normalization']).loc[(slice(None), 0), 'std_values']['diff_sic_target'].values[0]
        self.sigma_data = 1.

        # Add EMA (Exponential Moving Average)
        self.ema = torch.optim.swa_utils.AveragedModel(self.backbone, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.9999))

        self.loss_fn = EDMLoss(
            mode          = config['loss_mode'],
            mask_freq     = None,
            polehole_mask = None,
            scale_factor  = None,
        )


    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(),
                                      lr = self.learning_rate,
                                      weight_decay = self.weight_decay
        )

        # Warmup scheduler: Linear increase
        warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor = 0.01,
            end_factor = 1.0,
            total_iters = self.warmup_epochs
        )

        # Cosine annealing scheduler
        cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max = self.epochs - self.warmup_epochs,
            eta_min = self.min_lr
        )

        # Combine schedulers
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers = [warmup_scheduler, cosine_scheduler],
            milestones = [self.warmup_epochs]
        )

        lr_scheduler_config = {
            "scheduler": scheduler,
            "interval": "epoch",
            "frequency": 1,
            "name": "CosineWarmup"
        }

        return {"optimizer": optimizer, "lr_scheduler": lr_scheduler_config}

    def forward(self, x, t):
        pred = self.model(x, t)
        return pred

    def training_step(self, train_batch):
        """
        Karras2022 eq. 181
        D_theta(x^hat; sigma) = c_skip*x^hat + c_out*F_theta(c_in*x^hat, c_noise)

        D_theta is the denoiser function
        """
        _, x_12, x_6, target_12, target_6 = train_batch

        y_12 = target_12[:, :-1]
        y_6 = target_6[:, :-1]

        valid_mask_12 = (1 - target_12[:, -1:])
        valid_mask_6 = (1 - target_6[:, -1:])


        sigma, lnsigma = sample_sigma(self.P_mean, self.P_std, y_12.size(0), y_12.device)

        # Network preconditioning (Karras2022, Table 1)
        c_skip, c_out, c_in, c_noise = precondition(sigma, lnsigma, self.sigma_data)

        # Evaluate, Karras2022, eq.181
        noisy_y_12 = y_12 + torch.randn_like(y_12) * sigma.view(-1, *([1]*(y_12.ndim - 1)))
        noisy_y_6  = y_6  + torch.randn_like(y_6)  * sigma.view(-1, *([1]*(y_6.ndim - 1)))

        y_12_in = c_in.view(-1, *([1]*(y_12.ndim - 1))) * noisy_y_12
        inputs_lr = torch.cat([y_12_in, x_12], dim = 1)

        y_6_in = c_in.view(-1, *([1]*(y_6.ndim - 1))) * noisy_y_6
        inputs_hr = torch.cat([y_6_in, x_6], dim = 1)

        F_out_lr, F_out_hr = self.backbone(inputs_lr, inputs_hr, c_noise)

        D_out_lr = c_skip.view(-1, *([1]*(y_12.ndim-1))) * noisy_y_12 + c_out.view(-1, *([1]*(y_12.ndim - 1))) * F_out_lr
        D_out_hr = c_skip.view(-1, *([1]*(y_6.ndim-1))) * noisy_y_6 + c_out.view(-1, *([1]*(y_6.ndim - 1))) * F_out_hr

        lambda_ = loss_weight(sigma, self.sigma_data, y_12.ndim - 1)

        per_channel_loss_lr = self.loss_fn(
            D_out_lr, y_12, valid_mask_12, lambda_, target_12
        )

        per_channel_loss_hr = self.loss_fn(
            D_out_hr, y_6, valid_mask_6, lambda_, target_6
        )

        loss = torch.cat([per_channel_loss_lr, per_channel_loss_hr]).mean()

        self.log('train_loss', loss, logger = True, prog_bar = True, sync_dist = True)

        for i, name in enumerate(self.config['target_12.5km'][:-1]):
            self.log(f"train_loss_{name}", per_channel_loss_lr[i], logger = True, sync_dist = True)

        for i, name in enumerate(self.config['target_6.25km'][:-1]):
            self.log(f"train_loss_{name}", per_channel_loss_hr[i], logger = True, sync_dist = True)

        return loss

    def on_train_batch_end(self, outputs, batch, batch_idx):
        self.ema.update_parameters(self.backbone)

    def validation_step(self, val_batch):
        _, x_12, x_6, target_12, target_6 = val_batch

        y_12 = target_12[:, :-1]
        y_6 = target_6[:, :-1]

        valid_mask_12 = (1 - target_12[:, -1:])
        valid_mask_6 = (1 - target_6[:, -1:])

        sigma, lnsigma = sample_sigma(self.P_mean, self.P_std, y_12.size(0), y_12.device)

        # Network preconditioning (Karras2022, Table 1)
        c_skip, c_out, c_in, c_noise = precondition(sigma, lnsigma, self.sigma_data)

        # Evaluate, Karras2022, eq.181
        noisy_y_12 = y_12 + torch.randn_like(y_12) * sigma.view(-1, *([1]*(y_12.ndim - 1)))
        noisy_y_6  = y_6  + torch.randn_like(y_6)  * sigma.view(-1, *([1]*(y_6.ndim - 1)))

        y_12_in = c_in.view(-1, *([1]*(y_12.ndim - 1))) * noisy_y_12
        inputs_lr = torch.cat([y_12_in, x_12], dim = 1)

        y_6_in = c_in.view(-1, *([1]*(y_6.ndim - 1))) * noisy_y_6
        inputs_hr = torch.cat([y_6_in, x_6], dim = 1)

        F_out_lr, F_out_hr = self.backbone(inputs_lr, inputs_hr, c_noise)

        D_out_lr = c_skip.view(-1, *([1]*(y_12.ndim-1))) * noisy_y_12 + c_out.view(-1, *([1]*(y_12.ndim - 1))) * F_out_lr
        D_out_hr = c_skip.view(-1, *([1]*(y_12.ndim-1))) * noisy_y_6 + c_out.view(-1, *([1]*(y_12.ndim - 1))) * F_out_hr

        lambda_ = loss_weight(sigma, self.sigma_data, y_12.ndim - 1)

        per_channel_loss_lr = self.loss_fn(
            D_out_lr, y_12, valid_mask_12, lambda_, target_12
        )

        per_channel_loss_hr = self.loss_fn(
            D_out_hr, y_6, valid_mask_6, lambda_, target_6
        )

        loss = torch.cat([per_channel_loss_lr,per_channel_loss_hr]).mean()

        self.log('val_loss', loss, logger = True, prog_bar = True, sync_dist = True)

        for i, name in enumerate(self.config['target_12.5km'][:-1]):
            self.log(f"val_loss_{name}", per_channel_loss_lr[i], logger = True, sync_dist = True)

        for i, name in enumerate(self.config['target_6.25km'][:-1]):
            self.log(f"val_loss_{name}", per_channel_loss_hr[i], logger = True, sync_dist = True)



    def _make_denoiser(self, x_12, x_6):
        def denoiser_fn(z_lr, z_hr, t):
            # c_skip  = sigma_data ** 2 / (t ** 2 + sigma_data ** 2)
            # c_out   = (t * sigma_data) / torch.sqrt(sigma_data ** 2 + t ** 2)
            # c_in    = 1. / torch.sqrt(t ** 2 + sigma_data ** 2)
            # c_noise = 0.25 * torch.log(t).unsqueeze(0)
            c_skip, c_out, c_in, c_noise = precondition(t, torch.log(t).unsqueeze(0), self.sigma_data)

            inputs_lr = torch.cat([z_lr * c_in.view(-1, *([1]*(z_lr.ndim-1))), x_12], dim = 1)
            inputs_hr = torch.cat([z_hr * c_in.view(-1, *([1]*(z_hr.ndim-1))), x_6], dim = 1)

            F_out_lr, F_out_hr = self.ema(inputs_lr, inputs_hr, c_noise)

            D_lr = c_skip * z_lr + c_out.view(-1, *([1] * (z_lr.ndim-1))) * F_out_lr
            D_hr = c_skip * z_hr + c_out.view(-1, *([1] * (z_hr.ndim-1))) * F_out_hr

            return D_lr, D_hr


        return denoiser_fn

    @torch.no_grad()
    def predict_single_timestep(self,
                                x_12,
                                x_6,
                                batch_size,
                                sampler = None,
                                n_inference_steps = 35):
        # Stochastic sampling using Huens 2nd
        # print("Entering predict loop")
        if sampler is None:
            sampler = MultiResHeunStochasticSampler()

        denoiser_fn = self._make_denoiser(x_12, x_6)

        # Simple Euler-integration scheme
        N =  n_inference_steps

        time_steps, gamma = sampler.setup_schedule(N, x_12.device)

        z_lr = torch.randn(batch_size, len(self.config['target_12.5km']) - 1, *x_12.shape[2:], device = x_12.device) * time_steps[0]
        z_hr = torch.randn(batch_size, len(self.config['target_6.25km']) - 1, *x_6.shape[2:], device = x_6.device) * time_steps[0]


        return sampler.step(z_lr, z_hr, denoiser_fn, time_steps, gamma, N)

    @torch.no_grad()
    def predict_batch(self,
                      x_12,
                      x_6,
                      sampler=None,
                      n_inference_steps = 35):
        if sampler is None:
            sampler = MultiResHeunStochasticSampler()

        batch_size = x_12.shape[0]
        denoiser_fn = self._make_denoiser(x_12, x_6)

        N = n_inference_steps
        time_steps, gamma = sampler.setup_schedule(N, x_12.device)

        z_lr = torch.randn(batch_size, len(self.config['target_12.5km']) - 1, *x_12.shape[2:], device = x_12.device) * time_steps[0]
        z_hr = torch.randn(batch_size, len(self.config['target_6.25km']) - 1, *x_6.shape[2:], device = x_6.device) * time_steps[0]

        return sampler.step(z_lr, z_hr, denoiser_fn, time_steps, gamma, N)

    @torch.no_grad()
    def animate_single_timestep(self,
                                x_12,
                                x_6,
                                batch_size,
                                sampler = None,
                                n_inference_steps = 35):

        N =  n_inference_steps
        if sampler is None:
            sampler = MultiResHeunStochasticSampler()

        # Stochastic sampling using Huens 2nd
        # print("Entering predict loop")
        denoiser_fn = self._make_denoiser(x_12, x_6)

        time_steps, gamma = sampler.setup_schedule(N, x_12.device)

        z_lr = torch.randn(batch_size, len(self.config['target_12.5km']) - 1, *x_12.shape[2:], device = x_12.device) * time_steps[0]
        z_hr = torch.randn(batch_size, len(self.config['target_6.25km']) - 1, *x_6.shape[2:], device = x_6.device) * time_steps[0]

        z_frames = torch.zeros(((2 * N)), *z_lr.shape[2:], device = x_12.device).unsqueeze(1).repeat(1, 4, 1, 1)
        z_frames[0, 0] = z_lr[0, 0]
        z_frames[0, 1] = z_lr[0, 1]
        z_frames[0, 2] = z_lr[0, 2]
        z_frames[0, 3] = z_lr[0, 3]

        def capture_frames(i, z_lr_step, z_hr_step, z_lr_corrected, z_hr_corrected):
            z_frames[2*i+1, 0] = z_lr_step[0, 0]
            z_frames[2*i+1, 1] = z_lr_step[0, 1]
            z_frames[2*i+1, 2] = z_lr_step[0, 2]
            z_frames[2*i+1, 3] = z_lr_step[0, 3]

            if z_lr_corrected is not None:
                z_frames[2*i+2, 0] = z_lr_corrected[0, 0]
                z_frames[2*i+2, 1] = z_lr_corrected[0, 1]
                z_frames[2*i+2, 2] = z_lr_corrected[0, 2]
                z_frames[2*i+2, 3] = z_lr_corrected[0, 3]

        sampler.step(z_lr, z_hr, denoiser_fn, time_steps, gamma, N, step_callback=capture_frames)

        return z_frames

    @torch.no_grad()
    def animate_hr_timestep(self,
                            x_12,
                            x_6,
                            batch_size,
                            sampler = None,
                            n_inference_steps = 35):

        N =  n_inference_steps
        if sampler is None:
            sampler = MultiResHeunStochasticSampler()

        # Stochastic sampling using Huens 2nd
        # print("Entering predict loop")
        denoiser_fn = self._make_denoiser(x_12, x_6)

        time_steps, gamma = sampler.setup_schedule(N, x_12.device)

        z_lr = torch.randn(batch_size, len(self.config['target_12.5km']) - 1, *x_12.shape[2:], device = x_12.device) * time_steps[0]
        z_hr = torch.randn(batch_size, len(self.config['target_6.25km']) - 1, *x_6.shape[2:], device = x_6.device) * time_steps[0]

        z_frames = torch.zeros(((1 * N)+1, *z_hr.shape[2:]), device = x_6.device).unsqueeze(1).repeat(1, 1, 1, 1)
        z_frames[0, 0] = z_hr[0, 0]

        def capture_frames(i, z_lr_step, z_hr_step, z_lr_corrected, z_hr_corrected):
            z_frames[i+1, 0] = z_hr_step

        sampler.step(z_lr, z_hr, denoiser_fn, time_steps, gamma, N, step_callback=capture_frames)

        return z_frames