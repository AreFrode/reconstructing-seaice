import torch

from tqdm import tqdm

from abc import ABC, abstractmethod
from diffusice.samplers import HeunStochasticSampler

class BaseSampler(ABC):
    @abstractmethod
    def setup_schedule(self, N, sigma_min, sigma_max, rho, device):
        ...

    @abstractmethod
    @torch.no_grad()
    def step(self, z, denoiser_fn, time_steps, gamma, N, step_callback = None):
        ...



class MultiResHeunStochasticSampler(HeunStochasticSampler):
    """
    Operated on paired (z_lr, z_hr)
    """

    @torch.no_grad()
    def step(self, z_lr, z_hr, denoiser_fn, time_steps, gamma, N, step_callback = None):
        z_lr_step = z_lr
        z_hr_step = z_hr

        for i in tqdm(range(N), leave = False):
            eps_lr = torch.randn_like(z_lr) * self.S_noise
            eps_hr = torch.randn_like(z_hr) * self.S_noise

            t_hat_i = time_steps[i] * (1 + gamma[i])
            noise_mag = torch.sqrt((t_hat_i ** 2) - time_steps[i]**2)

            z_lr_hat = z_lr + noise_mag * eps_lr
            z_hr_hat = z_hr + noise_mag * eps_hr

            D_out_lr, D_out_hr = denoiser_fn(z_lr_hat, z_hr_hat, t_hat_i)

            dt = time_steps[i+1] - t_hat_i
            scale_factor = 1. / t_hat_i

            dxdt_lr = scale_factor * (z_lr_hat - D_out_lr)
            dxdt_hr = scale_factor * (z_hr_hat - D_out_hr)

            z_lr_step = z_lr_hat + dt * dxdt_lr
            z_hr_step = z_hr_hat + dt * dxdt_hr

            z_lr_corrected = None
            z_hr_corrected = None

            if time_steps[i+1] != 0:
                D_out_lr_step, D_out_hr_step = denoiser_fn(z_lr_step, z_hr_step, time_steps[i+1])

                scale_factor_step = 1. / time_steps[i+1]
                dxdt_lr_step = scale_factor_step * (z_lr_step - D_out_lr_step)
                dxdt_hr_step = scale_factor_step * (z_hr_step - D_out_hr_step)

                z_lr_corrected = z_lr_hat + dt * (0.5 * dxdt_lr + 0.5 * dxdt_lr_step)
                z_hr_corrected = z_hr_hat + dt * (0.5 * dxdt_hr + 0.5 * dxdt_hr_step)

                z_lr = z_lr_corrected
                z_hr = z_hr_corrected

            if step_callback is not None:
                step_callback(i, z_lr_step, z_hr_step, z_lr_corrected, z_hr_corrected)

        return z_lr_step, z_hr_step
        