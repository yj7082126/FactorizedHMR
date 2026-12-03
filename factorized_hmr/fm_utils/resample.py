from __future__ import annotations

from abc import ABC, abstractmethod
import math

import torch


def create_named_schedule_sampler(name, diffusion):
    if name == "uniform":
        return UniformTimeSampler(diffusion)
    if name == "logit-normal":
        return LogitNormalSampler(diffusion)
    raise NotImplementedError(f"unknown flow-matching schedule sampler: {name}")


class ScheduleSampler(ABC):
    @abstractmethod
    def sample(self, batch_size, device):
        raise NotImplementedError


class UniformTimeSampler(ScheduleSampler):
    def __init__(self, diffusion):
        self.diffusion = diffusion

    def sample(self, batch_size, device):
        t = torch.rand(batch_size, device=device)
        t = self.diffusion.clamp_time(t)
        weights = torch.ones_like(t)
        return t, weights


class LogitNormalSampler(ScheduleSampler):
    def __init__(self, diffusion, mean=0.0, std=1.0):
        self.diffusion = diffusion
        self.mean = mean
        self.std = std

    def sample(self, batch_size, device):
        z = torch.randn(batch_size, device=device) * self.std + self.mean
        t = torch.sigmoid(z)
        t = self.diffusion.clamp_time(t)
        p = (
            torch.exp(-0.5 * ((torch.logit(t) - self.mean) / self.std) ** 2)
            / (self.std * math.sqrt(2.0 * math.pi) * t * (1.0 - t))
        )
        weights = 1.0 / p.clamp_min(1e-6)
        weights = weights / weights.mean().clamp_min(1e-6)
        return t, weights
