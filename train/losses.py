import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
import numpy as np
from math import exp, isfinite
from dataclasses import dataclass
from bisect import bisect_right


class SSIM(torch.nn.Module):
    def __init__(self, window_size = 11, size_average = True):
        super(SSIM, self).__init__()
        self.window_size = window_size
        self.size_average = size_average
        self.channel = 1
        self.window = self._create_window(self.channel)

    def _gaussian(self):
        gauss = torch.Tensor([exp(-(x - self.window_size//2)**2/float(2*1.5**2)) for x in range(self.window_size)])
        return gauss/gauss.sum()

    def _create_window(self, channel):
        _1D_window = self._gaussian().unsqueeze(1)
        _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
        window = Variable(_2D_window.expand(channel, 1, self.window_size, self.window_size).contiguous())
        return window

    def _ssim(self, img1, img2):
        mu1 = F.conv2d(img1, self.window, padding = self.window_size//2, groups = self.channel)
        mu2 = F.conv2d(img2, self.window, padding = self.window_size//2, groups = self.channel)

        mu1_sq = mu1.pow(2)
        mu2_sq = mu2.pow(2)
        mu1_mu2 = mu1*mu2

        sigma1_sq = F.conv2d(img1*img1, self.window, padding = self.window_size//2, groups = self.channel) - mu1_sq
        sigma2_sq = F.conv2d(img2*img2, self.window, padding = self.window_size//2, groups = self.channel) - mu2_sq
        sigma12 = F.conv2d(img1*img2, self.window, padding = self.window_size//2, groups = self.channel) - mu1_mu2

        C1 = 0.01**2
        C2 = 0.03**2

        ssim_map = ((2*mu1_mu2 + C1)*(2*sigma12 + C2))/((mu1_sq + mu2_sq + C1)*(sigma1_sq + sigma2_sq + C2))

        if self.size_average:
            return ssim_map.mean()
        else:
            return ssim_map

    def forward(self, img1, img2):
        (_, channel, _, _) = img1.size()

        if channel == self.channel and self.window.data.type() == img1.data.type():
            window = self.window
        else:
            window = self._create_window(channel)

            if img1.is_cuda:
                window = window.cuda(img1.get_device())
            window = window.type_as(img1)

            self.window = window
            self.channel = channel


        return self._ssim(img1, img2)

class RGBLoss(nn.Module):
    def __init__(self, lambda_val=0.7):
        super(RGBLoss, self).__init__()
        self.lambda_val = lambda_val
        self.ssim = SSIM(size_average=False)

    def forward(self, pred, target):
        mse_loss = F.mse_loss(pred, target, reduction='none')
        mse_loss = mse_loss.mean(dim=tuple(range(1, pred.dim())))

        ssim_loss = 1 - self.ssim(pred, target)
        ssim_loss = ssim_loss.mean(dim=tuple(range(1, pred.dim())))

        loss = self.lambda_val * mse_loss + (1 - self.lambda_val) * ssim_loss
        return loss # [B]


STAGE_STARTS = (0, 30_000, 50_000, 70_000)


def stage_for_update(completed_steps, stage_starts=STAGE_STARTS):
    return bisect_right(stage_starts, completed_steps) - 1


@dataclass(frozen=True)
class Ramp:
    delay: int
    full: int

    def __post_init__(self):
        if type(self.delay) is not int or type(self.full) is not int or not 0 <= self.delay < self.full:
            raise ValueError("ramp requires integer 0 <= delay < full")

    def __call__(self, age):
        return min(1.0, max(0.0, (age - self.delay) / (self.full - self.delay)))


@dataclass(frozen=True)
class ConfidenceRegularization:
    count: float = 0.005
    color_aux: float = 0.25
    count_ramp: Ramp = Ramp(2_000, 8_000)
    color_aux_ramp: Ramp = Ramp(0, 2_000)

    def __post_init__(self):
        if isinstance(self.count, bool) or not isfinite(self.count) or self.count < 0:
            raise ValueError("count coefficient must be finite and nonnegative")
        if isinstance(self.color_aux, bool) or not isfinite(self.color_aux) or self.color_aux <= 0:
            raise ValueError("color_aux coefficient must be finite and positive")


@dataclass(frozen=True)
class ConfidenceLoss:
    total: torch.Tensor
    rgb: tuple
    count: tuple
    weights: tuple
    color_aux: tuple


def confidence_loss(stages, target, *, ssim_fn, completed_steps,
                    regularization=ConfidenceRegularization(), stage_starts=STAGE_STARTS):
    if type(completed_steps) is not int or completed_steps < 0:
        raise ValueError("completed_steps must be a nonnegative integer")
    if (not stages or len(stages) > len(stage_starts)
            or completed_steps < stage_starts[len(stages) - 1]):
        raise ValueError("loss prefixes must be active at completed_steps")
    gt = target.float().contiguous()
    rgb, count, weights, aux = [], [], [], []
    for index, stage in enumerate(stages):
        if stage.unweighted_image is None:
            raise ValueError("all active stages require unweighted RGB")
        pred = stage.image.float().contiguous()
        raw = stage.unweighted_image.float().contiguous()
        rgb.append(0.7 * F.l1_loss(pred, gt) + 0.3 * (1 - ssim_fn(pred, gt, reduction="mean")))
        raw_loss = 0.7 * F.l1_loss(raw, gt) + 0.3 * (1 - ssim_fn(raw, gt, reduction="mean"))
        count.append(stage.confidence.float().mean())
        age = completed_steps - stage_starts[index]
        weights.append(regularization.count * regularization.count_ramp(age))
        aux.append(regularization.color_aux * regularization.color_aux_ramp(age) * raw_loss)
    total = sum(rgb)
    for weight, term in zip(weights, count):
        total = total + weight * term
    total = total + sum(aux)
    return ConfidenceLoss(total, tuple(rgb), tuple(count), tuple(weights), tuple(aux))
    