import math

from torch.optim.lr_scheduler import _LRScheduler


class WarmupCosineLR(_LRScheduler):
    """Epoch-based linear warmup followed by cosine decay."""

    def __init__(
        self,
        optimizer,
        warmup_epochs,
        max_epochs,
        min_lr_ratio=0.01,
        last_epoch=-1,
    ):
        if max_epochs <= 0:
            raise ValueError(f"max_epochs must be positive, got {max_epochs}")
        if warmup_epochs < 0:
            raise ValueError(f"warmup_epochs must be non-negative, got {warmup_epochs}")
        if warmup_epochs >= max_epochs:
            raise ValueError(
                f"warmup_epochs must be smaller than max_epochs, got {warmup_epochs} and {max_epochs}"
            )
        if not (0.0 <= min_lr_ratio <= 1.0):
            raise ValueError(
                f"min_lr_ratio must be in [0, 1], got {min_lr_ratio}"
            )

        self.warmup_epochs = warmup_epochs
        self.max_epochs = max_epochs
        self.min_lr_ratio = min_lr_ratio
        super().__init__(optimizer, last_epoch=last_epoch)

    def _lr_scale(self):
        epoch = self.last_epoch

        if self.warmup_epochs > 0 and epoch < self.warmup_epochs:
            return float(epoch + 1) / float(self.warmup_epochs)

        cosine_total = self.max_epochs - self.warmup_epochs
        cosine_epoch = min(max(epoch - self.warmup_epochs, 0), cosine_total)
        cosine_progress = float(cosine_epoch) / float(cosine_total)
        cosine_scale = 0.5 * (1.0 + math.cos(math.pi * cosine_progress))
        return self.min_lr_ratio + (1.0 - self.min_lr_ratio) * cosine_scale

    def get_lr(self):
        scale = self._lr_scale()
        return [base_lr * scale for base_lr in self.base_lrs]
