"""Shared rotation, image and normalization utilities for robot training."""
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

VIEW_NAMES = ("cam_high", "cam_left_wrist", "cam_right_wrist")


def resize_rgb(frame: np.ndarray, size: tuple[int, int]) -> torch.Tensor:
    """Apply the same RGB resize/padding for ARIO training and live inference."""
    if frame.ndim != 3 or frame.shape[-1] != 3 or frame.dtype != np.uint8:
        raise ValueError("Expected an HWC uint8 RGB image")
    height, width = size
    h, w = frame.shape[:2]
    scale = min(height / h, width / w)
    nh, nw = int(h * scale), int(w * scale)
    image = np.asarray(Image.fromarray(frame).resize((nw, nh), Image.Resampling.LANCZOS))
    padded = np.zeros((height, width, 3), dtype=np.uint8)
    y, x = (height - nh) // 2, (width - nw) // 2
    padded[y:y + nh, x:x + nw] = image
    return torch.from_numpy(padded).permute(2, 0, 1).float().div(127.5).sub(1)


def rot6d_to_matrix(value):
    """Decode Falcon's column-major 6D rotation representation."""
    first = F.normalize(value[..., :3], dim=-1, eps=1e-8)
    second = value[..., 3:] - (first * value[..., 3:]).sum(-1, keepdim=True) * first
    second = F.normalize(second, dim=-1, eps=1e-8)
    return torch.stack((first, second, torch.linalg.cross(first, second)), dim=-1)


def matrix_to_rot6d(matrix):
    return torch.cat((matrix[..., :, 0], matrix[..., :, 1]), dim=-1)


class ActionNormalizer:
    """Falcon stepwise q99 normalization; preserve dimensions with span < 1e-3."""


    def __call__(self, action, *, inverse=False):
        steps = action.shape[-2]
        if self.low.ndim == 2 and steps > self.low.shape[0]:
            raise ValueError("Action horizon exceeds stepwise statistics")
        low, high, mask = (x[:steps] if x.ndim == 2 else x for x in (self.low, self.high, self.mask))
        low, high, mask = low.to(action.device), high.to(action.device), mask.to(action.device)
        if inverse:
            converted = (action + 1) * 0.5 * (high - low) + low
        else:
            converted = (action - low) / torch.where(mask, high - low, 1.0) * 2 - 1
        return torch.where(mask, converted, action)
