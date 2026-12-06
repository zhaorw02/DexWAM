"""Inference-only acceleration adapted from ss-inference's embodied hooks.

Wan uses different video/action schedules and three video views. Keep separate
clocks when extrapolating velocities, and require both streams to converge.
"""

from collections.abc import Callable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
import logging
import math

import torch
from torch import nn
from torch.nn import functional as F

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AccelerationConfig:
    """Runtime options; never saved into or applied to training weights."""

    offload_encoders: bool = False
    cache_conditioning: bool = True
    cache_prompt: bool = True
    compile_dit: bool = False
    compile_mode: str = "reduce-overhead"
    compile_fullgraph: bool = False
    dit_cache_threshold: float | None = None
    dit_cache_threshold_2: float | None = None
    dit_cache_skip_steps: int = 4
    dit_cache_skip_steps_2: int = 2
    dit_cache_damping: float = 0.25
    quantize_fp8: bool = False
    # Large video GEMMs benefit most; preserve the short action stream in BF16.
    fp8_include_patterns: tuple[str, ...] = ("mixtures.video.blocks.",)

    def __post_init__(self):
        for threshold in (self.dit_cache_threshold, self.dit_cache_threshold_2):
            if threshold is not None and not -1 <= threshold <= 1:
                raise ValueError("DiT cache thresholds must be in [-1, 1]")
        if self.dit_cache_threshold_2 is not None:
            if self.dit_cache_threshold is None or self.dit_cache_threshold_2 > self.dit_cache_threshold:
                raise ValueError("Secondary threshold requires a primary threshold >= it")
        for steps in (self.dit_cache_skip_steps, self.dit_cache_skip_steps_2):
            if not isinstance(steps, int) or isinstance(steps, bool) or steps < 0:
                raise ValueError("DiT cache skip steps must be nonnegative integers")
        if not math.isfinite(self.dit_cache_damping) or self.dit_cache_damping < 0:
            raise ValueError("DiT cache damping must be finite and nonnegative")
        if not self.fp8_include_patterns or isinstance(self.fp8_include_patterns, str):
            raise ValueError("FP8 requires a nonempty list of module-name patterns")
        if any(not isinstance(pattern, str) or not pattern for pattern in self.fp8_include_patterns):
            raise ValueError("FP8 module-name patterns must be nonempty strings")


class DiTCache:
    """Per-rollout dual-threshold velocity cache with damped extrapolation."""

    def __init__(self, config: AccelerationConfig):
        self.config = config
        self.history = []
        self.remaining = 0
        self.real_forward_count = 0
        self.skip_forward_count = 0

    def step(self, video_t: float, action_t: float, predict: Callable,
             step_index: int, *, force_forward: bool = False) -> tuple[dict, torch.Tensor]:
        """Predict or extrapolate; callers force the final denoising step."""
        cfg = self.config
        if cfg.dit_cache_threshold is None:
            self.real_forward_count += 1
            return predict()
        if force_forward:
            self.remaining = 0
        if self.remaining:
            self.remaining -= 1
            self.skip_forward_count += 1
            return self._extrapolate(video_t, action_t)

        videos, action = predict()
        self.real_forward_count += 1
        if self.history and step_index >= 2 and not force_forward:
            _, _, previous_videos, previous_action = self.history[-1]
            # Every sample, view and the action stream must have converged.
            # The clamped observation frame must not dominate video similarity.
            similarities = [self._similarity(action, previous_action)]
            for name in videos:
                similarities.append(self._similarity(
                    videos[name][:, :, 1:], previous_videos[name][:, :, 1:]))
            similarity = torch.stack(similarities).amin().item()
            if similarity > cfg.dit_cache_threshold:
                self.remaining = cfg.dit_cache_skip_steps
            elif cfg.dit_cache_threshold_2 is not None and similarity > cfg.dit_cache_threshold_2:
                self.remaining = cfg.dit_cache_skip_steps_2
        self.history.append((
            float(video_t), float(action_t),
            {name: value.detach().float().clone() for name, value in videos.items()},
            action.detach().float().clone(),
        ))
        self.history = self.history[-2:]
        return videos, action

    @staticmethod
    def _similarity(current, previous):
        return F.cosine_similarity(
            current.detach().float().flatten(1), previous.flatten(1), dim=1).amin()

    def _extrapolate(self, video_t, action_t):
        vt1, at1, videos1, action1 = self.history[-1]
        vt0, at0, videos0, action0 = self.history[-2]
        damping = self.config.dit_cache_damping
        video_scale = damping * (video_t - vt1) / (vt1 - vt0) if abs(vt1 - vt0) > 1e-8 else 0
        action_scale = damping * (action_t - at1) / (at1 - at0) if abs(at1 - at0) > 1e-8 else 0
        videos = {name: value + (value - videos0[name]) * video_scale for name, value in videos1.items()}
        return videos, action1 + (action1 - action0) * action_scale


class FP8Linear(nn.Module):
    """Dynamic per-tensor E4M3 activation/weight GEMM, as in ss-inference."""

    def __init__(self, linear: nn.Linear):
        super().__init__()
        weight = linear.weight.detach().float()
        scale = (weight.abs().amax() / 448.0).clamp_min(1e-12)
        self.register_buffer("weight_fp8", (weight / scale).to(torch.float8_e4m3fn).contiguous())
        self.register_buffer("scale", scale.reshape(1))
        self.register_buffer("bias", None if linear.bias is None else linear.bias.detach().clone())
        self.in_features = linear.in_features
        self.out_features = linear.out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Pad small row counts for scaled_mm and restore the original shape."""
        shape = x.shape
        flat = x.reshape(-1, self.in_features)
        scale = (flat.float().abs().amax() / 448.0).clamp_min(1e-12)
        padding = (-flat.shape[0]) % 16
        if padding:
            flat = F.pad(flat, (0, 0, 0, padding))
        quantized = (flat.float() / scale).to(torch.float8_e4m3fn).contiguous()
        output = torch._scaled_mm(
            quantized, self.weight_fp8.t(), scale_a=scale.reshape(1),
            scale_b=self.scale, out_dtype=x.dtype,
        )[:math.prod(shape[:-1])]
        if self.bias is not None:
            output = output + self.bias
        return output.reshape(*shape[:-1], self.out_features)


def quantize_fp8(model: nn.Module, patterns: tuple[str, ...]) -> int:
    """Quantize selected aligned linears, after strict checkpoint loading."""
    parameter = next(model.parameters())
    if parameter.device.type != "cuda" or parameter.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError("FP8 inference requires CUDA with BF16 or FP16 model weights")
    if torch.cuda.get_device_capability(parameter.device) < (8, 9):
        raise ValueError("FP8 inference requires compute capability >= 8.9")
    count = 0
    for name, module in list(model.named_modules()):
        if not isinstance(module, nn.Linear) or not any(pattern in name for pattern in patterns):
            continue
        if module.in_features % 16 or module.out_features % 16:
            continue
        parent_name, _, child_name = name.rpartition(".")
        setattr(model.get_submodule(parent_name), child_name, FP8Linear(module))
        count += 1
    # Release packed full-precision storage after replacing Q/K/V with FP8.
    for module in model.modules():
        if hasattr(module, "_pack_projection"):
            module._pack_projection()
    if not count:
        raise ValueError("No aligned Linear layers matched the FP8 include patterns")
    logger.info("Quantized %d inference Linear layers to FP8", count)
    return count


def configure(model: nn.Module, options: Mapping) -> None:
    """Attach acceleration after eval() and checkpoint load; training is eager."""
    if model.training:
        raise ValueError("Configure inference acceleration only after model.eval()")
    if hasattr(model, "inference_acceleration"):
        raise ValueError("Inference acceleration has already been configured")
    config = AccelerationConfig(**dict(options))
    if config.offload_encoders:
        if model.text_encoder is not None:
            model.text_encoder.to("cpu")
        model.vae.to("cpu")
        release_cuda_cache(model.device)
    # Quantization must precede compilation, matching ss-inference.
    if config.quantize_fp8:
        quantize_fp8(model.mot, config.fp8_include_patterns)
    if config.compile_dit:
        model._inference_joint_layer = torch.compile(
            model.mot._forward_joint_layer, mode=config.compile_mode,
            fullgraph=config.compile_fullgraph, dynamic=False,
        )
    model.inference_acceleration = config
    logger.info("Falcon inference acceleration: %s", config)


def release_cuda_cache(device: torch.device) -> None:
    """Release unused allocations on the policy's device after offloading."""
    device = torch.device(device)
    if device.type == "cuda":
        with torch.cuda.device(device):
            torch.cuda.empty_cache()


@contextmanager
def vae_encoding_stage(model: nn.Module):
    """Keep the VAE on GPU for all views, then offload even on failure."""
    config = getattr(model, "inference_acceleration", None)
    if config is None or not config.offload_encoders:
        yield
        return
    try:
        model.vae.to(model.device)
        yield
    finally:
        # Wan's feature-cache lists are not registered buffers. A failed encode
        # can retain CUDA tensors there even after module.to("cpu").
        if hasattr(model.vae.model, "clear_cache"):
            model.vae.model.clear_cache()
        model.vae.to("cpu")
        release_cuda_cache(model.device)
