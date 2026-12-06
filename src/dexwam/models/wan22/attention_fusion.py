"""Fused attention plumbing without changing Wan parameter names or shapes."""
from functools import lru_cache
from contextlib import contextmanager

import torch
from torch import nn
from torch.nn import functional as F


def rms_norm_math(x, weight, eps):
    values = x.float()
    return (values * torch.rsqrt(values.square().mean(-1, keepdim=True) + eps)
            * weight.float()).to(x.dtype)


def rotary_math(x, freqs, num_heads):
    # Keep adjacent-pair Wan ordering and the supplied frequencies. FP32 is
    # sufficient for fp16/bf16/float inputs; double inputs retain FP64 precision.
    values = x.reshape(*x.shape[:2], num_heads, -1, 2)
    dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    values = values.to(dtype)
    phase = torch.view_as_real(freqs).to(dtype)
    a, b = values[..., 0], values[..., 1]
    c, s = phase[..., 0], phase[..., 1]
    return torch.stack((a * c - b * s, a * s + b * c), dim=-1).flatten(2).to(x.dtype)


@lru_cache(maxsize=1)
def fused_rms_norm():
    # Inductor fuses the FP32 reduction/normalization/casts and their backward.
    return torch.compile(rms_norm_math, fullgraph=True, dynamic=True)


@lru_cache(maxsize=1)
def fused_rotary():
    return torch.compile(rotary_math, fullgraph=True, dynamic=True)


def rms_norm(x, weight, eps):
    if x.is_cuda and not torch.compiler.is_compiling():
        return fused_rms_norm()(x, weight, eps)
    return rms_norm_math(x, weight, eps)


def rotary(x, freqs, num_heads):
    if x.is_cuda and not torch.compiler.is_compiling():
        return fused_rotary()(x, freqs, num_heads)
    return rotary_math(x, freqs, num_heads)


class _PackedLinear(torch.autograd.Function):
    """One GEMM with separate legacy parameters receiving split gradients."""

    @staticmethod
    def forward(ctx, x, weight, bias, *parameters):
        dtype = torch.get_autocast_dtype(x.device.type) if torch.is_autocast_enabled(x.device.type) else x.dtype
        values, matrix = x.to(dtype), weight.to(dtype)
        ctx.save_for_backward(values, matrix)
        ctx.parts = len(parameters) // 2
        ctx.input_dtype = x.dtype
        ctx.parameter_dtypes = tuple(p.dtype for p in parameters)
        return F.linear(values, matrix, bias.to(dtype))

    @staticmethod
    def backward(ctx, grad):
        values, matrix = ctx.saved_tensors
        grad = grad.to(matrix.dtype)
        dx = grad.matmul(matrix).to(ctx.input_dtype) if ctx.needs_input_grad[0] else None
        parameter_grads = [None] * (ctx.parts * 2)
        flat_grad = grad.reshape(-1, grad.shape[-1])
        if any(ctx.needs_input_grad[3:3 + ctx.parts]):
            dw = flat_grad.transpose(0, 1).matmul(values.reshape(-1, values.shape[-1]))
            for i, part in enumerate(dw.chunk(ctx.parts, dim=0)):
                if ctx.needs_input_grad[3 + i]:
                    parameter_grads[i] = part.to(ctx.parameter_dtypes[i])
        if any(ctx.needs_input_grad[3 + ctx.parts:]):
            db = flat_grad.sum(0)
            for i, part in enumerate(db.chunk(ctx.parts, dim=0)):
                if ctx.needs_input_grad[3 + ctx.parts + i]:
                    parameter_grads[ctx.parts + i] = part.to(ctx.parameter_dtypes[ctx.parts + i])
        return dx, None, None, *parameter_grads


def _repack_hook(module, incompatible_keys):
    module._pack_projection()


class PackedProjectionMixin:
    """Store independent Linear parameters as nonoverlapping packed views.

    Parameters retain identity, shape and checkpoint names. Optimizers still see
    the original Q/K/V parameters. Repacking occurs only on setup, load or .to(),
    never on each ordinary training step. No additional full weight copy remains.
    """

    def setup_projection(self, names):
        self._projection_names = tuple(names)
        self._pack_projection()
        self.register_load_state_dict_post_hook(_repack_hook)

    @torch.no_grad()
    def _pack_projection(self):
        layers = [getattr(self, name) for name in self._projection_names]
        if not all(type(layer) is nn.Linear for layer in layers):
            self._packed_weight = self._packed_bias = None
            return
        self._packed_weight = torch.cat([layer.weight for layer in layers], dim=0)
        self._packed_bias = torch.cat([layer.bias for layer in layers], dim=0)
        for layer, weight, bias in zip(layers, self._packed_weight.chunk(len(layers), 0),
                                      self._packed_bias.chunk(len(layers), 0)):
            layer.weight.data = weight
            layer.bias.data = bias

    def _apply(self, fn, recurse=True):
        result = super()._apply(fn, recurse=recurse)
        if hasattr(self, '_projection_names'):
            self._pack_projection()
        return result

    def project_packed(self, x):
        layers = [getattr(self, name) for name in self._projection_names]
        if not all(type(layer) is nn.Linear for layer in layers):
            # Preserve optional FP8 inference modules and their quantization.
            return tuple(layer(x) for layer in layers)
        # deepcopy or assign=True loading can replace storage. The load hook
        # handles normal restores; this also makes copied models safe.
        if not torch.compiler.is_compiling():
            weights = self._packed_weight.chunk(len(layers), 0)
            biases = self._packed_bias.chunk(len(layers), 0)
            if any(layer.weight.data_ptr() != weight.data_ptr() or layer.bias.data_ptr() != bias.data_ptr()
                   for layer, weight, bias in zip(layers, weights, biases)):
                self._pack_projection()
        result = _PackedLinear.apply(x, self._packed_weight, self._packed_bias,
                                     *(layer.weight for layer in layers), *(layer.bias for layer in layers))
        return result.chunk(len(layers), dim=-1)


@contextmanager
def checkpoint_projection_storage(model):
    """Give safetensors complete individual storages during full-state I/O.

    This changes only parameter storage, not parameter identity or values; AdamW
    state remains attached to the same parameters. Normal steps stay packed.
    """
    modules = [module for module in model.modules() if isinstance(module, PackedProjectionMixin)
               and all(type(getattr(module, name)) is nn.Linear for name in module._projection_names)]
    try:
        with torch.no_grad():
            for module in modules:
                for name in module._projection_names:
                    layer = getattr(module, name)
                    layer.weight.data = layer.weight.detach().clone()
                    layer.bias.data = layer.bias.detach().clone()
                module._packed_weight = module._packed_bias = None
        yield
    finally:
        for module in modules:
            module._pack_projection()
