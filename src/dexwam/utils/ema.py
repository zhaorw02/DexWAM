"""FP32 weight EMA for replicated DexWAM training, independent of frozen encoders."""

import math

import torch


class ModelEMA:
    def __init__(self, model, *, decay=0.9999, warmup=True, device="cpu", sharded=False, power=None):
        if not math.isfinite(decay) or not 0 <= decay < 1:
            raise ValueError("EMA decay must be finite and in [0, 1)")
        self.decay = float(decay)
        self.warmup = bool(warmup)
        self.num_updates = 0
        if power is not None and (not math.isfinite(power) or power <= 0):
            raise ValueError("EMA power must be finite and positive")
        self.power = power
        self.device = torch.device(device)
        dist = torch.distributed
        self.world_size = dist.get_world_size() if sharded and dist.is_initialized() else 1
        self.rank = dist.get_rank() if self.world_size > 1 else 0
        self.layout = {}
        self.weights = {group: {} for group in self.modules(model)}
        entries = [(group, name, value) for group, module in self.modules(model).items()
                   for name, value in module.state_dict().items()]
        loads = [0] * self.world_size
        # Whole-tensor ownership avoids per-step communication for replicated DDP.
        for group, name, value in sorted(entries, key=lambda item: -item[2].numel()):
            owner = min(range(self.world_size), key=loads.__getitem__)
            dtype = torch.float32 if value.is_floating_point() else value.dtype
            loads[owner] += value.numel() * torch.empty((), dtype=dtype).element_size()
            self.layout[group, name] = (owner, value.shape, dtype)
        for group, name, value in entries:
            owner, _, dtype = self.layout[group, name]
            if owner == self.rank:
                self.weights[group][name] = value.detach().to(device=self.device, dtype=dtype, copy=True)

    @staticmethod
    def modules(model):
        if not hasattr(model, "mot"):
            raise ValueError("EMA currently requires a DexWAM model with a MoT module")
        modules = {"mot": model.mot}
        return modules

    @torch.no_grad()
    def update(self, model):
        self.num_updates += 1
        decay = self.decay
        if self.warmup:
            warmup_decay = ((1 + self.num_updates) / (10 + self.num_updates)
                            if self.power is None else 1 - (1 + self.num_updates) ** (-self.power))
            decay = min(decay, warmup_decay)
        batches = {}
        for group, module in self.modules(model).items():
            parameter_names = set(dict(module.named_parameters()))
            for name, value in module.state_dict().items():
                if name not in self.weights[group]:
                    continue
                shadow = self.weights[group][name]
                source = value.detach().to(device=shadow.device, dtype=shadow.dtype)
                # Buffers (including counters) track the current model exactly.
                if name in parameter_names and shadow.is_floating_point():
                    shadows, sources = batches.setdefault((shadow.device, shadow.dtype), ([], []))
                    shadows.append(shadow)
                    sources.append(source)
                else:
                    shadow.copy_(source)

        for shadows, sources in batches.values():
            torch._foreach_lerp_(shadows, sources, 1 - decay)

    def _state(self, weights):
        return {"decay": self.decay, "warmup": self.warmup, "power": self.power,
                "num_updates": self.num_updates, "weights": weights}

    def state_dict(self):
        if self.world_size > 1:
            raise RuntimeError("Use gather_state_dict on every rank to save sharded EMA")
        return self._state(self.weights)

    @torch.no_grad()
    def gather_state_dict(self):
        """All ranks participate; only rank 0 receives a complete CPU snapshot."""
        weights = {group: {} for group in self.weights} if self.rank == 0 else None
        for (group, name), (owner, shape, dtype) in self.layout.items():
            if owner == self.rank:
                value = self.weights[group][name].contiguous()
                if owner != 0 and value.numel():
                    torch.distributed.send(value, dst=0)
            if self.rank == 0:
                if owner != 0:
                    value = torch.empty(shape, dtype=dtype, device=self.device)
                    if value.numel():
                        torch.distributed.recv(value, src=owner)
                weights[group][name] = value.to(device="cpu", copy=True)
        return self._state(weights) if self.rank == 0 else None

    @torch.no_grad()
    def load_state_dict(self, state):
        decay = float(state["decay"])
        updates = state["num_updates"]
        if not math.isfinite(decay) or not 0 <= decay < 1 or type(updates) is not int or updates < 0:
            raise ValueError("Invalid EMA decay or update count in checkpoint")
        weights = state["weights"]
        if weights.keys() != self.weights.keys():
            raise ValueError("EMA checkpoint module names do not match the model")
        for group, values in self.weights.items():
            expected = {name for g, name in self.layout if g == group}
            if weights[group].keys() != expected:
                raise ValueError(f"EMA checkpoint parameter names do not match {group}")
            for name in expected:
                if self.layout[group, name][1] != weights[group][name].shape:
                    raise ValueError(f"EMA checkpoint shape mismatch: {group}.{name}")
        for group, values in self.weights.items():
            for name, target in values.items():
                target.copy_(weights[group][name])
        power = state.get("power")
        if power is not None and (not math.isfinite(power) or power <= 0):
            raise ValueError("Invalid EMA power in checkpoint")
        self.power = power
        self.decay, self.warmup, self.num_updates = decay, bool(state["warmup"]), updates


def select_checkpoint_weights(payload, mode="auto"):
    """Return a shallow payload view; never replace raw training weights in-place."""
    if mode not in {"auto", "raw", "ema"}:
        raise ValueError("Checkpoint weights must be auto, raw, or ema")
    if payload.get("weight_type") == "ema":
        if mode == "raw":
            raise ValueError("This checkpoint contains only EMA weights; raw weights were not saved")
        return payload
    if mode == "raw" or (mode == "auto" and "ema" not in payload):
        return payload
    if "ema" not in payload:
        raise ValueError("EMA weights were requested, but this checkpoint has no EMA")
    weights = payload["ema"]["weights"]
    expected = {name for name in ("mot", "proprio_encoder") if name in payload}
    if set(weights) != expected or "mot" not in weights:
        raise ValueError("EMA checkpoint modules do not match the raw checkpoint")
    return {**payload, **weights}
