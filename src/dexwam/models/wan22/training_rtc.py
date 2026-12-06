"""Clean action prefixes matching ss-soma feat/motubrain-rtc-ljf noise.py."""

import torch


def validate_rtc_config(enabled, simulated_delay, distribution, choices):
    """Validate the switch and Soma's mutually exclusive delay controls."""
    if not isinstance(enabled, bool):
        raise ValueError("training_rtc must be a boolean")
    if simulated_delay is not None and (
        type(simulated_delay) is not int or simulated_delay <= 0
    ):
        raise ValueError("rtc_simulated_delay must be a positive integer or null")
    if distribution not in ("exponential", "uniform"):
        raise ValueError("rtc_delay_distribution must be exponential or uniform")
    if choices is not None:
        if simulated_delay is not None:
            raise ValueError("rtc_delay_choices and rtc_simulated_delay are mutually exclusive")
        if not choices or any(type(delay) is not int or delay < 0 for delay in choices):
            raise ValueError("rtc_delay_choices must contain non-negative integers")
    if enabled and simulated_delay is None and choices is None:
        raise ValueError("training_rtc requires a delay range or rtc_delay_choices")


def sample_rtc_delay(device, simulated_delay, distribution, choices):
    """Use the same per-sample discrete draws as Soma's RTC preprocessor."""
    if choices is not None:
        index = torch.randint(len(choices), (1,), device=device).item()
        return choices[index]
    if distribution == "uniform":
        return torch.randint(simulated_delay, (1,), device=device).item()
    weights = torch.softmax(
        -torch.arange(simulated_delay, dtype=torch.float32, device=device), dim=0
    )
    return torch.multinomial(weights, 1).item()


def apply_training_rtc(action, noisy_action, timestep, mask, *,
                       simulated_delay, distribution, choices):
    """Return clean-prefix inputs, token times, loss mask and prefix lengths.

    Structural padding remains zero; the caller's action mask is not modified.
    A delay at or beyond the horizon masks the entire sample, as in Soma.
    """
    batch, horizon, _ = action.shape
    lengths = torch.tensor([
        min(sample_rtc_delay(action.device, simulated_delay, distribution, choices), horizon)
        for _ in range(batch)
    ], device=action.device)
    prefix = torch.arange(horizon, device=action.device)[None] < lengths[:, None]
    clean = action.masked_fill(~mask, 0)
    noisy_action = torch.where(prefix[..., None], clean, noisy_action)
    token_timestep = timestep[:, None].expand(-1, horizon).masked_fill(prefix, 0)
    loss_mask = mask & ~prefix[..., None]
    return noisy_action, token_timestep, loss_mask, lengths
