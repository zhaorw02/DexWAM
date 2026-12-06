"""DexWAM multiview video/action model with bridges at every action layer."""

import math

import torch
from torch import nn

from dexwam.datasets.common import VIEW_NAMES
from dexwam.models.wan22 import falcon_attention
from dexwam.models.wan22 import inference_acceleration
from dexwam.models.wan22.training_rtc import apply_training_rtc, validate_rtc_config
from dexwam.models.wan22.dexwam_base import DexWAMBase
from dexwam.models.wan22.action_dit import build_falcon_encoder
from dexwam.models.wan22.wan_video_dit import sinusoidal_embedding_1d


def visibility_masks(video_length, action_length, device):
    """Rows are queries, columns are keys; True means visible."""
    mask = torch.zeros(video_length + action_length, video_length + action_length, dtype=torch.bool, device=device)
    mask[:video_length, :video_length] = True
    mask[video_length:, video_length:] = True
    bridge = mask.clone()
    bridge[video_length:, :video_length] = True
    return mask, bridge


def masked_action_mse(prediction, target, mask):
    error = (prediction.float() - target.float()).square().masked_fill(~mask, 0)
    return (error.sum((1, 2)) / mask.sum((1, 2)).clamp_min(1)).mean()


def lightwheel_action_loss_metrics(prediction, target, mask):
    """Detached per-part masked MSE for the wrist-first LightwheelHand 67D layout.

    Each part uses its own valid-element denominator, like the total action
    loss; these are diagnostics, not additional terms in the training objective.
    Other action layouts must not use these semantic slices.
    """
    if prediction.shape[-1] != 67:
        return {}
    groups = {
        "left_wrist": (0, 9), "left_fingers": (9, 29),
        "right_wrist": (29, 38), "right_fingers": (38, 58),
        "camera": (58, 67),
    }
    with torch.no_grad():
        return {
            f"loss_action_{name}": masked_action_mse(
                prediction[..., start:end], target[..., start:end], mask[..., start:end])
            for name, (start, end) in groups.items()
        }


class DexWAM(DexWAMBase):
    """Independent view VAE/RoPE with MoT bridges at every action layer."""

    def configure_alignment(self, action_rope_factor=8.0,
                            attention_backend="flash_attn", video_full_noise_prob=0.0, view_names=VIEW_NAMES,
                            train_video_only=False, bidirectional_bridge=False, video_enhance=None, state_dim=None,
                            training_rtc=False, rtc_simulated_delay=14,
                            rtc_delay_distribution="uniform", rtc_delay_choices=None, wrist_view_dropout_prob=0.0):
        validate_rtc_config(training_rtc, rtc_simulated_delay, rtc_delay_distribution, rtc_delay_choices)
        if training_rtc and train_video_only:
            raise ValueError("training_rtc requires action training")
        self.wrist_view_dropout_prob = float(wrist_view_dropout_prob)
        if not 0 <= self.wrist_view_dropout_prob <= 1:
            raise ValueError("wrist_view_dropout_prob must be in [0, 1]")
        self.training_rtc = training_rtc
        self.rtc_simulated_delay = rtc_simulated_delay
        self.rtc_delay_distribution = rtc_delay_distribution
        self.rtc_delay_choices = None if rtc_delay_choices is None else tuple(rtc_delay_choices)
        if self.compile_training_denoise:
            raise ValueError("Falcon alignment currently uses eager MoT layers; disable compile_training_denoise")
        from .video_enhance import VideoEnhancePreprocessor
        self.video_enhance = VideoEnhancePreprocessor(**dict(video_enhance)) if video_enhance is not None else None
        self.train_video_only = bool(train_video_only)
        self.state_dim = state_dim
        if state_dim is not None:
            if not isinstance(state_dim, int) or state_dim <= 0 or train_video_only:
                raise ValueError("state_dim must be positive and requires the action expert")
            self.mot.state_encoder = build_falcon_encoder(
                state_dim, self.action_expert.hidden_dim,
            ).to(device=self.device, dtype=self.torch_dtype)
        self.bidirectional_bridge = bool(bidirectional_bridge)
        if self.train_video_only and self.bidirectional_bridge:
            raise ValueError("Bidirectional bridges require action training")
        if attention_backend != "flash_attn":
            raise ValueError("Falcon alignment requires attention_backend=flash_attn")
        self.attention_backend = attention_backend
        self.video_full_noise_prob = float(video_full_noise_prob)
        if not 0.0 <= self.video_full_noise_prob <= 1.0:
            raise ValueError("video_full_noise_prob must be in [0, 1]")
        for expert in (self.video_expert, self.action_expert):
            for block in expert.blocks:
                block.cross_attn.falcon_flash_attention = True
        self.view_names = tuple(view_names)
        if not self.view_names or len(set(self.view_names)) != len(self.view_names):
            raise ValueError("view_names must be nonempty and unique")
        self.action_rope_factor = float(action_rope_factor)
        if self.action_rope_factor <= 0:
            raise ValueError("action_rope_factor must be positive")
        # Place embeddings inside mot: existing optimizer/freeze/checkpoint code
        # already operates on model.dit == model.mot.
        self.mot.view_embed = nn.Embedding(len(self.view_names), self.video_expert.hidden_dim).to(
            device=self.device, dtype=self.torch_dtype
        )
        nn.init.zeros_(self.mot.view_embed.weight)
        return self

    def _context(self, sample):
        context, mask = sample.get("context"), sample.get("context_mask")
        if context is None and mask is None:
            prompt = sample["prompt"]
            options = getattr(self, "inference_acceleration", None)
            cacheable = (options is not None and options.cache_prompt
                         and not self.training and not torch.is_grad_enabled()
                         and isinstance(prompt, str))
            cached = getattr(self, "_inference_prompt_cache", None)
            key = (prompt, str(self.device), self.torch_dtype)
            if cacheable and cached is not None and cached[0] == key:
                context, mask = cached[1:]
            else:
                context, mask = self.encode_prompt(prompt)
                if cacheable:
                    self._inference_prompt_cache = (key, context.detach(), mask.detach())
        if context is None or mask is None:
            raise ValueError("Both context and context_mask are required")
        return context.to(self.device, self.torch_dtype), mask.to(self.device, torch.bool)

    @torch.no_grad()
    def _encode_video(self, video):
        """FP32 eager VAE encoding, one sample at a time."""
        # DeepSpeed may cast frozen modules while preparing the whole model.
        if next(self.vae.parameters()).dtype != torch.float32:
            self.vae.float()
        video = video.to(device=self.device, dtype=torch.float32)
        # Keep the enclosing DiT BF16 autocast out of the VAE.
        with torch.autocast(device_type=video.device.type, enabled=False):
            return torch.cat([
                self.vae.model.encode(sample.unsqueeze(0), self.vae.scale).float()
                for sample in video
            ], dim=0)

    def build_inputs(self, sample, tiled=False):
        if tiled:
            raise ValueError("Tiled VAE encoding is not supported by this training variant")
        videos = sample["video"]
        if set(videos) != set(self.view_names):
            raise ValueError(f"Expected configured views: {self.view_names}")
        context, context_mask = self._context(sample)
        latents = {}
        with torch.no_grad():
            for name in self.view_names:
                video = videos[name]
                if video.ndim != 5 or video.shape[1:3] != (3, 13):
                    raise ValueError(f"{name} must have shape [B,3,13,H,W]")
                latents[name] = self._encode_video(video)
        action = sample["action"].to(self.device, torch.float32)
        mask = sample["action_mask"].to(self.device, torch.bool)
        if action.shape[1:] != (24, self.action_expert.action_dim) or mask.shape != action.shape:
            raise ValueError(f"Expected action/action_mask [B,24,{self.action_expert.action_dim}]")
        return latents, action.masked_fill(~mask, 0), mask, context, context_mask

    def configure_inference_acceleration(self, **options) -> None:
        """Configure runtime acceleration after loading weights and calling eval."""
        inference_acceleration.configure(self, options)

    def train(self, mode=True):
        # Prompt embeddings become stale when encoder weights change.
        self._inference_prompt_cache = None
        if mode and getattr(self, "inference_acceleration", None) is not None:
            if self.inference_acceleration.quantize_fp8 or self.inference_acceleration.offload_encoders:
                raise ValueError("FP8/offloaded inference models cannot resume training")
        return super().train(mode)

    def _state_input(self, state, batch):
        if self.state_dim is None:
            if state is not None:
                raise ValueError("state supplied to a model without state_dim")
            return None
        if state is None or state.shape != (batch, self.state_dim):
            raise ValueError(f"Current normalized state must have shape [B,{self.state_dim}]")
        state = state.to(self.device, self.torch_dtype)
        if not torch.isfinite(state).all():
            raise ValueError("Current state must be finite")
        return state

    def _prepare_denoise_conditioning(self, videos, action, context, context_mask, *, packed=False, video_only=False):
        """Project captions and build RoPE/mask metadata once per sampling run."""
        shapes = [tuple(size // patch for size, patch in zip(
            videos[name].shape[2:], self.video_expert.patch_size)) for name in self.view_names]
        lengths = [math.prod(shape) for shape in shapes]
        video_freqs = torch.cat([self.video_expert.get_freqs(*shape) for shape in shapes], dim=0)
        dim = self.action_expert.attn_head_dim
        positions = torch.arange(action.shape[1], device=self.device, dtype=torch.float64) / self.action_rope_factor
        frequencies = 10000 ** (-torch.arange(0, dim, 2, device=self.device, dtype=torch.float64) / dim)
        angles = positions[:, None] * frequencies[None]
        action_freqs = torch.polar(torch.ones_like(angles), angles).unsqueeze(1)
        if self.state_dim is not None:
            # Current state is at t=0; retain the existing action RoPE positions.
            action_freqs = torch.cat((torch.ones_like(action_freqs[:1]), action_freqs), dim=0)
        if packed:
            video_mask = action_mask = falcon_attention.prepare_key_mask(context_mask)
        else:
            video_mask = context_mask[:, None, :].expand(-1, sum(lengths), -1)
            action_mask = context_mask[:, None, :].expand(-1, action.shape[1] + int(self.state_dim is not None), -1)
        return (shapes, lengths, video_freqs, action_freqs,
                self.video_expert.text_embedding(context), video_mask,
                None if video_only else self.action_expert.text_embedding(context), action_mask)

    def _denoise_views(self, videos, action, video_t, action_t, context, context_mask, *,
                       conditioning=None, video_only=False, state=None):
        state = self._state_input(state, action.shape[0])
        if conditioning is None:
            conditioning = self._prepare_denoise_conditioning(videos, action, context, context_mask, packed=True, video_only=video_only)
        (shapes, lengths, video_freqs, action_freqs, video_context,
         video_context_mask, action_context, action_context_mask) = conditioning
        patches = [self.video_expert.patchify(videos[name].to(self.torch_dtype)) for name in self.view_names]
        video_tokens = torch.cat([
            patch.flatten(2).transpose(1, 2).contiguous() + self.mot.view_embed.weight[i].to(patch.dtype)
            for i, patch in enumerate(patches)
        ], dim=1)
        time = self.video_expert.time_embedding(
            sinusoidal_embedding_1d(self.video_expert.freq_dim, video_t.to(self.torch_dtype))
        )
        video_time = time[:, None].expand(-1, sum(lengths), -1)
        # Project once, then broadcast; never run this large MLP for every token.
        sample_mod = self.video_expert.time_projection(time).unflatten(1, (6, self.video_expert.hidden_dim))
        video_mod = sample_mod[:, None].expand(-1, sum(lengths), -1, -1)
        if not video_only:
            token_times = action_t.ndim == 2
            if token_times and action_t.shape != action.shape[:2]:
                raise ValueError("Per-token action timesteps must have shape [B, horizon]")
            action_time = self.action_expert.time_embedding(
                sinusoidal_embedding_1d(self.action_expert.freq_dim, action_t.flatten().to(self.torch_dtype)))
            action_mod = self.action_expert.time_projection(action_time).unflatten(1, (6, self.action_expert.hidden_dim))
            if token_times:
                action_mod = action_mod.unflatten(0, action.shape[:2])
            action_tokens = self.action_expert.action_encoder(action.to(self.torch_dtype))
            if state is not None:
                state_time = self.action_expert.time_embedding(sinusoidal_embedding_1d(
                    self.action_expert.freq_dim,
                    torch.zeros_like(action_t[:, 0] if token_times else action_t).to(self.torch_dtype)))
                state_mod = self.action_expert.time_projection(state_time).unflatten(
                    1, (6, self.action_expert.hidden_dim))
                action_mod = torch.cat((state_mod[:, None],
                                        action_mod if token_times else
                                        action_mod[:, None].expand(-1, action.shape[1], -1, -1)), dim=1)
                action_tokens = torch.cat((self.mot.state_encoder(state[:, None]), action_tokens), dim=1)
        joint_layer = self.mot._forward_joint_layer
        if not self.training and not torch.is_grad_enabled():
            joint_layer = getattr(self, "_inference_joint_layer", joint_layer)
        for index in range(self.mot.num_layers):
            if video_only or index >= self.mot.num_action_layers:
                video_tokens = self.mot._forward_video_layer(
                    self.video_expert.blocks[index], video_tokens, video_freqs,
                    video_mod, video_context, video_context_mask, falcon=True, video_shapes=shapes,
                )
                continue
            video_tokens, action_tokens = joint_layer(
                self.video_expert.blocks[index], self.action_expert.blocks[index],
                video_tokens, action_tokens, video_freqs, action_freqs, video_mod, action_mod,
                video_context, video_context_mask, action_context, action_context_mask,
                None, falcon_bridge=True, video_shapes=shapes,
                falcon_bidirectional=self.bidirectional_bridge,
                falcon_state_tokens=int(state is not None),
            )
        outputs = {}
        for name, tokens, t, shape in zip(
            self.view_names, video_tokens.split(lengths, dim=1), video_time.split(lengths, dim=1), shapes
        ):
            outputs[name] = self.video_expert.post(tokens, t, *shape)
        return outputs, None if video_only else self.action_expert.post(action_tokens[:, int(state is not None):])

    def _prefill_frozen_video_cache(self, videos, video_t, conditioning):
        """Run the action-independent video trajectory once and cache layer K/V."""
        if self.bidirectional_bridge:
            raise ValueError("Frozen video cache is incompatible with bidirectional bridges")
        (shapes, lengths, video_freqs, _action_freqs, video_context,
         video_context_mask, _action_context, _action_context_mask) = conditioning
        patches = [self.video_expert.patchify(videos[name].to(self.torch_dtype)) for name in self.view_names]
        video_tokens = torch.cat([
            patch.flatten(2).transpose(1, 2).contiguous() + self.mot.view_embed.weight[i].to(patch.dtype)
            for i, patch in enumerate(patches)
        ], dim=1)
        time = self.video_expert.time_embedding(
            sinusoidal_embedding_1d(self.video_expert.freq_dim, video_t.to(self.torch_dtype))
        )
        sample_mod = self.video_expert.time_projection(time).unflatten(1, (6, self.video_expert.hidden_dim))
        video_mod = sample_mod[:, None].expand(-1, sum(lengths), -1, -1)
        cache = []
        for index in range(self.mot.num_layers):
            block = self.video_expert.blocks[index]
            (q, k, v, residual, gate_msa, shift_mlp, scale_mlp, gate_mlp, _) = (
                self.mot._build_expert_attention_io(
                    expert=self.video_expert, block=block, x=video_tokens,
                    freqs=video_freqs, t_mod=video_mod,
                )
            )
            mixed = falcon_attention.video_attention(q, k, v, self.mot.num_heads, shapes)
            video_tokens = self.mot._apply_expert_post_block_tensor(
                block=block, residual_x=residual, mixed_attn_out=mixed,
                gate_msa=gate_msa, shift_mlp=shift_mlp, scale_mlp=scale_mlp,
                gate_mlp=gate_mlp, context=video_context,
                context_mask=video_context_mask,
            )
            cache.append((k, v))
        return cache

    def _denoise_action_with_frozen_video_cache(
        self, action, action_t, conditioning, video_cache,
    ):
        """Denoise action while reusing the one-step frozen-video trajectory."""
        (_shapes, _lengths, _video_freqs, action_freqs, _video_context,
         _video_context_mask, action_context, action_context_mask) = conditioning
        action_time = self.action_expert.time_embedding(
            sinusoidal_embedding_1d(self.action_expert.freq_dim, action_t.to(self.torch_dtype))
        )
        action_mod = self.action_expert.time_projection(action_time).unflatten(
            1, (6, self.action_expert.hidden_dim)
        )
        action_tokens = self.action_expert.action_encoder(action.to(self.torch_dtype))
        for index in range(self.mot.num_action_layers):
            block = self.action_expert.blocks[index]
            (q, k, v, residual, gate_msa, shift_mlp, scale_mlp, gate_mlp, _) = (
                self.mot._build_expert_attention_io(
                    expert=self.action_expert, block=block, x=action_tokens,
                    freqs=action_freqs, t_mod=action_mod,
                )
            )
            video_k, video_v = video_cache[index]
            k, v = torch.cat((video_k, k), dim=1), torch.cat((video_v, v), dim=1)
            mixed = falcon_attention.packed_attention(q, k, v, self.mot.num_heads)
            action_tokens = self.mot._apply_expert_post_block_tensor(
                block=block, residual_x=residual, mixed_attn_out=mixed,
                gate_msa=gate_msa, shift_mlp=shift_mlp, scale_mlp=scale_mlp,
                gate_mlp=gate_mlp, context=action_context,
                context_mask=action_context_mask,
            )
        return self.action_expert.post(action_tokens)

    def _drop_wrist_views(self, videos):
        """Joint per-sample wrist dropout after all video noising/augmentation."""
        first = next(iter(videos.values()))
        dropped = torch.zeros(first.shape[0], dtype=torch.bool, device=first.device)
        wrists = ("cam_left_wrist", "cam_right_wrist")
        probability = getattr(self, "wrist_view_dropout_prob", 0.0)
        # The trainer keeps the outer model/encoders in eval mode and trains
        # only DiT. Follow DiT so dropout runs in training, but not validation.
        if self.dit.training and probability > 0 and all(name in videos for name in wrists):
            dropped = torch.rand(first.shape[0], device=first.device) < probability
            videos = dict(videos)
            for name in wrists:
                videos[name] = videos[name].masked_fill(dropped[:, None, None, None, None], 0)
        return videos, dropped

    def training_loss(self, sample, tiled=False):
        condition_latents = {}
        if self.training and self.video_enhance is not None:
            pixels = {name: value.to(self.device, torch.float32) for name, value in sample["video"].items()}
            enhanced, conditions = self.video_enhance(pixels)
            sample = dict(sample, video=enhanced)
            condition_latents = {name: self._encode_video(value) for name, value in conditions.items()}
        videos, action, mask, context, context_mask = self.build_inputs(sample, tiled)
        batch = action.shape[0]
        # Match Falcon's logit-normal sigma=1, video shift=6, action shift=1.
        tv = torch.sigmoid(torch.randn(batch, device=self.device) + math.log(self.train_video_scheduler.shift))
        ta = torch.sigmoid(torch.randn(batch, device=self.device) + math.log(self.train_action_scheduler.shift))
        # Temporarily disabled: retain only shift=6 logit-normal sampling.
        # if self.video_full_noise_prob == 0.0:
        #     full_noise_mask = torch.zeros(batch, device=self.device, dtype=torch.bool)
        # elif self.video_full_noise_prob == 1.0:
        #     full_noise_mask = torch.ones(batch, device=self.device, dtype=torch.bool)
        # else:
        #     full_noise_mask = torch.rand(batch, device=self.device) < self.video_full_noise_prob
        # tv = torch.where(full_noise_mask, torch.ones_like(tv), tv)
        full_noise_mask = torch.zeros(batch, device=self.device, dtype=torch.bool)
        cond_noise = torch.rand(batch, device=self.device) < 0.5
        cond_t = torch.rand(batch, device=self.device) * 0.4 + 0.3
        noisy, targets = {}, {}
        for name, clean in videos.items():
            noise = torch.randn_like(clean)
            sigma = tv[:, None, None, None, None]
            noised = (1 - sigma) * clean + sigma * noise
            condition_sigma = torch.where(cond_noise, cond_t, 0)[:, None, None, None, None]
            condition = condition_latents.get(name, clean[:, :, :1])
            noised[:, :, :1] = (1 - condition_sigma) * condition + condition_sigma * noise[:, :, :1]
            noisy[name], targets[name] = noised, noise - clean
        noisy, wrist_dropped = self._drop_wrist_views(noisy)
        noise_action = torch.randn_like(action).masked_fill(~mask, 0)
        noisy_action = ((1 - ta[:, None, None]) * action + ta[:, None, None] * noise_action).masked_fill(~mask, 0)
        action_loss_mask = mask
        if self.training_rtc:
            noisy_action, ta, action_loss_mask, rtc_lengths = apply_training_rtc(
                action, noisy_action, ta, mask,
                simulated_delay=self.rtc_simulated_delay,
                distribution=self.rtc_delay_distribution, choices=self.rtc_delay_choices,
            )
        predicted_video, predicted_action = self._denoise_views(
            noisy, noisy_action, tv * self.train_video_scheduler.num_train_timesteps,
            ta * self.train_action_scheduler.num_train_timesteps, context, context_mask,
            video_only=self.train_video_only,
            state=sample.get("state"),
        )
        # Falcon zeroes the first-frame errors then averages over ALL video
        # tokens; accumulate all views before dividing (not equal-view weights).
        video_error = action.new_zeros(batch)
        video_elements = action.new_zeros(batch)
        for name in self.view_names:
            error = (predicted_video[name].float() - targets[name]).square()
            error[:, :, :1] = 0
            keep = (~wrist_dropped if name in ("cam_left_wrist", "cam_right_wrist")
                    else torch.ones_like(wrist_dropped))
            error = error.masked_fill(~keep[:, None, None, None, None], 0)
            video_error = video_error + error.flatten(1).sum(1)
            video_elements += keep * error[0].numel()
        video_loss = (video_error / video_elements.clamp_min(1)).mean()
        action_loss = (video_loss.new_zeros(()) if self.train_video_only else
                       masked_action_mse(predicted_action, noise_action - action, action_loss_mask))
        loss = self.loss_lambda_video * video_loss + self.loss_lambda_action * action_loss
        metrics = {
            "wrist_view_dropout_ratio": wrist_dropped.float().mean().detach(),
            "loss_video": video_loss.detach(),
            "loss_action": action_loss.detach(),
            "video_full_noise_ratio": full_noise_mask.float().mean().detach(),
        }
        if not self.train_video_only:
            metrics.update(lightwheel_action_loss_metrics(predicted_action, noise_action - action, action_loss_mask))
        if self.training_rtc:
            metrics["rtc_prefix_length"] = rtc_lengths.float().mean().detach()
            metrics["rtc_prefix_ratio"] = (rtc_lengths.float() / action.shape[1]).mean().detach()
        return loss, metrics

    @torch.no_grad()
    def infer_multiview(self, images, *, prompt=None, context=None, context_mask=None,
                        action_mask, num_inference_steps=30, seed=6198,
                        freeze_future_video_noise=False, state=None):
        """Generate normalized 24x64 actions and video latents from three views.

        images: {view: [B,3,H,W] tensor in [-1,1]}. The same structural action
        mask as training is mandatory. Use dataset.denormalize_action with the
        chunk reference/camera to recover absolute robot commands.
        """
        if num_inference_steps < 1:
            raise ValueError("num_inference_steps must be positive")
        if set(images) != set(self.view_names):
            raise ValueError("All configured views are required")
        context, context_mask = self._context({"prompt": prompt, "context": context, "context_mask": context_mask})
        mask = action_mask.to(self.device, torch.bool)
        if mask.ndim != 3 or mask.shape[1:] != (24, self.action_expert.action_dim):
            raise ValueError(f"action_mask must have shape [B,24,{self.action_expert.action_dim}]")
        state = self._state_input(state, mask.shape[0])
        generator = torch.Generator(device=self.device).manual_seed(seed)
        conditions, videos = {}, {}
        with inference_acceleration.vae_encoding_stage(self):
            for name in self.view_names:
                image = images[name]
                condition = self._encode_video(image.unsqueeze(2))
                conditions[name] = condition
                videos[name] = torch.randn(
                    (mask.shape[0], condition.shape[1], 4, *condition.shape[-2:]),
                    device=self.device, generator=generator,
                )
                videos[name][:, :, :1] = condition
        action = torch.randn(mask.shape, device=self.device, generator=generator).masked_fill(~mask, 0)
        vt, vd = self.infer_video_scheduler.build_inference_schedule(num_inference_steps, self.device, torch.float32)
        at, ad = self.infer_action_scheduler.build_inference_schedule(num_inference_steps, self.device, torch.float32)
        options = getattr(self, "inference_acceleration", inference_acceleration.AccelerationConfig())
        conditioning = None
        if options.cache_conditioning:
            conditioning = self._prepare_denoise_conditioning(videos, action, context, context_mask, packed=True)
        if freeze_future_video_noise and state is None:
            if conditioning is None:
                conditioning = self._prepare_denoise_conditioning(
                    videos, action, context, context_mask, packed=True
                )
            video_cache = self._prefill_frozen_video_cache(
                videos, vt[0].expand(mask.shape[0]), conditioning
            )
            for i in range(num_inference_steps):
                pa = self._denoise_action_with_frozen_video_cache(
                    action, at[i].expand(mask.shape[0]),
                    conditioning, video_cache,
                )
                action = (action + pa.float() * ad[i]).masked_fill(~mask, 0)
            self.last_inference_stats = {
                "real_forwards": num_inference_steps,
                "skipped_forwards": 0,
                "video_forwards": 1,
                "action_forwards": num_inference_steps,
            }
            return {"action": action, "video_latents": videos}
        cache = inference_acceleration.DiTCache(options)
        # Transfer schedules once, not a GPU .item() synchronization every step.
        video_times = vt.cpu().tolist() if options.dit_cache_threshold is not None else [0.] * num_inference_steps
        action_times = at.cpu().tolist() if options.dit_cache_threshold is not None else [0.] * num_inference_steps
        for i in range(num_inference_steps):
            if options.compile_dit:
                torch.compiler.cudagraph_mark_step_begin()

            def predict():
                pv, pa = self._denoise_views(
                    videos, action, vt[0 if freeze_future_video_noise else i].expand(mask.shape[0]), at[i].expand(mask.shape[0]),
                    context, context_mask, conditioning=conditioning, state=state)
                # Invalid action dimensions must not influence cache convergence.
                return pv, pa.masked_fill(~mask, 0)

            pv, pa = cache.step(video_times[i], action_times[i], predict, i,
                                force_forward=i == num_inference_steps - 1)
            for name in self.view_names:
                if not freeze_future_video_noise:
                    videos[name] = videos[name] + pv[name].float() * vd[i]
                videos[name][:, :, :1] = conditions[name]
            action = (action + pa.float() * ad[i]).masked_fill(~mask, 0)
        self.last_inference_stats = {
            "real_forwards": cache.real_forward_count,
            "skipped_forwards": cache.skip_forward_count,
        }
        return {"action": action, "video_latents": videos}

    def infer(self, *args, **kwargs):
        raise ValueError("Use infer_multiview(images=..., action_mask=...) for Falcon-aligned checkpoints")

    infer_joint = infer
    infer_action = infer


def create_dexwam(*, model_dtype=torch.bfloat16, device="cuda",
                          action_rope_factor=8.0, attention_backend="flash_attn",
                          video_full_noise_prob=0.0, view_names=VIEW_NAMES,
                          train_video_only=False, bidirectional_bridge=False, video_enhance=None, state_dim=None,
                          training_rtc=False, rtc_simulated_delay=14,
                          rtc_delay_distribution="uniform", rtc_delay_choices=None, wrist_view_dropout_prob=0.0, **kwargs):
    """Hydra factory using the DexWAM/Wan weight loader."""
    # Saved Falcon configs used to contain this disabled option.
    if kwargs.pop("proprio_dim", None) is not None:
        raise ValueError("Proprio conditioning has been removed; use a model config without proprio_dim")
    # Reuse the existing model config format without a second factory layer.
    video_schedule = kwargs.pop("video_scheduler")
    action_schedule = kwargs.pop("action_scheduler")
    loss = kwargs.pop("loss")
    from omegaconf import OmegaConf
    for name in ("video_dit_config", "action_dit_config"):
        if OmegaConf.is_config(kwargs[name]):
            kwargs[name] = OmegaConf.to_container(kwargs[name], resolve=True)
    return DexWAM.from_wan22_pretrained(
        device=device, torch_dtype=model_dtype,
        video_train_shift=video_schedule["train_shift"],
        video_infer_shift=video_schedule["infer_shift"],
        video_num_train_timesteps=video_schedule["num_train_timesteps"],
        action_train_shift=action_schedule["train_shift"],
        action_infer_shift=action_schedule["infer_shift"],
        action_num_train_timesteps=action_schedule["num_train_timesteps"],
        loss_lambda_video=loss.get("lambda_video", 1.0),
        loss_lambda_action=loss.get("lambda_action", 1.0), **kwargs
    ).configure_alignment(
        action_rope_factor=action_rope_factor, attention_backend=attention_backend,
        video_full_noise_prob=video_full_noise_prob, view_names=view_names,
        train_video_only=train_video_only, bidirectional_bridge=bidirectional_bridge, video_enhance=video_enhance,
        state_dim=state_dim,
        training_rtc=training_rtc, rtc_simulated_delay=rtc_simulated_delay,
        rtc_delay_distribution=rtc_delay_distribution, rtc_delay_choices=rtc_delay_choices,
        wrist_view_dropout_prob=wrist_view_dropout_prob,
    )
