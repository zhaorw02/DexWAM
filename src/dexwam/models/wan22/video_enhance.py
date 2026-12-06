"""Soma-compatible shared multiview color jitter and condition pixel noise."""
import torch
from torchvision import tv_tensors
from torchvision.transforms import v2


class VideoEnhancePreprocessor(torch.nn.Module):
    def __init__(self, brightness=0.15, contrast=0.15, saturation=0.15, hue=0.0,
                 cond_noise_prob=0.5, cond_noise_range=(0.0, 0.05)):
        super().__init__()
        self.color_jitter = v2.ColorJitter(brightness, contrast, saturation, hue) if any(
            (brightness, contrast, saturation, hue)) else None
        low, high = cond_noise_range
        if not 0 <= cond_noise_prob <= 1 or not 0 <= low <= high <= 1:
            raise ValueError("Condition noise probability and strength must be in [0,1]")
        self.cond_noise_prob = cond_noise_prob
        self.cond_noise_range = (low, high)

    @torch.no_grad()
    def forward(self, videos):
        if not self.training:
            return videos, {}
        names = list(videos)
        batch = videos[names[0]].shape[0]
        result = {name: [] for name in names}
        conditions = {name: [] for name in names}
        any_noise = False
        for i in range(batch):
            clips = [tv_tensors.Video(videos[name][i].permute(1,0,2,3).add(1).mul(0.5)) for name in names]
            device = clips[0].device
            # Use the rank's seeded PyTorch RNG on the same device as the clips.
            with torch.device(device):
                if self.color_jitter is not None:
                    clips = self.color_jitter(clips)
                clips = [clip.mul(2).sub(1).permute(1,0,2,3) for clip in clips]
                noisy = self.cond_noise_prob > 0 and torch.rand(()).item() < self.cond_noise_prob
                any_noise = any_noise or noisy
                low, high = self.cond_noise_range
                strength = torch.rand(()) * (high-low) + low if noisy else 0.0
                for name, clip in zip(names, clips):
                    result[name].append(clip)
                    frame = clip[:, :1]
                    conditions[name].append((1-strength)*frame + strength*torch.randn_like(frame) if noisy else frame)
        result = {name: torch.stack(clips) for name, clips in result.items()}
        return result, ({name: torch.stack(clips) for name, clips in conditions.items()} if any_noise else {})
