"""Video decoding and episode splitting for robot datasets."""
import io
import math
import random
import torch
from .common import resize_rgb

def read_file(path, *, binary=False):
    """Read local/S3 files; object-store credentials come from the environment."""
    if "://" in path:
        from megfile import smart_open
        with smart_open(path, "rb" if binary else "r") as stream:
            return stream.read()
    with open(path, "rb" if binary else "r") as stream:
        return stream.read()


def _read_video_full(path, indices):
    from decord import VideoReader, cpu
    source = io.BytesIO(read_file(path, binary=True)) if "://" in path else path
    reader = VideoReader(source, ctx=cpu(0), num_threads=4)
    total = len(reader)
    if total == 0:
        raise ValueError(f"Empty video: {path}")
    indices = [int(value) for value in indices]
    invalid = [value for value in indices if value < 0 or value >= total]
    if invalid:
        raise IndexError(
            f"video frame indices for {path!r} out of range: valid range is "
            f"[0, {total - 1}], got {invalid}"
        )
    return reader.get_batch(indices).asnumpy()


def _read_video(path, indices, size):
    """Download the complete MP4, then decode selected frames like ss-falcon."""
    frames = _read_video_full(path, indices)
    return torch.stack([resize_rgb(frame, size) for frame in frames], dim=1)


def split_episode_roots(roots, split=None, val_ratio=0.05, split_seed=6198):
    """Select disjoint episodes using Falcon's seeded validation-index rule."""
    if split is None:
        return roots
    if split not in {"train", "val"} or not 0 < val_ratio < 1:
        raise ValueError("Expected split=train/val and 0 < val_ratio < 1")
    roots = sorted(set(roots))
    if len(roots) < 2:
        raise ValueError("Train/validation splitting requires at least two episodes")
    count = max(1, math.ceil(len(roots) * val_ratio))
    if count >= len(roots):
        raise ValueError("Validation ratio leaves no training episodes")
    indices = set(random.Random(split_seed).sample(range(len(roots)), count))
    return [root for index, root in enumerate(roots)
            if (index in indices) == (split == "val")]
