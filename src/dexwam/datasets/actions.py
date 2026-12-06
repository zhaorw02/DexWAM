"""67D action representation and stepwise normalization."""
import json
from pathlib import Path
import torch
from .common import ActionNormalizer, matrix_to_rot6d, rot6d_to_matrix

ACTION_DIM = 67
ACTION_FRAME = "base_link"


VIDEO_STRIDE = 8


ACTION_STRIDE = 4


HORIZON = 24


SPAN = ACTION_STRIDE * HORIZON


CAMERAS = ('head_right', 'hand_left', 'hand_right')


VIEWS = ('cam_high', 'cam_left_wrist', 'cam_right_wrist')


SIZES = ((320, 576), (128, 224), (128, 224))


POSE_AXES = ('x', 'y', 'z', 'r00', 'r10', 'r20', 'r01', 'r11', 'r21')


NAMES = ([f'left_eef_{a}' for a in POSE_AXES]
         + [f'left_hand_{i}' for i in range(20)]
         + [f'right_eef_{a}' for a in POSE_AXES]
         + [f'right_hand_{i}' for i in range(20)]
         + [f'head_eef_{a}' for a in POSE_AXES])


def relative_action(action, reference, *, inverse=False, qpos_repr="relative"):
    """Convert pose deltas in base-link axes, anchored at the current pose."""
    if qpos_repr not in {"absolute", "relative"}:
        raise ValueError("qpos_repr must be absolute or relative")
    out = action.double().clone()
    ref = reference.double()
    while ref.ndim < out.ndim:
        ref = ref.unsqueeze(-2)
    for start, end in ((9, 29), (38, 58)):
        if qpos_repr == "relative":
            out[..., start:end] += ref[..., start:end] * (1 if inverse else -1)
    for start in (0, 29, 58):
        r0 = rot6d_to_matrix(ref[..., start+3:start+9])
        r = rot6d_to_matrix(out[..., start+3:start+9])
        xyz = out[..., start:start+3]
        if inverse:
            xyz = xyz + ref[..., start:start+3]
            r = r @ r0
        else:
            xyz = xyz - ref[..., start:start+3]
            r = r @ r0.transpose(-1, -2)
        out[..., start:start+3] = xyz
        out[..., start+3:start+9] = matrix_to_rot6d(r)
    return out.to(action.dtype)


class StepwiseNormalizer(ActionNormalizer):
    def __init__(self, path, qpos_repr="relative", action_stride=ACTION_STRIDE):
        if qpos_repr not in {"absolute", "relative"}:
            raise ValueError("qpos_repr must be absolute or relative")
        stats = json.loads(Path(path).read_text())
        if stats.get("action_frame") != ACTION_FRAME:
            raise ValueError("Normalization must use base_link axes; recompute with scripts/compute_norm.py")
        if stats.get("qpos_repr", "relative") != qpos_repr:
            raise ValueError("Norm qpos_repr does not match dataset/checkpoint")
        self.qpos_repr = qpos_repr
        if stats['layout'] != NAMES or stats['action_stride'] != action_stride:
            raise ValueError('Normalization layout/stride mismatch')
        self.low = torch.tensor(stats['action_min'], dtype=torch.float32)
        self.high = torch.tensor(stats['action_max'], dtype=torch.float32)
        if self.low.shape != (HORIZON, ACTION_DIM) or self.high.shape != self.low.shape:
            raise ValueError('Expected 24x67 stepwise norm')
        if not torch.isfinite(self.low).all() or not torch.isfinite(self.high).all() or (self.high < self.low).any():
            raise ValueError('Invalid normalization bounds')
        self.mask = self.high-self.low >= 1e-3
        # Preserve relative head xyz/rot6d in both normalization directions.
        self.mask[..., 58:67] = False

    def __call__(self, action, *, inverse=False):
        """Clip normalized training targets, never denormalized commands."""
        result = super().__call__(action, inverse=inverse)
        return result if inverse else result.clamp(-5.0, 5.0)
