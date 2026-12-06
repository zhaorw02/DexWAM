"""Direct loader for robot ``orin_episode_hq_v3`` processed episodes.

Each task directory contains ``episode_*`` directories with a 30 Hz aligned
HDF5 trajectory and three synchronized MP4 files.  Inputs contain precomputed 67D observations and actions:
left wrist pose + left fingers + right wrist pose + right fingers + head pose.
"""

from __future__ import annotations

import bisect
import json
import warnings
from functools import lru_cache
from pathlib import Path

from dexwam.datasets.oss_stream import OssReader, remote_records

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from dexwam.datasets.video import split_episode_roots
from dexwam.datasets.actions import (
    ACTION_DIM,
    CAMERAS,
    HORIZON,
    NAMES,
    SIZES,
    VIDEO_STRIDE,
    VIEWS,
    StepwiseNormalizer,
    relative_action,
)

SOURCE_SCHEMA = "dexwam_eef_v1"
DEFAULT_INCLUDE_EPISODE_RANGES = {}
DEFAULT_PROMPTS = {}


def _episode_number(path: Path) -> int:
    try:
        return int(path.name.removeprefix("episode_"))
    except ValueError as exc:
        raise ValueError(f"Invalid processed episode directory: {path}") from exc


class ProcessedDataset(Dataset):
    """Read aligned command targets directly from processed robot episodes."""

    def __init__(
        self,
        root,
        norm_path=None,
        split=None,
        val_ratio=0.05,
        split_seed=6198,
        prompt_override=None,
        task_names=None,
        qpos_repr="absolute",
        state_norm_path=None,
        range_cache_mb=16,
        include_episode_ranges=None,
        video_stride=VIDEO_STRIDE,
    ):
        for name, value in (("root", root), ("norm_path", norm_path)):
            if value is not None and "TODO" in str(value):
                raise ValueError(f"Set {name} before using the dataset (currently TODO)")
        if state_norm_path is not None:
            raise ValueError(
                "ProcessedDataset intentionally has no state conditioning"
            )
        if qpos_repr not in {"absolute", "relative"}:
            raise ValueError("qpos_repr must be absolute or relative")
        if not isinstance(video_stride, int) or video_stride <= 0 or video_stride % 2:
            raise ValueError("video_stride must be a positive even integer (video/action ratio 2)")
        self.video_stride = video_stride
        self.action_stride = video_stride // 2
        self.span = self.action_stride * HORIZON
        remote = str(root).startswith(("s3://", "oss://"))
        self.oss_reader = OssReader(range_cache_mb)
        self.root = str(root).rstrip("/") if remote else Path(root).expanduser().resolve()
        self.qpos_repr = qpos_repr
        self.prompt_override = prompt_override
        ranges = DEFAULT_INCLUDE_EPISODE_RANGES if include_episode_ranges is None else include_episode_ranges
        self.include_episode_ranges = {}
        for task, pairs in ranges.items():
            clean = []
            for pair in pairs:
                if len(pair) != 2:
                    raise ValueError("Episode inclusions require inclusive [start, end] pairs")
                start, end = pair
                if not isinstance(start, int) or not isinstance(end, int) or start < 0 or end < start:
                    raise ValueError(f"Invalid episode inclusion: {pair}")
                clean.append([start, end])
            if not clean:
                raise ValueError("Episode inclusion ranges must not be empty")
            self.include_episode_ranges[str(task)] = sorted(clean)

        if remote:
            task_roots, all_records = remote_records(self, self.root, task_names, processed=True)
        else:
            task_roots = sorted(
                path
                for path in self.root.iterdir()
                if path.is_dir() and any(path.glob("episode_*"))
            )
            if task_names is not None:
                requested = {str(name) for name in task_names}
                available = {path.name for path in task_roots}
                missing = sorted(requested - available)
                if missing:
                    raise ValueError(
                        f"Unknown processed task directories {missing}; "
                        f"available tasks: {sorted(available)}"
                    )
                task_roots = [path for path in task_roots if path.name in requested]
            if not task_roots:
                raise ValueError(f"No processed task directories under {self.root}")
            # Keep metadata task-scoped so other processed tasks retain their norms.
            self.include_episode_ranges = {
                path.name: self.include_episode_ranges[path.name]
                for path in task_roots if path.name in self.include_episode_ranges
            }
            all_records = []
            for task_root in task_roots:
                for episode_root in sorted((p for p in task_root.glob("episode_*") if p.is_dir() and p.name.removeprefix("episode_").isdigit()), key=_episode_number):
                    episode_index = _episode_number(episode_root)
                    allowed = self.include_episode_ranges.get(task_root.name)
                    if allowed is not None and not any(start <= episode_index <= end for start, end in allowed):
                        continue
                    data_path = episode_root / "data.hdf5"
                    quality_path = episode_root / "quality.json"
                    video_paths = {
                        camera: episode_root / "videos" / f"{camera}.mp4"
                        for camera in CAMERAS
                    }
                    required = [data_path, quality_path, *video_paths.values()]
                    missing = [path for path in required if not path.is_file() or not path.stat().st_size]
                    if missing:
                        warnings.warn(
                            f"Skipping incomplete processed episode {episode_root}: "
                            + ", ".join(str(path) for path in missing)
                        )
                        continue

                    quality = json.loads(quality_path.read_text())
                    if not quality.get("training_ready", False):
                        warnings.warn(f"Skipping episode not marked training_ready: {episode_root}")
                        continue

                    with h5py.File(data_path, "r") as h5:
                        if (
                            h5.attrs.get("schema") != SOURCE_SCHEMA
                            or not bool(h5.attrs.get("complete", False))
                            or int(h5.attrs.get("video_fps", 0)) != 30
                        ):
                            raise ValueError(f"Unexpected processed schema in {data_path}")
                        action_order = json.loads(h5.attrs["action_order"])
                        if action_order != NAMES:
                            raise ValueError(f"Unexpected action order in {data_path}")
                        observations = h5["aligned/observation_eef"]
                        actions = h5["aligned/action_eef"]
                        valid = h5["aligned/valid"][:]
                        length = len(observations)
                        if (
                            observations.shape != (length, ACTION_DIM)
                            or actions.shape != (length, ACTION_DIM)
                            or valid.shape != (length,)
                            or not valid.all()
                            or int(quality.get("video", {}).get("frames", -1)) != length
                        ):
                            raise ValueError(f"Invalid aligned arrays in {data_path}")

                    if length <= self.span:
                        warnings.warn(
                            f"Skipping short processed episode {episode_root}: "
                            f"{length} frames <= required span {self.span}"
                        )
                        continue
                    all_records.append(
                        {
                            "task_root": task_root,
                            "episode_root": episode_root,
                            "episode_index": _episode_number(episode_root),
                            "length": length,
                            "data_path": data_path,
                            "video_paths": video_paths,
                        }
                    )

        selected = set(
            split_episode_roots(
                list(range(len(all_records))), split, val_ratio, split_seed
            )
        )
        self.episodes = [
            record for index, record in enumerate(all_records) if index in selected
        ]
        self.records_by_key = {
            (record["task_root"].name, record["episode_index"]): record
            for record in all_records
        }
        self.cumulative = np.cumsum(
            [record["length"] - self.span for record in self.episodes]
        ).tolist()
        if not self.cumulative:
            raise ValueError("No complete windows in selected processed split")

        self.task_names = [path.name for path in task_roots]
        self.normalizer = (
            StepwiseNormalizer(norm_path, qpos_repr=qpos_repr, action_stride=self.action_stride) if norm_path else None
        )
        if norm_path:
            stats = json.loads(Path(norm_path).read_text())
            if remote:
                expected_indices = {
                    task.name: [r["episode_index"] for r in all_records if r["task_root"] == task]
                    for task in task_roots
                }
                if stats.get("episode_indices_by_task") != expected_indices:
                    raise ValueError("Local norm and OSS manifest episode lists differ")

            if (
                stats.get("source_schema") != SOURCE_SCHEMA
                or stats.get("dataset_names") != self.task_names
                or stats.get("val_ratio") != val_ratio
                or stats.get("split_seed") != split_seed
                or stats.get("include_episode_ranges", {}) != self.include_episode_ranges
            ):
                raise ValueError("Norm was computed for a different dataset or split")

    def __len__(self):
        return self.cumulative[-1]

    @lru_cache(maxsize=8)
    def trajectory(self, task_name, episode_index):
        record = self.records_by_key[(task_name, episode_index)]
        with self.oss_reader.open(record["data_path"]) as source, h5py.File(source, "r") as h5:
            if isinstance(record["data_path"], str) and record["data_path"].startswith(("s3://", "oss://")):
                quality = self.oss_reader.json(record["data_path"].rsplit("/", 1)[0] + "/quality.json")
                if (h5.attrs.get("schema") != SOURCE_SCHEMA
                        or not bool(h5.attrs.get("complete", False))
                        or int(h5.attrs.get("video_fps", 0)) != 30
                        or json.loads(h5.attrs["action_order"]) != NAMES
                        or h5["aligned/observation_eef"].shape != (record["length"], ACTION_DIM)
                        or h5["aligned/action_eef"].shape != (record["length"], ACTION_DIM)
                        or h5["aligned/valid"].shape != (record["length"],)
                        or not h5["aligned/valid"][:].all()
                        or not quality.get("training_ready")
                        or quality.get("video", {}).get("frames") != record["length"]):
                    raise ValueError("Invalid processed OSS episode: " + record["data_path"])
            observation = h5["aligned/observation_eef"][:]
            action = h5["aligned/action_eef"][:]
        if (observation.shape != (record["length"], ACTION_DIM)
                or action.shape != observation.shape
                or not np.isfinite(observation).all() or not np.isfinite(action).all()):
            raise ValueError("Expected finite Nx67 EEF observations and actions")
        state = torch.from_numpy(np.asarray(observation, dtype=np.float32))
        target = torch.from_numpy(np.asarray(action, dtype=np.float32))
        return state, target

    def locate(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        record_index = bisect.bisect_right(self.cumulative, index)
        offset = self.cumulative[record_index - 1] if record_index else 0
        return self.episodes[record_index], index - offset

    def _prompt(self, task_name):
        if self.prompt_override is not None:
            return self.prompt_override
        return DEFAULT_PROMPTS.get(task_name, task_name.replace("_", " "))

    def raw_window(self, index):
        record, start = self.locate(index)
        task_name = record["task_root"].name
        states, actions = self.trajectory(task_name, record["episode_index"])
        target = actions[start + self.action_stride : start + self.span + 1 : self.action_stride]
        if target.shape != (HORIZON, ACTION_DIM):
            raise ValueError(f"Expected {(HORIZON, ACTION_DIM)}, got {tuple(target.shape)}")
        return (
            relative_action(target, states[start], qpos_repr=self.qpos_repr),
            states[start],
            record,
            start,
            self._prompt(task_name),
        )

    def _images(self, record, indices):
        return {
            view: self.oss_reader.video(record["video_paths"][camera], indices, size)
            for camera, view, size in zip(CAMERAS, VIEWS, SIZES)
        }

    def window_at(self, task_name, episode_index, start):
        record = self.records_by_key[(task_name, episode_index)]
        if record not in self.episodes:
            raise ValueError(f"Episode {task_name}/{episode_index} is not in this split")
        states, actions = self.trajectory(task_name, episode_index)
        if start < 0 or start + self.span >= len(states):
            raise IndexError(start)
        target = actions[start + self.action_stride : start + self.span + 1 : self.action_stride]
        images = {
            view: frames[:, 0]
            for view, frames in self._images(record, [start]).items()
        }
        return (
            relative_action(target, states[start], qpos_repr=self.qpos_repr),
            states[start],
            task_name,
            episode_index,
            start,
            self._prompt(task_name),
            images,
            None,
        )

    def __getitem__(self, index):
        action, reference, record, start, prompt = self.raw_window(index)
        if self.normalizer is None:
            raise ValueError("Training requires norm_path")
        video = self._images(
            record, list(range(start, start + self.span + 1, self.video_stride))
        )
        mask = torch.ones_like(action, dtype=torch.bool)
        mask[..., 58:67] = False  # Head pose is not supervised.
        return {
            "video": video,
            "action": self.normalizer(action).masked_fill(~mask, 0),
            "action_mask": mask,
            "prompt": prompt,
            "reference": reference,
            "episode_path": (
                f"{record['task_root'].name}/{record['episode_root'].name}"
            ),
            "start_frame": start,
        }

    def denormalize_action(self, action, reference):
        return relative_action(
            self.normalizer(action, inverse=True),
            reference,
            inverse=True,
            qpos_repr=self.qpos_repr,
        )
