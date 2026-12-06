"""Compute stepwise action quantiles for processed robot HDF5 tasks."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch

from dexwam.datasets.actions import (
    ACTION_DIM,
    ACTION_FRAME,
    HORIZON,
    NAMES,
    relative_action,
)
from dexwam.datasets.processed import (
    SOURCE_SCHEMA,
    ProcessedDataset,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--task",
        action="append",
        dest="task_names",
        help="Only include this task directory. Repeat to include multiple tasks.",
    )
    parser.add_argument(
        "--qpos-repr", choices=["absolute", "relative"], default="absolute"
    )
    parser.add_argument("--val-ratio", type=float, default=0.0)
    parser.add_argument("--split-seed", type=int, default=6198)
    parser.add_argument("--video-stride", type=int, default=4)
    args = parser.parse_args()
    for name in ("root", "output"):
        if "TODO" in getattr(args, name):
            parser.error(f"Set --{name.replace('_', '-')} (currently TODO)")
    torch.set_num_threads(2)
    dataset = ProcessedDataset(
        args.root,
        video_stride=args.video_stride,
        split=None if args.val_ratio == 0 else "train",
        val_ratio=args.val_ratio,
        split_seed=args.split_seed,
        task_names=args.task_names,
        qpos_repr=args.qpos_repr,
    )

    trajectories = []
    for index, record in enumerate(dataset.episodes, start=1):
        task_name = record["task_root"].name
        state, action = dataset.trajectory(task_name, record["episode_index"])
        trajectories.append((state, action))
        print(
            f"loaded={index}/{len(dataset.episodes)} "
            f"episode={task_name}/{record['episode_root'].name}",
            flush=True,
        )

    low, high = [], []
    for step in range(1, HORIZON + 1):
        delta = step * dataset.action_stride
        values = np.concatenate(
            [
                relative_action(
                    action[delta : len(action) - dataset.span + delta],
                    state[: len(state) - dataset.span],
                    qpos_repr=args.qpos_repr,
                ).numpy()
                for state, action in trajectories
            ]
        )
        if values.shape[1] != ACTION_DIM:
            raise AssertionError(values.shape)
        quantiles = np.quantile(values, [0.01, 0.99], axis=0)
        low.append(quantiles[0].tolist())
        high.append(quantiles[1].tolist())
        print(f"step={step}/{HORIZON} windows={len(values)}", flush=True)

    roots = [
        str((Path(args.root) / name).resolve())
        for name in dataset.task_names
    ]
    result = {
        "source_schema": SOURCE_SCHEMA,
        "action_frame": ACTION_FRAME,
        "action_source": "aligned/action_eef",
        "reference_source": "aligned/observation_eef",
        "qpos_repr": args.qpos_repr,
        "layout": NAMES,
        "action_stride": dataset.action_stride,
        "video_stride": dataset.video_stride,
        "video_action_ratio": 2,
        "span": dataset.span,
        "horizon": HORIZON,
        "quantiles": [0.01, 0.99],
        "root": str(Path(args.root).resolve()),
        "dataset_roots": roots,
        "dataset_names": dataset.task_names,
        "include_episode_ranges": dataset.include_episode_ranges,
        "episode_indices_by_task": {
            task: [r["episode_index"] for r in dataset.episodes
                   if r["task_root"].name == task]
            for task in dataset.task_names
        },
        "split": "all" if args.val_ratio == 0 else "train",
        "val_ratio": args.val_ratio,
        "split_seed": args.split_seed,
        "episodes": len(dataset.episodes),
        "windows": len(dataset),
        "action_min": low,
        "action_max": high,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2))
    print(
        f"Saved {output}: train episodes={len(dataset.episodes)}, "
        f"windows={len(dataset)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
