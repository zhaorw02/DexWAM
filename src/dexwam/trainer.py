from collections import deque
import json
import os
import re
from math import ceil
from pathlib import Path
from datetime import timedelta
import shutil
import time

import torch
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs, InitProcessGroupKwargs, broadcast_object_list
from omegaconf import DictConfig, OmegaConf
from torch.optim.lr_scheduler import ConstantLR, CosineAnnealingLR
from torch.utils.data import DataLoader

from .utils.fs import ensure_dir
from .utils.ema import ModelEMA
from .models.wan22.attention_fusion import checkpoint_projection_storage
from .utils.logging_config import get_logger
from .utils.pytorch_utils import set_global_seed
from .utils.samplers import ResumableEpochSampler

logger = get_logger(__name__)


def checkpoint_action_norm_path(cfg, *, video_only):
    """Validate configured action normalization before distributed training starts."""
    if video_only:
        return None
    norm_path = OmegaConf.select(cfg, "data.train.norm_path")
    if norm_path and not Path(norm_path).is_file():
        raise FileNotFoundError(f"Action training requires the configured action norm file: {norm_path}")
    return norm_path


class Wan22Trainer:
    def __init__(self, model, train_dataset, *, cfg: DictConfig):
        self.model = model
        self.train_dataset = train_dataset
        self.cfg = cfg
        # Check on every rank before initialization; do not leave other ranks
        # running when rank zero later copies a missing action norm file.
        checkpoint_norm_path = checkpoint_action_norm_path(
            cfg, video_only=bool(getattr(model, "train_video_only", False)))
        checkpoint_state_norm_path = OmegaConf.select(cfg, "data.train.state_norm_path")
        if getattr(model, "state_dim", None) is not None:
            if not checkpoint_state_norm_path or not Path(checkpoint_state_norm_path).is_file():
                raise FileNotFoundError("State-conditioned training requires data.train.state_norm_path")
        self.output_dir = str(cfg.output_dir)
        self.learning_rate = float(cfg.learning_rate)
        self.weight_decay = float(cfg.weight_decay)
        self.batch_size = int(cfg.batch_size)
        self.num_workers = int(cfg.num_workers)
        self.num_epochs = int(cfg.num_epochs)
        max_steps = cfg.max_steps
        self.max_steps = int(max_steps) if max_steps is not None else None
        self.log_every = int(cfg.log_every)
        self.save_every = int(cfg.save_every)
        self.gradient_accumulation_steps = int(cfg.gradient_accumulation_steps)
        self.max_grad_norm = float(cfg.max_grad_norm)
        self.seed = int(cfg.seed)

        self.resume = cfg.resume
        self.mixed_precision = str(cfg.mixed_precision).strip().lower()
        if self.mixed_precision not in {"no", "fp16", "bf16"}:
            raise ValueError(
                f"Unsupported mixed_precision: {cfg.mixed_precision}. "
                "Expected one of: ['no', 'fp16', 'bf16']."
            )
        self.wandb_enabled = bool(cfg.wandb.enabled)

        self.accelerator = Accelerator(
            gradient_accumulation_steps=self.gradient_accumulation_steps,
            mixed_precision=self.mixed_precision,
            step_scheduler_with_optimizer=False,
            kwargs_handlers=[
                InitProcessGroupKwargs(timeout=timedelta(hours=1)),
                DistributedDataParallelKwargs(
                    find_unused_parameters=False,
                    gradient_as_bucket_view=True,
                    broadcast_buffers=False,
                ),
            ],
        )

        logger.info(
            "Accelerate training: distributed_type=%s zero_stage=%s world_size=%d process_index=%d cfg_mixed_precision=%s accelerator_mixed_precision=%s grad_accum=%d grad_clip=%.4f",
            self.accelerator.distributed_type,
            (self.accelerator.state.deepspeed_plugin.deepspeed_config.get("zero_optimization", {}).get("stage", "unknown")
             if self.accelerator.state.deepspeed_plugin is not None else "disabled"),
            self.accelerator.num_processes,
            self.accelerator.process_index,
            self.mixed_precision,
            self.accelerator.mixed_precision,
            self.gradient_accumulation_steps,
            self.max_grad_norm,
        )
        logger.info("using accelerator.device=%s", self.accelerator.device)
        if self.accelerator.is_main_process:
            state_dim = getattr(model, "state_dim", None)
            logger.info(
                "State conditioning: enabled=%s, use_state=%s, state_dim=%s, state_norm_path=%s",
                state_dim is not None, OmegaConf.select(cfg, "use_state"),
                state_dim, checkpoint_state_norm_path,
            )
        worker_init_fn = set_global_seed(self.seed, get_worker_init_fn=True)
        self._assert_dataset_length_consistent(self.train_dataset, "train_dataset")

        # Freeze non-trainable modules before optimizer/deepspeed initialization.
        # This keeps DiT as trainable when ZeRO builds optimizer state.
        self._apply_dit_only_train_mode(self.model)
        self._prepare_fp32_trainable_weights(self.model)
        trainable_params = list(self.model.dit.parameters())
        self.optimizer = torch.optim.AdamW(
            trainable_params,
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
            betas=(0.9, 0.95),
            fused=self.accelerator.device.type == "cuda",
        )

        self.train_loader = self._build_loader(self.train_dataset, worker_init_fn=worker_init_fn)
        total_train_steps = self._estimate_total_train_steps()
        self.max_steps = total_train_steps
        self.scheduler = self._build_scheduler(
            scheduler_type=cfg.lr_scheduler_type,
            total_train_steps=total_train_steps,
        )
        self._configured_scheduler_state = self.scheduler.state_dict()
        self.global_step = 0
        self.epoch = 0
        self.batch_in_epoch = 0

        self.checkpoint_root = os.path.join(self.output_dir, "checkpoints")
        self.weights_dir = os.path.join(self.checkpoint_root, "weights")
        self.state_dir = os.path.join(self.checkpoint_root, "state")

        ensure_dir(self.output_dir)
        ensure_dir(self.checkpoint_root)
        ensure_dir(self.weights_dir)
        ensure_dir(self.state_dir)

        if bool(getattr(self.model, "compile_training_denoise", False)):
            logger.info("Compiling training denoise forward/backward before DeepSpeed initialization.")
            compile_start = time.perf_counter()
            warmup_loader = DataLoader(
                self.train_dataset,
                batch_size=self.batch_size,
                shuffle=False,
                sampler=self.train_sampler,
                num_workers=0,
            )
            warmup_sample = next(iter(warmup_loader))
            with self.accelerator.autocast():
                warmup_loss, _ = self.model.training_loss(warmup_sample)
            warmup_loss.backward()
            self.optimizer.zero_grad(set_to_none=True)
            if torch.cuda.is_available():
                torch.cuda.synchronize(self.accelerator.device)
            logger.info(
                "Finished training denoise compile warmup in %.2f seconds.",
                time.perf_counter() - compile_start,
            )
            set_global_seed(self.seed)

        self.model, self.optimizer, self.train_loader, self.scheduler = self.accelerator.prepare(
            self.model, self.optimizer, self.train_loader, self.scheduler
        )
        self.optimizer.zero_grad(set_to_none=True)
        self.wandb_run = None
        self._init_wandb()
        self._resume_or_load_checkpoint()
        self._initialize_ema()

        self._last_saved_checkpoint = None
        if self.accelerator.is_main_process:
            for source, name in ((checkpoint_norm_path, "action_norm.json"),
                                 (checkpoint_state_norm_path, "state_norm.json")):
                if source:
                    destination = Path(self.output_dir) / name
                    if Path(source).resolve() != destination.resolve():
                        shutil.copyfile(source, destination)
        logger.info("Train dataset size: %d", len(self.train_dataset))

    def _init_wandb(self):
        if not self.wandb_enabled or not self.accelerator.is_main_process:
            return
        try:
            import wandb
        except ImportError as e:
            raise ImportError(
                "wandb logging is enabled in config (`wandb.enabled=true`) but wandb is not installed."
            ) from e

        self.wandb_run = wandb.init(
            entity=self.cfg.wandb.workspace,
            project=self.cfg.wandb.project,
            name=self.cfg.wandb.name,
            group=None if self.cfg.wandb.group in (None, "null", "") else str(self.cfg.wandb.group),
            mode=self.cfg.wandb.mode,
            dir=self.output_dir,
        )
        logger.info(
            "Initialized wandb run: workspace=%s project=%s name=%s",
            self.cfg.wandb.workspace,
            self.cfg.wandb.project,
            self.cfg.wandb.name,
        )

    def _wandb_log(self, payload: dict):
        if self.wandb_run is None:
            return
        self.wandb_run.log(payload, step=self.global_step)

    def _finish_wandb(self):
        if self.wandb_run is None:
            return
        self.wandb_run.finish()
        self.wandb_run = None

    def _build_loader(self, dataset, worker_init_fn=None):
        in_order = bool(self.cfg.get("dataloader_in_order", True))
        if self.num_workers and not in_order:
            if self.resume and Path(str(self.resume)).is_dir():
                raise ValueError("Unordered loading cannot resume exact dataset progress; resume weights only or set dataloader_in_order=true")
            logger.warning("Training loader consumes ready batches out of order; sampling weights are unchanged, but exact data-order replay is unavailable.")
        self.train_sampler = ResumableEpochSampler(
            dataset=dataset,
            seed=self.seed,
            batch_size=self.batch_size,
            num_processes=self.accelerator.num_processes,
        )
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            sampler=self.train_sampler,
            num_workers=self.num_workers,
            pin_memory=torch.cuda.is_available(),
            worker_init_fn=worker_init_fn,
            in_order=in_order,
            **({"prefetch_factor": int(self.cfg.get("prefetch_factor", 2))} if self.num_workers else {}),
        )

    def _assert_dataset_length_consistent(self, dataset, dataset_name: str):
        if not hasattr(dataset, "__len__"):
            raise TypeError(f"`{dataset_name}` must implement __len__ for rank consistency checks.")

        local_length = len(dataset)
        gathered_lengths = self.accelerator.gather(
            torch.tensor([local_length], device=self.accelerator.device, dtype=torch.int64)
        ).reshape(-1)
        if torch.all(gathered_lengths == gathered_lengths[0]):
            return

        if self.accelerator.is_main_process:
            print(f"[dataset-check] {dataset_name} length mismatch across ranks after initialization:")
            for rank, rank_length in enumerate(gathered_lengths.cpu().tolist()):
                print(f"rank {rank}: {rank_length}")
        self.accelerator.wait_for_everyone()
        raise RuntimeError(
            f"{dataset_name} length mismatch across ranks: {gathered_lengths.cpu().tolist()}"
        )

    def _estimate_total_train_steps(self) -> int:
        if self.max_steps is not None:
            return max(int(self.max_steps), 1)

        if not hasattr(self.train_dataset, "__len__"):
            raise TypeError("`train_dataset` must implement __len__ when `max_steps` is None.")

        num_processes = max(int(self.accelerator.num_processes), 1)
        global_batch_size = max(self.batch_size * num_processes, 1)
        micro_steps_per_epoch = max(ceil(len(self.train_dataset) / global_batch_size), 1)
        opt_steps_per_epoch = max(
            ceil(micro_steps_per_epoch / self.gradient_accumulation_steps),
            1,
        )
        return max(opt_steps_per_epoch * self.num_epochs, 1)

    def _build_scheduler(self, scheduler_type, total_train_steps: int):
        scheduler_type = str(scheduler_type).strip().lower()
        total_train_steps = max(int(total_train_steps), 1)
        if scheduler_type == "cosine":
            min_lr_factor = 0.01
            cfg = getattr(self, "cfg", None)
            if cfg is not None:
                min_lr_factor = float(cfg.get("min_lr_factor", min_lr_factor))
            if not 0.0 <= min_lr_factor <= 1.0:
                raise ValueError(f"min_lr_factor must be in [0, 1], got {min_lr_factor}")
            main_scheduler = CosineAnnealingLR(
                self.optimizer,
                T_max=total_train_steps,
                eta_min=self.learning_rate * min_lr_factor,
            )
        elif scheduler_type == "constant":
            main_scheduler = ConstantLR(self.optimizer, factor=1.0, total_iters=total_train_steps)
        else:
            raise ValueError(
                f"Unsupported lr_scheduler_type: {scheduler_type}. "
                "Expected one of: ['cosine', 'constant']."
            )

        return main_scheduler

    def _gather_train_metrics(self, loss, loss_dict, grad_norm):
        """Reduce all scalars together, with one collective and one CPU sync."""
        keys = sorted(loss_dict)
        values = [loss.detach(), *(loss_dict[key] for key in keys), grad_norm]
        packed = torch.stack([
            torch.as_tensor(value, device=loss.device, dtype=torch.float32).detach().reshape(())
            for value in values
        ]).unsqueeze(0)
        averaged = self.accelerator.gather(packed).mean(dim=0).cpu().tolist()
        return averaged[0], dict(zip(keys, averaged[1:-1])), averaged[-1]

    def _estimate_eta(self):
        if self._recent_step_seconds:
            steps_per_sec = len(self._recent_step_seconds) / max(sum(self._recent_step_seconds), 1e-6)
        else:
            elapsed = max(time.perf_counter() - self.run_start_time, 1e-6)
            done_steps = max(self.global_step - self.run_start_step, 1)
            steps_per_sec = done_steps / elapsed
        remaining_steps = max(self.max_steps - self.global_step, 0)
        eta_seconds = int(remaining_steps / max(steps_per_sec, 1e-9))
        eta_h, eta_rem = divmod(eta_seconds, 3600)
        eta_m, eta_s = divmod(eta_rem, 60)
        return f"{eta_h:02d}:{eta_m:02d}:{eta_s:02d}", steps_per_sec

    def _resume_or_load_checkpoint(self):
        resume = self.resume
        if not resume:
            checkpoint = self.cfg.get("init_checkpoint")
            if checkpoint:
                if self.cfg.get("init_video_checkpoint"):
                    raise ValueError("Choose init_checkpoint or init_video_checkpoint, not both")
                self.accelerator.unwrap_model(self.model).load_pretrained_checkpoint(
                    str(checkpoint), self.cfg.get("init_checkpoint_view_names"))
                logger.info("Training start | mode=pretrained_init checkpoint=%s step=%d "
                            "optimizer_restored=false scheduler_restored=false ema_restored=false",
                            checkpoint, self.global_step)
                return
            video_checkpoint = self.cfg.get("init_video_checkpoint")
            if video_checkpoint:
                self.accelerator.unwrap_model(self.model).load_video_checkpoint(
                    str(video_checkpoint))
                logger.info("Training start | mode=video_init checkpoint=%s step=%d "
                            "optimizer_restored=false scheduler_restored=false",
                            video_checkpoint, self.global_step)
                return
            if self.accelerator.is_main_process:
                logger.info("Training start | resume=false mode=fresh checkpoint=None")
            return
        resume_path = Path(str(resume))
        if resume_path.is_dir():
            logger.info("Resuming full training state from directory: %s", resume)
            self.load_training_state(str(resume_path))
            if self.accelerator.is_main_process:
                logger.info("Training start | resume=true mode=full_state checkpoint=%s step=%d",
                            resume_path, self.global_step)
            return
        if not resume_path.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume}")
        logger.info("Loading weight checkpoint only: %s", resume)
        self.accelerator.unwrap_model(self.model).load_checkpoint(str(resume_path), optimizer=None)
        if self.accelerator.is_main_process:
            logger.info("Training start | resume=true mode=weights_only checkpoint=%s step=%d optimizer_restored=false scheduler_restored=false",
                        resume_path, self.global_step)
        logger.warning("Loaded .pt weights only; optimizer/scheduler/step were not restored.")

    def _initialize_ema(self):
        self.ema = None
        options = self.cfg.get("ema", {})
        if not options.get("enabled", False):
            return
        # EMA tensor ownership requires the underlying model parameters to be replicated.
        distributed = str(self.accelerator.distributed_type).split(".")[-1]
        plugin = self.accelerator.state.deepspeed_plugin
        zero_stage = int(plugin.deepspeed_config.get("zero_optimization", {}).get("stage", 0)) if plugin else 0
        if distributed not in {"NO", "MULTI_CPU", "MULTI_GPU", "DEEPSPEED"} or zero_stage >= 3:
            raise ValueError("EMA supports replicated training and DeepSpeed ZeRO 0/1/2, not sharded parameters")
        error = [None]
        if options.get("sharded", False) or self.accelerator.is_main_process:
            try:
                model = self.accelerator.unwrap_model(self.model)
                device = options.get("device", "cpu")
                if device == "model":
                    device = self.accelerator.device
                self.ema = ModelEMA(model, decay=float(options.get("decay", 0.9999)),
                                    warmup=options.get("warmup", True), device=device,
                                    sharded=options.get("sharded", False), power=options.get("power"))
                if self.resume:
                    path = Path(str(self.resume))
                    if path.is_dir():
                        ema_path = path / "ema.pt"
                        state = torch.load(ema_path, map_location="cpu", weights_only=True, mmap=True) if ema_path.is_file() else None
                    else:
                        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True).get("ema")
                    if state is not None:
                        self.ema.load_state_dict(state)
                    else:
                        logger.warning("Resume checkpoint has no EMA; starting EMA from the loaded model weights.")
                logger.info("EMA enabled: device=%s shards=%d rank=%d decay=%s power=%s updates=%d",
                            device, self.ema.world_size, self.ema.rank, self.ema.decay,
                            self.ema.power, self.ema.num_updates)
            except Exception as exc:
                error[0] = f"{type(exc).__name__}: {exc}"
        if options.get("sharded", False) and torch.distributed.is_initialized():
            errors = [None] * torch.distributed.get_world_size()
            torch.distributed.all_gather_object(errors, error[0])
            error[0] = next((message for message in errors if message is not None), None)
        else:
            broadcast_object_list(error, from_process=0)
        if error[0] is not None:
            raise RuntimeError("Cannot initialize EMA: " + error[0])

    def _step_scheduler_and_ema(self):
        # Called only at gradient-accumulation boundaries. AMP overflow must not
        # advance either the scheduler or the EMA history.
        if self.accelerator.optimizer_step_was_skipped:
            return
        self.scheduler.step()
        if self.ema is not None:
            self.ema.update(self.accelerator.unwrap_model(self.model))

    def _set_dit_only_train_mode(self):
        # Match DiffSynth's freeze_except("dit"): only DiT stays trainable/in-train-mode.
        logger.info("Setting DiT to train mode and freezing other model components.")
        model = self.accelerator.unwrap_model(self.model)
        self._apply_dit_only_train_mode(model)

    @staticmethod
    def _prepare_fp32_trainable_weights(model):
        """Keep optimizer parameters/gradients in FP32; autocast handles compute."""
        model.dit.float()
        logger.info("Trainable weights and AdamW moments use FP32; forward uses autocast.")

    @staticmethod
    def _apply_dit_only_train_mode(model):
        model.eval()
        model.requires_grad_(False)
        model.dit.train()
        model.dit.requires_grad_(True)
        if getattr(model, "train_video_only", False):
            model.action_expert.eval()
            model.action_expert.requires_grad_(False)


    def _save_weights_checkpoint(self, step_tag: str, ema_state=None):
        model = self.accelerator.unwrap_model(self.model)
        ckpt_path = os.path.join(self.weights_dir, f"{step_tag}.pt")
        temporary = ckpt_path + ".tmp"
        ema = getattr(self, "ema", None)
        extra = {"ema": ema_state if ema_state is not None else ema.state_dict()} if ema is not None else {}
        model.save_checkpoint(temporary, optimizer=None, step=self.global_step, **extra)
        os.replace(temporary, ckpt_path)
        return ckpt_path

    def _save_trainer_state(self, state_path: str, *, save_training_state=True, ema_state=None):
        ema = getattr(self, "ema", None)
        if ema is not None and save_training_state:
            ema_path = os.path.join(state_path, "ema.pt")
            torch.save(ema_state if ema_state is not None else ema.state_dict(), ema_path + ".tmp")
            os.replace(ema_path + ".tmp", ema_path)
        state_file = os.path.join(state_path, "trainer_state.json")
        payload = {
            "global_step": int(self.global_step),
            "epoch": int(self.epoch),
            "batch_in_epoch": int(self.batch_in_epoch),
            "weights_only": not save_training_state,
        }
        with open(state_file, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=True, indent=2)


    def save_checkpoint(self):
        if self._last_saved_checkpoint is not None:
            step, paths = self._last_saved_checkpoint
            if step == self.global_step:
                return paths
        step_tag = f"step_{self.global_step:06d}"

        self.accelerator.wait_for_everyone()
        ema = getattr(self, "ema", None)
        ema_state = ema.gather_state_dict() if ema is not None else None
        ckpt_path = None
        if self.accelerator.is_main_process:
            ckpt_path = self._save_weights_checkpoint(step_tag=step_tag, ema_state=ema_state)
        self.accelerator.wait_for_everyone()

        state_path = os.path.join(self.state_dir, step_tag)
        ensure_dir(state_path)
        save_training_state = self.cfg.get("checkpoint", {}).get("save_training_state", True)
        if save_training_state:
            with checkpoint_projection_storage(self.accelerator.unwrap_model(self.model)):
                self.accelerator.save_state(output_dir=state_path)
        if self.accelerator.is_main_process:
            self._save_trainer_state(state_path, save_training_state=save_training_state, ema_state=ema_state)
        self.accelerator.wait_for_everyone()

        result = {"weights_path": ckpt_path, "state_path": state_path}
        self._last_saved_checkpoint = (self.global_step, result)
        return result

    def _restore_optimizer_precision_and_lr(self):
        """Resume old states using FP32 moments and the selected constant LR."""
        for group in self.optimizer.param_groups:
            # Old optimizer checkpoints also restore their non-fused flags.
            group["fused"] = all(p.is_cuda for p in group["params"])
            if group["fused"]:
                group["foreach"] = None
            for parameter in group["params"]:
                if parameter.dtype != torch.float32:
                    raise RuntimeError("Training resume requires FP32 optimizer parameters")
                state = self.optimizer.state.get(parameter, {})
                for name in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                    if name in state:
                        state[name] = state[name].float()
        if str(self.cfg.lr_scheduler_type).strip().lower() == "constant":
            self.scheduler.load_state_dict(self._configured_scheduler_state)
            for group in self.optimizer.param_groups:
                group["lr"] = self.learning_rate
                group["initial_lr"] = self.learning_rate
            logger.info("Resumed with constant learning rate %.6g", self.learning_rate)

    def load_training_state(self, state_dir: str):
        metadata = Path(state_dir) / "trainer_state.json"
        if metadata.is_file() and json.loads(metadata.read_text()).get("weights_only", False):
            raise ValueError("This checkpoint saved weights only. Set resume to its weights .pt file "
                             "to start from EMA; optimizer and training progress cannot be restored.")
        with checkpoint_projection_storage(self.accelerator.unwrap_model(self.model)):
            self.accelerator.load_state(input_dir=state_dir)
        self._restore_optimizer_precision_and_lr()
        state_file = Path(state_dir) / "trainer_state.json"
        if state_file.exists():
            with open(state_file, "r", encoding="utf-8") as f:
                payload = json.load(f)
            self.global_step = int(payload["global_step"])

            if "epoch" in payload and "batch_in_epoch" in payload:
                self.epoch = int(payload["epoch"])
                self.batch_in_epoch = int(payload["batch_in_epoch"])
                self.train_sampler.set_epoch_offset(self.epoch)
                self.train_sampler.set_resume_batch_offset(self.batch_in_epoch)
                logger.info(
                    "Restored dataloader progress: epoch=%d batch_in_epoch=%d sample_offset=%d",
                    self.epoch,
                    self.batch_in_epoch,
                    self.batch_in_epoch * self.batch_size * self.accelerator.num_processes,
                )
            else:
                self.epoch = 0
                self.batch_in_epoch = 0
                self.train_sampler.clear_resume_batch_offset()
                logger.warning(
                    "State file does not contain `epoch`/`batch_in_epoch`; "
                    "optimizer/scheduler were restored, but dataloader progress resume is skipped."
                )
            self.accelerator.wait_for_everyone()
            return

        match = re.search(r"step[_-](\d+)$", str(state_dir).rstrip("/"))
        if match:
            self.global_step = int(match.group(1))
        else:
            self.global_step = 0
        self.epoch = 0
        self.batch_in_epoch = 0
        self.train_sampler.clear_resume_batch_offset()
        self.accelerator.wait_for_everyone()
        logger.info("Loaded accelerate training state from %s at step=%d", state_dir, self.global_step)
        logger.warning(
            "State file `%s` is missing; dataloader progress resume is skipped.",
            state_file,
        )

    def train(self):
        self._set_dit_only_train_mode()

        unwrapped_model = self.accelerator.unwrap_model(self.model)

        if self.max_steps is None:
            raise ValueError("`max_steps` must be set before entering the while-step training loop.")

        logger.info("Starting training with max_steps=%d.", self.max_steps)
        data_iter = iter(self.train_loader)
        self.run_start_step = self.global_step
        self.run_start_time = time.perf_counter()
        self._recent_step_seconds = deque(maxlen=100)
        step_started = None

        while self.global_step < self.max_steps:
            if step_started is None:
                step_started = time.perf_counter()
            try:
                sample = next(data_iter)
                self.batch_in_epoch += 1
            except StopIteration:
                self.epoch += 1
                self.batch_in_epoch = 0
                self.train_sampler.clear_resume_batch_offset()
                data_iter = iter(self.train_loader)
                continue

            with self.accelerator.accumulate(self.model):
                # Enter the distributed wrapper's forward so DDP can prepare
                # gradient reduction and track unused parameters correctly.
                with self.accelerator.autocast():
                    loss, loss_dict = self.model(sample)
                self.accelerator.backward(loss)

                if self.accelerator.sync_gradients:
                    grad_norm = self.accelerator.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                    self.optimizer.step()
                    self._step_scheduler_and_ema()
                    self.optimizer.zero_grad(set_to_none=True)
                    self.global_step += 1
                    global_loss, global_loss_metrics, global_grad_norm = self._gather_train_metrics(
                        loss, loss_dict, grad_norm
                    )
                    # Includes data, compute and communication; skip startup/JIT.
                    if self.global_step - self.run_start_step > 5:
                        self._recent_step_seconds.append(time.perf_counter() - step_started)
                    step_started = None

                    current_lr = float(self.optimizer.param_groups[0]["lr"])

                    if self.log_every > 0 and self.global_step % self.log_every == 0 and self.accelerator.is_main_process:
                        eta_str, steps_per_sec = self._estimate_eta()
                        description = "[train] epoch=%d step=%d/%d loss=%.4f " % (
                            self.epoch,
                            self.global_step,
                            self.max_steps,
                            global_loss,
                        )
                        if global_loss_metrics:
                            detail_str = " ".join([f"{k}={v:.4f}" for k, v in sorted(global_loss_metrics.items())])
                            description += detail_str + " "
                        description += "lr=%.2e speed=%.2f step/s, %.2f samples/s eta=%s" % (
                            current_lr,
                            steps_per_sec,
                            steps_per_sec * self.batch_size * self.accelerator.num_processes,
                            eta_str,
                        )
                        logger.info(description)

                        wandb_payload = {
                            "train/loss": global_loss,
                            "train/grad_norm": global_grad_norm,
                            "train/lr": current_lr,
                            "performance/steps_per_sec": steps_per_sec,
                            "performance/samples_per_sec": steps_per_sec * self.batch_size * self.accelerator.num_processes,
                        }
                        for key, value in global_loss_metrics.items():
                            wandb_payload[f"train/{key}"] = value
                        self._wandb_log(wandb_payload)

                    if self.save_every > 0 and self.global_step % self.save_every == 0:
                        ckpt_info = self.save_checkpoint()
                        if self.accelerator.is_main_process:
                            logger.info(
                                "[ckpt] step=%d weights=%s state=%s",
                                self.global_step,
                                ckpt_info["weights_path"],
                                ckpt_info["state_path"],
                            )

                    if self.global_step >= self.max_steps:
                        ckpt_info = self.save_checkpoint()
                        if self.accelerator.is_main_process:
                            logger.info(
                                "[done] max_steps reached step=%d weights=%s state=%s",
                                self.global_step,
                                ckpt_info["weights_path"],
                                ckpt_info["state_path"],
                            )
                        return

        ckpt_info = self.save_checkpoint()
        if self.accelerator.is_main_process:
            logger.info(
                "[done] training finished step=%d weights=%s state=%s",
                self.global_step,
                ckpt_info["weights_path"],
                ckpt_info["state_path"],
            )
