#!/usr/bin/env python3
"""Reward-dependent GLASS regression for a PDD checkerboard model.

This script is a standalone, command-line version of the uploaded
``pdd_checkerboard.ipynb``.  It keeps the original three-stage structure:

1. Train a continuous-time CondOT flow-matching teacher.
2. Distill the teacher into a PDD student with one velocity head per time step.
3. Reward-align the PDD student with the GLASS regression target discussed in
   the conversation.

The alignment stage is the important new part.  For each generated endpoint
``x_1`` it performs the following operations:

    reward r(x_1)
        -> group-relative score q in [0, 1]
        -> reward-dependent outer signal time s = s(q)
        -> independent noising:
               x_t       = t * x_1 + (1 - t) * eps_t
               bar_x_s   = s * x_1 + (1 - s) * eps_s
        -> exact two-observation GLASS denoiser from the frozen FM teacher
        -> GLASS velocity target at (x_t, t)
        -> squared-error regression of the current PDD head.

The two noises eps_t and eps_s are independent, as requested.

Time convention used here
-------------------------
The checkerboard notebook uses the linear/CondOT path

    x_a = a * x_1 + (1 - a) * epsilon.

Consequently:

* a = 0 is pure noise;
* a = 1 is the clean endpoint;
* lower outer time s means *more injected noise*;
* higher outer time s means *more information about x_1*.

The most recent instruction said "higher reward -> more re-noising", while the
previous discussion used "high reward -> preserve the endpoint".  Both are
implemented explicitly:

* ``--renoise-direction high_reward_low_s``
      higher reward -> lower s -> more injected noise;
* ``--renoise-direction high_reward_high_s``
      higher reward -> higher s -> less injected noise.

The default is ``high_reward_high_s`` because that is the reward-improving
endpoint-gating direction established in the preceding discussion.  The literal
"higher reward -> more injected noise" variant remains available as
``high_reward_low_s``, and sweep mode compares both from the same frozen PDD
checkpoint.

Examples
--------
Fast end-to-end run:

    python glass_rl_pdd_checkerboard.py --preset quick --stage all

Only redo alignment with a power schedule and larger groups:

    python glass_rl_pdd_checkerboard.py --preset quick --stage align \
        --renoise-family power --renoise-gamma 2.0 --group-size 64

Compare a small hyperparameter grid from the same base PDD checkpoint:

    python glass_rl_pdd_checkerboard.py --preset quick --stage sweep \
        --sweep-group-sizes 16,32,64 \
        --sweep-gammas 0.5,1.0,2.0 \
        --sweep-directions high_reward_low_s,high_reward_high_s

Run mathematical and shape checks without training:

    python glass_rl_pdd_checkerboard.py --stage test

The implementation is intentionally verbose and commented so that individual
pieces can be replaced for larger models later.
"""

from __future__ import annotations

import argparse
import copy
import csv
import itertools
import json
import math
import random
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

# Use a non-interactive backend so the script also works on remote machines.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn


# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------


@dataclass
class Config:
    """All experiment settings in one serializable object.

    The dataclass is deliberately flat.  Flat configurations are convenient for
    command-line overrides, JSON logging, and external optimization tools such
    as Optuna, Ray Tune, or a shell-based grid search.
    """

    # General execution.
    preset: str = "quick"
    stage: str = "all"
    output_dir: str = "runs/glass_rl_pdd_checkerboard"
    device: str = "auto"
    seed: int = 0
    force: bool = False
    resume_align: bool = False
    amp: bool = True
    num_threads: int = 4

    # Model / discretization.
    hidden_dim: int = 256
    grid_size: int = 32
    pdd_block_length_max: int = 32

    # FM teacher pretraining.
    fm_iterations: int = 5_000
    fm_batch_size: int = 2_048
    fm_lr: float = 1e-3

    # PDD teacher distillation.
    pdd_iterations: int = 5_000
    pdd_batch_size: int = 2_048
    pdd_lr: float = 1e-4

    # Reward-alignment optimization.
    align_iterations: int = 1_000  # optimizer updates, not rollout batches
    align_lr: float = 1e-4
    rollout_batch_size: int = 1_024
    regression_batch_size: int = 0  # 0 means use the whole rollout batch
    group_size: int = 32
    updates_per_rollout: int = 4
    rollout_block_size: int = 1
    align_trainable: str = "all"  # all | heads | trunk
    grad_clip: float = 1.0
    loss_weighting: str = "uniform"  # uniform | sigma2
    target_norm_clip: float = 0.0  # 0 disables clipping

    # Reward processing before it is mapped to s.
    reward_mode: str = "group_rank"  # raw | group_minmax | group_rank | group_zsigmoid
    reward_temperature: float = 1.0
    reward_sigma: float = 0.1
    restrict_reward_to_checkerboard: bool = True

    # Reward -> outer signal-time map s(r).
    renoise_family: str = "power"  # linear | power | cosine | smoothstep | sigmoid
    renoise_direction: str = "high_reward_high_s"
    renoise_gamma: float = 1.0
    renoise_midpoint: float = 0.5
    renoise_temperature: float = 0.15
    renoise_jitter: float = 0.0
    s_min: float = 0.0
    s_max: float = 1.0

    # Time sampling for the regression point x_t.
    t_sampling: str = "uniform"  # uniform | early | late
    t_power: float = 2.0

    # Numerical details for GLASS sufficient-statistic calculations.
    glass_precision: str = "float64"  # float64 recommended by the paper; float32 is faster
    glass_eps: float = 1e-8

    # Logging / evaluation.
    log_every: int = 50
    checkpoint_every: int = 0
    eval_samples: int = 10_000
    eval_batch_size: int = 4_096
    plot_range: float = 5.0
    plot_bins: int = 250

    # Simple built-in grid sweep.  These are comma-separated strings so they can
    # be passed directly on the command line.
    sweep_group_sizes: str = "16,32,64"
    sweep_gammas: str = "0.5,1.0,2.0"
    sweep_families: str = "power"
    sweep_directions: str = "high_reward_low_s,high_reward_high_s"
    sweep_s_mins: str = "0.0"
    sweep_s_maxs: str = "1.0"
    sweep_iterations: int = 400
    sweep_eval_samples: int = 10_000
    sweep_max_trials: int = 0  # 0 means no cap
    sweep_save_all: bool = False


PRESET_OVERRIDES: Dict[str, Dict[str, object]] = {
    "smoke": {
        "num_threads": 1,
        "hidden_dim": 64,
        "grid_size": 8,
        "pdd_block_length_max": 8,
        "fm_iterations": 8,
        "fm_batch_size": 128,
        "pdd_iterations": 8,
        "pdd_batch_size": 128,
        "align_iterations": 8,
        "rollout_batch_size": 64,
        "regression_batch_size": 64,
        "group_size": 8,
        "updates_per_rollout": 2,
        "eval_samples": 512,
        "eval_batch_size": 256,
        "log_every": 1,
        "plot_bins": 80,
        "sweep_iterations": 4,
        "sweep_eval_samples": 256,
    },
    "quick": {},
    "notebook": {
        "num_threads": 8,
        "hidden_dim": 512,
        "grid_size": 64,
        "pdd_block_length_max": 64,
        "fm_iterations": 50_000,
        "fm_batch_size": 4_096,
        "pdd_iterations": 50_000,
        "pdd_batch_size": 4_096,
        "align_iterations": 2_000,
        "rollout_batch_size": 4_096,
        "regression_batch_size": 0,
        "group_size": 64,
        "updates_per_rollout": 1,
        "eval_samples": 100_000,
        "eval_batch_size": 8_192,
        "plot_bins": 300,
        "log_every": 50,
    },
}


def make_preset_config(preset: str) -> Config:
    if preset not in PRESET_OVERRIDES:
        raise ValueError(f"Unknown preset {preset!r}. Choices: {sorted(PRESET_OVERRIDES)}")
    cfg = Config(preset=preset)
    for key, value in PRESET_OVERRIDES[preset].items():
        setattr(cfg, key, value)
    return cfg


def build_parser(defaults: Config) -> argparse.ArgumentParser:
    """Build argparse parser using a selected preset as the defaults."""

    p = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="Reward-dependent GLASS regression for the PDD checkerboard demo.",
    )

    # General.
    p.add_argument("--preset", choices=sorted(PRESET_OVERRIDES), default=defaults.preset)
    p.add_argument("--stage", choices=["all", "fm", "pdd", "align", "eval", "sweep", "test"], default=defaults.stage)
    p.add_argument("--output-dir", default=defaults.output_dir)
    p.add_argument("--device", default=defaults.device, help="auto, cpu, cuda, cuda:0, mps, ...")
    p.add_argument("--seed", type=int, default=defaults.seed)
    p.add_argument("--force", action=argparse.BooleanOptionalAction, default=defaults.force)
    p.add_argument("--resume-align", action=argparse.BooleanOptionalAction, default=defaults.resume_align)
    p.add_argument("--amp", action=argparse.BooleanOptionalAction, default=defaults.amp)
    p.add_argument("--num-threads", type=int, default=defaults.num_threads)

    # Architecture / base training.
    p.add_argument("--hidden-dim", type=int, default=defaults.hidden_dim)
    p.add_argument("--grid-size", type=int, default=defaults.grid_size)
    p.add_argument("--pdd-block-length-max", type=int, default=defaults.pdd_block_length_max)

    p.add_argument("--fm-iterations", type=int, default=defaults.fm_iterations)
    p.add_argument("--fm-batch-size", type=int, default=defaults.fm_batch_size)
    p.add_argument("--fm-lr", type=float, default=defaults.fm_lr)

    p.add_argument("--pdd-iterations", type=int, default=defaults.pdd_iterations)
    p.add_argument("--pdd-batch-size", type=int, default=defaults.pdd_batch_size)
    p.add_argument("--pdd-lr", type=float, default=defaults.pdd_lr)

    # Alignment.
    p.add_argument("--align-iterations", type=int, default=defaults.align_iterations)
    p.add_argument("--align-lr", type=float, default=defaults.align_lr)
    p.add_argument("--rollout-batch-size", type=int, default=defaults.rollout_batch_size)
    p.add_argument("--regression-batch-size", type=int, default=defaults.regression_batch_size)
    p.add_argument("--group-size", type=int, default=defaults.group_size)
    p.add_argument("--updates-per-rollout", type=int, default=defaults.updates_per_rollout)
    p.add_argument("--rollout-block-size", type=int, default=defaults.rollout_block_size)
    p.add_argument("--align-trainable", choices=["all", "heads", "trunk"], default=defaults.align_trainable)
    p.add_argument("--grad-clip", type=float, default=defaults.grad_clip)
    p.add_argument("--loss-weighting", choices=["uniform", "sigma2"], default=defaults.loss_weighting)
    p.add_argument("--target-norm-clip", type=float, default=defaults.target_norm_clip)

    # Reward processing.
    p.add_argument(
        "--reward-mode",
        choices=["raw", "group_minmax", "group_rank", "group_zsigmoid"],
        default=defaults.reward_mode,
    )
    p.add_argument("--reward-temperature", type=float, default=defaults.reward_temperature)
    p.add_argument("--reward-sigma", type=float, default=defaults.reward_sigma)
    p.add_argument(
        "--restrict-reward-to-checkerboard",
        action=argparse.BooleanOptionalAction,
        default=defaults.restrict_reward_to_checkerboard,
    )

    # s(r).
    p.add_argument(
        "--renoise-family",
        choices=["linear", "power", "cosine", "smoothstep", "sigmoid"],
        default=defaults.renoise_family,
    )
    p.add_argument(
        "--renoise-direction",
        choices=["high_reward_low_s", "high_reward_high_s"],
        default=defaults.renoise_direction,
    )
    p.add_argument("--renoise-gamma", type=float, default=defaults.renoise_gamma)
    p.add_argument("--renoise-midpoint", type=float, default=defaults.renoise_midpoint)
    p.add_argument("--renoise-temperature", type=float, default=defaults.renoise_temperature)
    p.add_argument("--renoise-jitter", type=float, default=defaults.renoise_jitter)
    p.add_argument("--s-min", type=float, default=defaults.s_min)
    p.add_argument("--s-max", type=float, default=defaults.s_max)

    # t sampling and numerical precision.
    p.add_argument("--t-sampling", choices=["uniform", "early", "late"], default=defaults.t_sampling)
    p.add_argument("--t-power", type=float, default=defaults.t_power)
    p.add_argument("--glass-precision", choices=["float32", "float64"], default=defaults.glass_precision)
    p.add_argument("--glass-eps", type=float, default=defaults.glass_eps)

    # Logging / evaluation.
    p.add_argument("--log-every", type=int, default=defaults.log_every)
    p.add_argument("--checkpoint-every", type=int, default=defaults.checkpoint_every)
    p.add_argument("--eval-samples", type=int, default=defaults.eval_samples)
    p.add_argument("--eval-batch-size", type=int, default=defaults.eval_batch_size)
    p.add_argument("--plot-range", type=float, default=defaults.plot_range)
    p.add_argument("--plot-bins", type=int, default=defaults.plot_bins)

    # Built-in grid sweep.
    p.add_argument("--sweep-group-sizes", default=defaults.sweep_group_sizes)
    p.add_argument("--sweep-gammas", default=defaults.sweep_gammas)
    p.add_argument("--sweep-families", default=defaults.sweep_families)
    p.add_argument("--sweep-directions", default=defaults.sweep_directions)
    p.add_argument("--sweep-s-mins", default=defaults.sweep_s_mins)
    p.add_argument("--sweep-s-maxs", default=defaults.sweep_s_maxs)
    p.add_argument("--sweep-iterations", type=int, default=defaults.sweep_iterations)
    p.add_argument("--sweep-eval-samples", type=int, default=defaults.sweep_eval_samples)
    p.add_argument("--sweep-max-trials", type=int, default=defaults.sweep_max_trials)
    p.add_argument("--sweep-save-all", action=argparse.BooleanOptionalAction, default=defaults.sweep_save_all)

    return p


def parse_config() -> Config:
    # First parse only --preset, then rebuild the full parser with preset-specific
    # defaults.  Explicit command-line options still override the preset.
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--preset", choices=sorted(PRESET_OVERRIDES), default="quick")
    known, _ = pre.parse_known_args()
    defaults = make_preset_config(known.preset)
    parser = build_parser(defaults)
    args = parser.parse_args()
    return Config(**vars(args))


# -----------------------------------------------------------------------------
# Small utilities
# -----------------------------------------------------------------------------


def resolve_device(spec: str) -> torch.device:
    if spec != "auto":
        return torch.device(spec)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)


def append_csv(path: Path, row: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def parse_csv_ints(text: str) -> List[int]:
    return [int(x.strip()) for x in text.split(",") if x.strip()]


def parse_csv_floats(text: str) -> List[float]:
    return [float(x.strip()) for x in text.split(",") if x.strip()]


def parse_csv_strings(text: str) -> List[str]:
    return [x.strip() for x in text.split(",") if x.strip()]


def autocast_context(device: torch.device, enabled: bool):
    """Return an autocast context only when it is useful and supported."""
    use_amp = enabled and device.type == "cuda"
    if not use_amp:
        return nullcontext()
    return torch.autocast(device_type="cuda", dtype=torch.float16, enabled=True)


def make_grad_scaler(device: torch.device, enabled: bool) -> torch.amp.GradScaler:
    return torch.amp.GradScaler(device.type, enabled=(enabled and device.type == "cuda"))


def model_num_parameters(model: nn.Module, trainable_only: bool = False) -> int:
    params = (p for p in model.parameters() if (p.requires_grad or not trainable_only))
    return sum(p.numel() for p in params)


# -----------------------------------------------------------------------------
# Checkerboard data and reward
# -----------------------------------------------------------------------------


def sample_checkerboard(batch_size: int, device: torch.device) -> Tensor:
    """Sample the same 2D checkerboard distribution as the uploaded notebook."""
    x1 = torch.rand(batch_size, device=device) * 4.0 - 2.0
    x2_base = torch.rand(batch_size, device=device) - 2.0 * torch.randint(
        high=2, size=(batch_size,), device=device
    )
    x2 = x2_base + (torch.floor(x1) % 2)
    return torch.stack([x1, x2], dim=1).float() / 0.45


class CheckerboardDiagonalReward(nn.Module):
    """Reward proximity to either diagonal inside each occupied checkerboard cell."""

    scale: float = 0.45

    def __init__(self, sigma: float = 0.1, restrict_to_checkerboard: bool = True):
        super().__init__()
        if sigma <= 0:
            raise ValueError("reward sigma must be positive")
        self.sigma = float(sigma)
        self.restrict_to_checkerboard = bool(restrict_to_checkerboard)

    def forward(self, x: Tensor) -> Tensor:
        x = x.reshape(-1, 2)
        raw = x * self.scale
        cell = torch.floor(raw)
        frac = raw - cell
        fx, fy = frac[:, 0], frac[:, 1]

        d_main = (fx - fy).abs() / math.sqrt(2.0)
        d_anti = (fx + fy - 1.0).abs() / math.sqrt(2.0)
        d = torch.minimum(d_main, d_anti)
        reward = torch.exp(-0.5 * (d / self.sigma) ** 2)

        if self.restrict_to_checkerboard:
            occupied = ((cell[:, 0] + cell[:, 1]) % 2 == 0).to(reward.dtype)
            reward = reward * occupied
        return reward

    @torch.no_grad()
    def occupied_fraction(self, x: Tensor) -> Tensor:
        raw = x.reshape(-1, 2) * self.scale
        cell = torch.floor(raw)
        return (((cell[:, 0] + cell[:, 1]) % 2) == 0).float().mean()


# -----------------------------------------------------------------------------
# FM / PDD network
# -----------------------------------------------------------------------------


class Swish(nn.Module):
    def forward(self, x: Tensor) -> Tensor:
        return torch.sigmoid(x) * x


class VelocityMLP(nn.Module):
    """The notebook MLP, with an efficient selected-head path for PDD.

    ``is_pdd=False`` returns one 2D velocity.
    ``is_pdd=True`` has ``grid_size`` independent 2D output heads sharing one
    trunk.  ``forward`` returns all heads, while ``velocity_at`` evaluates only
    the requested head.  The latter avoids materializing all N heads during
    rollout and reward alignment.
    """

    input_dim: int = 3
    output_dim: int = 2

    def __init__(self, hidden_dim: int = 256, is_pdd: bool = False, grid_size: int = 32):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.is_pdd = bool(is_pdd)
        self.grid_size = int(grid_size)
        self.block_length_max = self.grid_size

        self.main = nn.Sequential(
            nn.Linear(self.input_dim, hidden_dim),
            Swish(),
            nn.Linear(hidden_dim, hidden_dim),
            Swish(),
            nn.Linear(hidden_dim, hidden_dim),
            Swish(),
            nn.Linear(hidden_dim, hidden_dim),
            Swish(),
        )
        out_dim = self.output_dim * self.grid_size if self.is_pdd else self.output_dim
        self.final_layer = nn.Linear(hidden_dim, out_dim, bias=False)

    def features(self, x: Tensor, t: Tensor) -> Tensor:
        x = x.reshape(-1, 2)
        t = t.reshape(-1, 1).to(dtype=x.dtype)
        return self.main(torch.cat([x, t], dim=1))

    def forward(self, x: Tensor, t: Tensor) -> Tensor:
        h = self.features(x, t)
        out = self.final_layer(h)
        if self.is_pdd:
            out = out.reshape(-1, self.grid_size, self.output_dim)
        return out

    def velocity_at(self, x: Tensor, t: Tensor, n: Tensor | int) -> Tensor:
        """Evaluate only selected PDD head(s), or the ordinary FM output.

        ``n`` may be one integer shared by the entire batch or a vector of one
        head index per example.  Selecting weights before the linear operation
        is substantially cheaper than computing all ``grid_size`` heads.
        """
        if not self.is_pdd:
            return self.forward(x, t)

        h = self.features(x, t)
        weight = self.final_layer.weight.view(self.grid_size, self.output_dim, self.hidden_dim)

        if isinstance(n, int):
            if not (0 <= n < self.grid_size):
                raise IndexError(f"head index {n} outside [0, {self.grid_size})")
            return F.linear(h, weight[n])

        n = n.reshape(-1).long()
        if n.numel() == 1:
            return F.linear(h, weight[int(n.item())])
        if n.shape[0] != h.shape[0]:
            raise ValueError("batch-specific n must have one index per input example")
        selected = weight.index_select(0, n)  # [batch, 2, hidden]
        return torch.einsum("boh,bh->bo", selected, h)


def initialize_pdd_from_fm(pdd: VelocityMLP, fm: VelocityMLP) -> None:
    """Copy the FM trunk and repeat its final 2D head over all PDD time heads."""
    if not pdd.is_pdd or fm.is_pdd:
        raise ValueError("expected a PDD student and a non-PDD FM teacher")
    if pdd.hidden_dim != fm.hidden_dim:
        raise ValueError("FM and PDD hidden dimensions must match")
    pdd.main.load_state_dict(copy.deepcopy(fm.main.state_dict()))
    with torch.no_grad():
        repeated = fm.final_layer.weight.repeat(pdd.grid_size, 1)
        pdd.final_layer.weight.copy_(repeated)


def configure_trainable_parameters(model: VelocityMLP, mode: str) -> List[nn.Parameter]:
    """Select parameters updated during reward alignment."""
    if mode not in {"all", "heads", "trunk"}:
        raise ValueError(f"unknown trainable mode: {mode}")
    for p in model.parameters():
        p.requires_grad_(False)
    if mode in {"all", "trunk"}:
        for p in model.main.parameters():
            p.requires_grad_(True)
    if mode in {"all", "heads"}:
        for p in model.final_layer.parameters():
            p.requires_grad_(True)
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise RuntimeError("no trainable parameters selected")
    return params


# -----------------------------------------------------------------------------
# Base FM and PDD objectives
# -----------------------------------------------------------------------------


def flow_matching_loss(model: VelocityMLP, x_0: Tensor, x_1: Tensor) -> Tensor:
    t = torch.rand(x_0.shape[0], 1, device=x_0.device, dtype=x_0.dtype)
    x_t = (1.0 - t) * x_0 + t * x_1
    target = x_1 - x_0
    return F.mse_loss(model(x_t, t), target)


def parallel_decoding_loss(
    student: VelocityMLP,
    teacher: VelocityMLP,
    x_0: Tensor,
    x_1: Tensor,
) -> Tensor:
    """Original notebook PDD distillation objective, kept nearly verbatim."""
    if not student.is_pdd:
        raise ValueError("parallel decoding loss requires a PDD student")

    n_steps = student.grid_size
    batch = x_0.shape[0]
    grid = torch.arange(n_steps, device=x_0.device)[None, :]

    # Bias sampling somewhat toward early grid times, as in the notebook.
    scale = 2.0
    n_weights = scale / (1.0 + (scale - 1.0) * grid[0] / n_steps) ** 2
    n = torch.multinomial(n_weights, num_samples=batch, replacement=True)[:, None]
    t_n = n.to(x_0.dtype) / n_steps

    x_n = (1.0 - t_n) * x_0 + t_n * x_1
    all_velocities = student(x_n, t_n)  # [B, N, 2]

    # Pick k inside a bounded block beginning at n.
    block_length = torch.clamp(n_steps - n, max=student.block_length_max)
    intra = torch.clamp(grid - n, min=0, max=student.block_length_max)
    lipschitz = 1.0
    weights = (1.0 + lipschitz / block_length) ** (2.0 * (block_length - 1 - intra))
    mask = (grid >= n) & (grid < n + block_length)
    k = torch.multinomial(mask * weights, num_samples=1).squeeze(1)
    t_k = k.to(x_0.dtype) / n_steps

    # Parallel PDD prediction from n to k.  mean over N is exactly (1/N) sum.
    prefix_mask = (grid >= n) & (grid < k[:, None])
    bar_x_k = x_n + (prefix_mask[..., None] * all_velocities).mean(dim=1)

    rows = torch.arange(batch, device=x_0.device)
    student_velocity = all_velocities[rows, k]
    with torch.no_grad():
        teacher_velocity = teacher(bar_x_k, t_k)
    return F.mse_loss(student_velocity, teacher_velocity)


# -----------------------------------------------------------------------------
# Reward processing and s(r)
# -----------------------------------------------------------------------------


def reward_to_unit_score(
    reward: Tensor,
    group_size: int,
    mode: str,
    temperature: float,
    eps: float = 1e-8,
) -> Tensor:
    """Convert rewards into [0, 1] scores, optionally within rollout groups.

    The flattened rollout batch is partitioned into contiguous groups.  This is
    purely a vectorized reshape; there is no O(group_size^2) computation.
    """
    if reward.ndim != 1:
        reward = reward.reshape(-1)
    if group_size <= 0:
        raise ValueError("group_size must be positive")
    if reward.numel() % group_size != 0:
        raise ValueError(
            f"rollout batch {reward.numel()} must be divisible by group_size {group_size}"
        )
    if temperature <= 0:
        raise ValueError("reward_temperature must be positive")

    if mode == "raw":
        return reward.clamp(0.0, 1.0)

    r = reward.reshape(-1, group_size)
    if mode == "group_minmax":
        lo = r.amin(dim=1, keepdim=True)
        hi = r.amax(dim=1, keepdim=True)
        span = hi - lo
        score = (r - lo) / span.clamp_min(eps)
        # A flat-reward group contains no preference information; use the neutral
        # midpoint instead of mapping every member to zero.
        score = torch.where(span > eps, score, torch.full_like(score, 0.5))

    elif mode == "group_rank":
        if group_size == 1:
            score = torch.full_like(r, 0.5)
        else:
            order = torch.argsort(r, dim=1, stable=True)
            ranks = torch.argsort(order, dim=1, stable=True).to(r.dtype)
            score = ranks / float(group_size - 1)

    elif mode == "group_zsigmoid":
        mean = r.mean(dim=1, keepdim=True)
        std = r.std(dim=1, keepdim=True, unbiased=False).clamp_min(eps)
        score = torch.sigmoid((r - mean) / (std * temperature))

    else:
        raise ValueError(f"unknown reward mode: {mode}")

    return score.reshape(-1).clamp(0.0, 1.0)


def shape_unit_score(score: Tensor, cfg: Config) -> Tensor:
    """Apply the nonlinear family h:[0,1]->[0,1] before mapping to s."""
    z = score.clamp(0.0, 1.0)
    family = cfg.renoise_family

    if family == "linear":
        h = z
    elif family == "power":
        if cfg.renoise_gamma <= 0:
            raise ValueError("renoise_gamma must be positive")
        h = z.pow(cfg.renoise_gamma)
    elif family == "cosine":
        h = 0.5 - 0.5 * torch.cos(math.pi * z)
    elif family == "smoothstep":
        h = z.square() * (3.0 - 2.0 * z)
    elif family == "sigmoid":
        if cfg.renoise_temperature <= 0:
            raise ValueError("renoise_temperature must be positive")
        temp = cfg.renoise_temperature
        midpoint = cfg.renoise_midpoint
        raw = torch.sigmoid((z - midpoint) / temp)
        lo = torch.sigmoid(torch.tensor((0.0 - midpoint) / temp, device=z.device, dtype=z.dtype))
        hi = torch.sigmoid(torch.tensor((1.0 - midpoint) / temp, device=z.device, dtype=z.dtype))
        h = (raw - lo) / (hi - lo).clamp_min(1e-8)
    else:
        raise ValueError(f"unknown renoise family: {family}")

    if cfg.renoise_jitter > 0:
        h = h + cfg.renoise_jitter * torch.randn_like(h)
    return h.clamp(0.0, 1.0)


def score_to_outer_time(score: Tensor, cfg: Config) -> Tensor:
    """Map reward score to CondOT outer *signal time* s.

    Remember: s=0 is pure noise and s=1 is the clean endpoint.
    """
    if not (0.0 <= cfg.s_min <= cfg.s_max <= 1.0):
        raise ValueError("require 0 <= s_min <= s_max <= 1")
    h = shape_unit_score(score, cfg)
    span = cfg.s_max - cfg.s_min

    if cfg.renoise_direction == "high_reward_high_s":
        # High reward retains more endpoint information (the direction used in
        # the earlier theoretical discussion).
        s = cfg.s_min + span * h
    elif cfg.renoise_direction == "high_reward_low_s":
        # Literal interpretation of "higher reward -> more re-noising".
        s = cfg.s_max - span * h
    else:
        raise ValueError(f"unknown renoise direction: {cfg.renoise_direction}")
    return s.clamp(cfg.s_min, cfg.s_max)


def plot_renoise_curve(cfg: Config, output_path: Path) -> None:
    score = torch.linspace(0, 1, 501)
    with torch.no_grad():
        s = score_to_outer_time(score, cfg)
    noise_amount = 1.0 - s

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(score.numpy(), s.numpy(), label="outer signal time s")
    ax.plot(score.numpy(), noise_amount.numpy(), label="injected-noise scale 1-s", linestyle="--")
    ax.set_xlabel("normalized reward score")
    ax.set_ylabel("schedule value")
    ax.set_ylim(-0.03, 1.03)
    ax.set_title(
        f"{cfg.renoise_family}, {cfg.renoise_direction}, gamma={cfg.renoise_gamma:g}"
    )
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


# -----------------------------------------------------------------------------
# The GLASS target for two independent CondOT observations
# -----------------------------------------------------------------------------


@torch.no_grad()
def glass_denoiser_independent_condot(
    teacher: VelocityMLP,
    x_t: Tensor,
    t: Tensor,
    bar_x_s: Tensor,
    s: Tensor,
    x_1: Tensor,
    *,
    precision: torch.dtype = torch.float64,
    eps: float = 1e-8,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Compute E[x_1 | x_t, bar_x_s] using one frozen-teacher call.

    We use the user's convention

        x_t       = t * x_1 + (1-t) * eps_t
        bar_x_s   = s * x_1 + (1-s) * eps_s,

    with independent standard Gaussian noises.  The two Gaussian measurements
    have sufficient statistic equivalent to one CondOT observation at time
    ``t_star``.  For independent observations, define

        information = (t/(1-t))^2 + (s/(1-s))^2,
        t_star = sqrt(information) / (1 + sqrt(information)).

    The corresponding sufficient-statistic input is

        x_star = w_t * x_t + w_s * bar_x_s,

    where

        w_t = t_star * [t/(1-t)^2] / information,
        w_s = t_star * [s/(1-s)^2] / information.

    The frozen FM velocity is converted to a denoiser via

        D_a(x) = x + (1-a) * u_a(x)

    for the linear/CondOT path.  This is the specialized diagonal-covariance
    version of the GLASS sufficient-statistic construction.

    Returns ``(denoiser, t_star, x_star)``.  The latter two are useful for
    diagnostics.
    """
    if x_t.shape != bar_x_s.shape or x_t.shape != x_1.shape:
        raise ValueError("x_t, bar_x_s, and x_1 must have the same shape")

    original_dtype = x_t.dtype
    model_dtype = next(teacher.parameters()).dtype

    t64 = t.reshape(-1).to(dtype=precision)
    s64 = s.reshape(-1).to(dtype=precision)
    xt64 = x_t.to(dtype=precision)
    xs64 = bar_x_s.to(dtype=precision)
    x164 = x_1.to(dtype=precision)

    sigma_t = 1.0 - t64
    sigma_s = 1.0 - s64

    # Exact s=1 is a noiseless observation of x_1.  We still construct a safe
    # teacher query for the vectorized path, then overwrite its denoiser below.
    exact_clean_outer = s64 >= (1.0 - eps)
    safe_sigma_t = sigma_t.clamp_min(eps)
    safe_sigma_s = sigma_s.clamp_min(eps)

    info_t = (t64 / safe_sigma_t).square()
    info_s = (s64 / safe_sigma_s).square()
    information = info_t + info_s
    no_information = information <= eps
    safe_information = information.clamp_min(eps)

    sqrt_info = torch.sqrt(safe_information)
    t_star = sqrt_info / (1.0 + sqrt_info)

    coeff_t = t64 / safe_sigma_t.square()
    coeff_s = s64 / safe_sigma_s.square()
    weight_t = t_star * coeff_t / safe_information
    weight_s = t_star * coeff_s / safe_information
    x_star = weight_t[:, None] * xt64 + weight_s[:, None] * xs64

    # At t=s=0 neither observation contains information about x_1.  Choosing
    # x_star=x_t at t_star=0 recovers the ordinary teacher target exactly.
    if no_information.any():
        x_star = torch.where(no_information[:, None], xt64, x_star)
        t_star = torch.where(no_information, torch.zeros_like(t_star), t_star)

    # The paper recommends higher precision for the algebra but the neural
    # network itself should stay in its trained dtype.
    teacher_velocity = teacher(
        x_star.to(dtype=model_dtype), t_star.to(dtype=model_dtype)
    ).to(dtype=precision)
    denoiser = x_star + (1.0 - t_star)[:, None] * teacher_velocity

    # Exact clean outer observations make the posterior degenerate at x_1.
    if exact_clean_outer.any():
        denoiser = torch.where(exact_clean_outer[:, None], x164, denoiser)

    return denoiser.to(original_dtype), t_star.to(original_dtype), x_star.to(original_dtype)


@torch.no_grad()
def glass_velocity_independent_condot(
    teacher: VelocityMLP,
    x_t: Tensor,
    t: Tensor,
    bar_x_s: Tensor,
    s: Tensor,
    x_1: Tensor,
    *,
    precision: torch.dtype = torch.float64,
    eps: float = 1e-8,
) -> Tuple[Tensor, Dict[str, Tensor]]:
    """Return the user's GLASS posterior velocity at the inner point x_t.

    For CondOT, the conditional velocity toward latent endpoint z is

        u_t(x_t | z) = (z - x_t) / (1-t).

    Replacing z with the GLASS posterior mean gives the marginal posterior field.
    The endpoint identities are useful sanity checks:

    * s=0 -> frozen pretrained velocity u_t(x_t);
    * s=1 -> conditional FM target (x_1-x_t)/(1-t).
    """
    denoiser, t_star, x_star = glass_denoiser_independent_condot(
        teacher,
        x_t,
        t,
        bar_x_s,
        s,
        x_1,
        precision=precision,
        eps=eps,
    )
    sigma_t = (1.0 - t.reshape(-1)).clamp_min(eps)
    velocity = (denoiser - x_t) / sigma_t[:, None]
    diagnostics = {"denoiser": denoiser, "t_star": t_star, "x_star": x_star}
    return velocity, diagnostics


# -----------------------------------------------------------------------------
# Rollout and reward-alignment minibatches
# -----------------------------------------------------------------------------


@torch.inference_mode()
def rollout_pdd_endpoint(
    student: VelocityMLP,
    x_0: Tensor,
    block_size: int = 1,
) -> Tensor:
    """Roll out a PDD model and return endpoints only.

    Returning only the endpoint is much more memory-efficient than storing the
    full trajectory.  ``block_size=1`` uses the current head at every Euler step,
    matching the RL stage in the notebook.  Larger blocks use the PDD parallel
    heads and trade some fidelity for rollout speed.
    """
    if not student.is_pdd:
        raise ValueError("rollout_pdd_endpoint requires a PDD model")
    if block_size <= 0:
        raise ValueError("block_size must be positive")

    n_steps = student.grid_size
    x = x_0
    for n in range(0, n_steps, block_size):
        actual = min(block_size, n_steps - n)
        t = torch.full((x.shape[0],), n / n_steps, device=x.device, dtype=x.dtype)
        if actual == 1:
            velocity = student.velocity_at(x, t, n)
            x = x + velocity / n_steps
        else:
            # A single trunk pass predicts the full block in parallel.
            block_velocity = student(x, t)[:, n : n + actual].sum(dim=1)
            x = x + block_velocity / n_steps
    return x


@torch.inference_mode()
def rollout_pdd_trajectory(
    student: VelocityMLP,
    x_0: Tensor,
    block_size: int = 1,
) -> Tuple[Tensor, Tensor]:
    """Roll out a PDD model and return the full trajectory and endpoint.

    ``trajectory[:, n]`` is the deterministic Euler state at inner time
    ``t = n / grid_size`` (the state *before* head ``n`` is applied), so
    ``trajectory[:, 0]`` is ``x_0`` and the separately returned endpoint is the
    state at ``t = 1``.  ``block_size`` behaves exactly as in
    :func:`rollout_pdd_endpoint`; the returned endpoint is bit-for-bit identical
    to that function's.  With ``block_size > 1`` the parallel-head step only
    materializes the block boundary, so every index inside a block shares that
    block's starting state.
    """
    if not student.is_pdd:
        raise ValueError("rollout_pdd_trajectory requires a PDD model")
    if block_size <= 0:
        raise ValueError("block_size must be positive")

    n_steps = student.grid_size
    x = x_0
    trajectory = x_0.new_empty((x_0.shape[0], n_steps, x_0.shape[1]))
    for n in range(0, n_steps, block_size):
        actual = min(block_size, n_steps - n)
        trajectory[:, n : n + actual] = x.unsqueeze(1)
        t = torch.full((x.shape[0],), n / n_steps, device=x.device, dtype=x.dtype)
        if actual == 1:
            velocity = student.velocity_at(x, t, n)
            x = x + velocity / n_steps
        else:
            block_velocity = student(x, t)[:, n : n + actual].sum(dim=1)
            x = x + block_velocity / n_steps
    return trajectory, x


@torch.inference_mode()
def rollout_fm_endpoint(model: VelocityMLP, x_0: Tensor, n_steps: int) -> Tensor:
    x = x_0
    for n in range(n_steps):
        t = torch.full((x.shape[0],), n / n_steps, device=x.device, dtype=x.dtype)
        x = x + model(x, t) / n_steps
    return x


def sample_grid_indices(batch: int, cfg: Config, device: torch.device) -> Tensor:
    """Sample PDD time-head indices according to a configurable distribution."""
    n_steps = cfg.grid_size
    u = torch.rand(batch, device=device)
    if cfg.t_sampling == "uniform":
        transformed = u
    elif cfg.t_sampling == "early":
        if cfg.t_power <= 0:
            raise ValueError("t_power must be positive")
        transformed = u.pow(cfg.t_power)
    elif cfg.t_sampling == "late":
        if cfg.t_power <= 0:
            raise ValueError("t_power must be positive")
        transformed = 1.0 - (1.0 - u).pow(cfg.t_power)
    else:
        raise ValueError(f"unknown t sampling mode: {cfg.t_sampling}")
    return torch.clamp((transformed * n_steps).long(), max=n_steps - 1)


@dataclass
class RolloutBatch:
    x_1: Tensor
    reward: Tensor
    score: Tensor
    s: Tensor
    # Deterministic rollout states, ``trajectory[:, n]`` at inner time n/grid_size.
    trajectory: Tensor


@torch.inference_mode()
def collect_rewarded_rollouts(
    student: VelocityMLP,
    reward_model: CheckerboardDiagonalReward,
    cfg: Config,
    device: torch.device,
) -> RolloutBatch:
    """Generate one on-policy endpoint batch and assign reward-dependent s."""
    if cfg.rollout_batch_size % cfg.group_size != 0:
        raise ValueError(
            f"rollout_batch_size={cfg.rollout_batch_size} must be divisible by "
            f"group_size={cfg.group_size}"
        )

    x_0 = torch.randn(cfg.rollout_batch_size, 2, device=device)
    trajectory, x_1 = rollout_pdd_trajectory(student, x_0, block_size=cfg.rollout_block_size)
    reward = reward_model(x_1)
    score = reward_to_unit_score(
        reward,
        group_size=cfg.group_size,
        mode=cfg.reward_mode,
        temperature=cfg.reward_temperature,
    )
    s = score_to_outer_time(score, cfg)
    return RolloutBatch(
        x_1=x_1.detach(),
        reward=reward.detach(),
        score=score.detach(),
        s=s.detach(),
        trajectory=trajectory.detach(),
    )


def select_regression_examples(batch: RolloutBatch, cfg: Config) -> RolloutBatch:
    total = batch.x_1.shape[0]
    size = cfg.regression_batch_size
    if size <= 0 or size >= total:
        return batch
    idx = torch.randint(0, total, (size,), device=batch.x_1.device)
    return RolloutBatch(
        x_1=batch.x_1.index_select(0, idx),
        reward=batch.reward.index_select(0, idx),
        score=batch.score.index_select(0, idx),
        s=batch.s.index_select(0, idx),
        trajectory=batch.trajectory.index_select(0, idx),
    )


def clip_vector_norm(x: Tensor, max_norm: float) -> Tensor:
    if max_norm <= 0:
        return x
    norm = x.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    scale = torch.clamp(max_norm / norm, max=1.0)
    return x * scale


def glass_alignment_loss(
    student: VelocityMLP,
    teacher: VelocityMLP,
    rollout_batch: RolloutBatch,
    cfg: Config,
) -> Tuple[Tensor, Dict[str, float]]:
    """One reward-dependent GLASS regression update.

    The inner state x_t is a random point on the deterministic PDD rollout that
    produced the endpoint x_1: for a sampled head index n we take the on-policy
    trajectory state at inner time t = n / grid_size rather than re-noising x_1.
    bar_x_s still uses independent Gaussian noise for the outer, reward-dependent
    re-noising at signal-time s.
    """
    minibatch = select_regression_examples(rollout_batch, cfg)
    x_1 = minibatch.x_1
    s = minibatch.s
    batch = x_1.shape[0]
    device = x_1.device

    n = sample_grid_indices(batch, cfg, device)
    t = n.to(x_1.dtype) / float(cfg.grid_size)

    # Inner state: on-policy point on the deterministic PDD trajectory at t=n/N.
    x_t = minibatch.trajectory[torch.arange(batch, device=device), n]
    # Outer, reward-dependent re-noising still uses independent Gaussian noise.
    eps_s = torch.randn_like(x_1)
    bar_x_s = s[:, None] * x_1 + (1.0 - s)[:, None] * eps_s

    student_velocity = student.velocity_at(x_t, t, n)

    precision = torch.float64 if cfg.glass_precision == "float64" else torch.float32
    target, diagnostics = glass_velocity_independent_condot(
        teacher,
        x_t,
        t,
        bar_x_s,
        s,
        x_1,
        precision=precision,
        eps=cfg.glass_eps,
    )
    target = clip_vector_norm(target, cfg.target_norm_clip).detach()

    per_example = (student_velocity - target).square().mean(dim=1)
    if cfg.loss_weighting == "uniform":
        weights = torch.ones_like(per_example)
    elif cfg.loss_weighting == "sigma2":
        # Equivalent to denoiser-space weighting and reduces the influence of
        # large velocities near t=1.
        weights = (1.0 - t).square()
    else:
        raise ValueError(f"unknown loss weighting: {cfg.loss_weighting}")
    loss = (weights * per_example).mean()

    stats = {
        "loss": float(loss.detach().item()),
        "reward_mean": float(minibatch.reward.mean().item()),
        "reward_std": float(minibatch.reward.std(unbiased=False).item()),
        "score_mean": float(minibatch.score.mean().item()),
        "s_mean": float(s.mean().item()),
        "s_min_batch": float(s.min().item()),
        "s_max_batch": float(s.max().item()),
        "noise_mean": float((1.0 - s).mean().item()),
        "t_mean": float(t.mean().item()),
        "t_star_mean": float(diagnostics["t_star"].mean().item()),
        "target_norm": float(target.norm(dim=1).mean().item()),
        "student_norm": float(student_velocity.detach().norm(dim=1).mean().item()),
    }
    return loss, stats


# -----------------------------------------------------------------------------
# Training loops
# -----------------------------------------------------------------------------


def make_optimizer_and_scheduler(
    params: Iterable[nn.Parameter],
    lr: float,
    iterations: int,
) -> Tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler]:
    optimizer = torch.optim.Adam(params, lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, iterations), eta_min=1e-6
    )
    return optimizer, scheduler


def train_fm(model: VelocityMLP, cfg: Config, device: torch.device, output_dir: Path) -> List[Dict[str, float]]:
    model.train()
    optimizer, scheduler = make_optimizer_and_scheduler(model.parameters(), cfg.fm_lr, cfg.fm_iterations)
    scaler = make_grad_scaler(device, cfg.amp)
    history: List[Dict[str, float]] = []
    start = time.perf_counter()

    print(f"[FM] training for {cfg.fm_iterations} updates")
    for step in range(1, cfg.fm_iterations + 1):
        x_1 = sample_checkerboard(cfg.fm_batch_size, device)
        x_0 = torch.randn_like(x_1)
        optimizer.zero_grad(set_to_none=True)
        with autocast_context(device, cfg.amp):
            loss = flow_matching_loss(model, x_0, x_1)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        if step == 1 or step % cfg.log_every == 0 or step == cfg.fm_iterations:
            elapsed = time.perf_counter() - start
            row = {
                "step": step,
                "loss": float(loss.detach().item()),
                "lr": float(scheduler.get_last_lr()[0]),
                "updates_per_second": step / max(elapsed, 1e-9),
            }
            history.append(row)
            append_csv(output_dir / "fm_history.csv", row)
            print(
                f"[FM {step:6d}/{cfg.fm_iterations}] loss={row['loss']:.6g} "
                f"lr={row['lr']:.3g} updates/s={row['updates_per_second']:.2f}"
            )
    return history


def train_pdd(
    student: VelocityMLP,
    teacher: VelocityMLP,
    cfg: Config,
    device: torch.device,
    output_dir: Path,
) -> List[Dict[str, float]]:
    student.train()
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    optimizer, scheduler = make_optimizer_and_scheduler(student.parameters(), cfg.pdd_lr, cfg.pdd_iterations)
    scaler = make_grad_scaler(device, cfg.amp)
    history: List[Dict[str, float]] = []
    start = time.perf_counter()

    print(f"[PDD] training for {cfg.pdd_iterations} updates")
    for step in range(1, cfg.pdd_iterations + 1):
        x_1 = sample_checkerboard(cfg.pdd_batch_size, device)
        x_0 = torch.randn_like(x_1)
        optimizer.zero_grad(set_to_none=True)
        with autocast_context(device, cfg.amp):
            loss = parallel_decoding_loss(student, teacher, x_0, x_1)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        if step == 1 or step % cfg.log_every == 0 or step == cfg.pdd_iterations:
            elapsed = time.perf_counter() - start
            row = {
                "step": step,
                "loss": float(loss.detach().item()),
                "lr": float(scheduler.get_last_lr()[0]),
                "updates_per_second": step / max(elapsed, 1e-9),
            }
            history.append(row)
            append_csv(output_dir / "pdd_history.csv", row)
            print(
                f"[PDD {step:6d}/{cfg.pdd_iterations}] loss={row['loss']:.6g} "
                f"lr={row['lr']:.3g} updates/s={row['updates_per_second']:.2f}"
            )
    return history


def train_alignment(
    student: VelocityMLP,
    teacher: VelocityMLP,
    reward_model: CheckerboardDiagonalReward,
    cfg: Config,
    device: torch.device,
    output_dir: Path,
    *,
    save_intermediate: bool = True,
) -> List[Dict[str, float]]:
    """Reward-align the PDD student with rollout reuse.

    A rollout is the expensive part because it needs ``grid_size`` network
    evaluations.  ``updates_per_rollout`` reuses one trajectory/reward batch for
    several independent GLASS regression minibatches.  Each reuse resamples the
    inner time n (hence the trajectory point x_t) and eps_s, so the supervised
    target remains stochastic.
    """
    teacher.eval()
    reward_model.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    trainable = configure_trainable_parameters(student, cfg.align_trainable)
    student.train()
    optimizer, scheduler = make_optimizer_and_scheduler(trainable, cfg.align_lr, cfg.align_iterations)
    scaler = make_grad_scaler(device, cfg.amp)
    history: List[Dict[str, float]] = []
    start = time.perf_counter()
    step = 0
    rollout_count = 0

    print(
        f"[ALIGN] {cfg.align_iterations} optimizer updates, "
        f"batch={cfg.rollout_batch_size}, group={cfg.group_size}, "
        f"reuse={cfg.updates_per_rollout}, direction={cfg.renoise_direction}"
    )

    while step < cfg.align_iterations:
        # Student is still put in eval mode for rollout to avoid accidental
        # dropout/batchnorm behavior in larger replacements of this MLP.
        student.eval()
        rollout_batch = collect_rewarded_rollouts(student, reward_model, cfg, device)
        rollout_count += 1
        student.train()

        for _ in range(cfg.updates_per_rollout):
            if step >= cfg.align_iterations:
                break
            step += 1
            optimizer.zero_grad(set_to_none=True)
            with autocast_context(device, cfg.amp):
                loss, stats = glass_alignment_loss(student, teacher, rollout_batch, cfg)

            scaler.scale(loss).backward()
            if cfg.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable, cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            if step == 1 or step % cfg.log_every == 0 or step == cfg.align_iterations:
                elapsed = time.perf_counter() - start
                row: Dict[str, float] = {
                    "step": float(step),
                    "rollout": float(rollout_count),
                    **stats,
                    "rollout_reward_mean": float(rollout_batch.reward.mean().item()),
                    "rollout_reward_std": float(rollout_batch.reward.std(unbiased=False).item()),
                    "lr": float(scheduler.get_last_lr()[0]),
                    "updates_per_second": step / max(elapsed, 1e-9),
                }
                history.append(row)
                append_csv(output_dir / "align_history.csv", row)
                print(
                    f"[ALIGN {step:6d}/{cfg.align_iterations}] "
                    f"loss={row['loss']:.6g} rollout_reward={row['rollout_reward_mean']:.4f} "
                    f"s={row['s_mean']:.3f} noise={row['noise_mean']:.3f} "
                    f"t*={row['t_star_mean']:.3f} updates/s={row['updates_per_second']:.2f}"
                )

            if (
                save_intermediate
                and cfg.checkpoint_every > 0
                and step % cfg.checkpoint_every == 0
            ):
                save_checkpoint(
                    output_dir / f"aligned_step_{step:07d}.pt",
                    student,
                    cfg,
                    stage="align",
                    extra={"step": step},
                )

    return history


# -----------------------------------------------------------------------------
# Checkpointing and plots
# -----------------------------------------------------------------------------


def save_checkpoint(
    path: Path,
    model: VelocityMLP,
    cfg: Config,
    *,
    stage: str,
    extra: Optional[Dict[str, object]] = None,
) -> None:
    payload = {
        "stage": stage,
        "config": asdict(cfg),
        "model_state": model.state_dict(),
        "is_pdd": model.is_pdd,
        "hidden_dim": model.hidden_dim,
        "grid_size": model.grid_size,
        "extra": extra or {},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    print(f"[checkpoint] saved {path}")


def load_checkpoint(path: Path, model: VelocityMLP, device: torch.device) -> Dict[str, object]:
    if not path.exists():
        raise FileNotFoundError(path)
    payload = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(payload["model_state"], strict=True)
    print(f"[checkpoint] loaded {path}")
    return payload


def plot_history(history: Sequence[Dict[str, float]], output_path: Path, title: str) -> None:
    if not history:
        return
    steps = [row["step"] for row in history]
    losses = [row["loss"] for row in history]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(steps, losses)
    if all(v > 0 for v in losses):
        ax.set_yscale("log")
    ax.set_xlabel("optimizer update")
    ax.set_ylabel("loss")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


@torch.inference_mode()
def sample_model_in_batches(
    model: VelocityMLP,
    total: int,
    batch_size: int,
    device: torch.device,
    *,
    block_size: int = 1,
) -> Tensor:
    chunks: List[Tensor] = []
    remaining = total
    while remaining > 0:
        current = min(batch_size, remaining)
        x_0 = torch.randn(current, 2, device=device)
        if model.is_pdd:
            x_1 = rollout_pdd_endpoint(model, x_0, block_size=block_size)
        else:
            x_1 = rollout_fm_endpoint(model, x_0, n_steps=model.grid_size)
        chunks.append(x_1.cpu())
        remaining -= current
    return torch.cat(chunks, dim=0)


@torch.inference_mode()
def evaluate_model(
    model: VelocityMLP,
    reward_model: CheckerboardDiagonalReward,
    cfg: Config,
    device: torch.device,
    *,
    total: Optional[int] = None,
) -> Tuple[Dict[str, float], Tensor]:
    total = int(total if total is not None else cfg.eval_samples)
    model.eval()
    samples = sample_model_in_batches(
        model,
        total=total,
        batch_size=cfg.eval_batch_size,
        device=device,
        block_size=cfg.rollout_block_size,
    )
    reward_device = reward_model(samples.to(device)).cpu()
    occupied = reward_model.occupied_fraction(samples.to(device)).cpu()
    metrics = {
        "n": float(total),
        "reward_mean": float(reward_device.mean().item()),
        "reward_std": float(reward_device.std(unbiased=False).item()),
        "reward_q10": float(torch.quantile(reward_device, 0.10).item()),
        "reward_q50": float(torch.quantile(reward_device, 0.50).item()),
        "reward_q90": float(torch.quantile(reward_device, 0.90).item()),
        "occupied_fraction": float(occupied.item()),
        "sample_radius_mean": float(samples.norm(dim=1).mean().item()),
    }
    return metrics, samples


def plot_sample_comparison(
    named_samples: Sequence[Tuple[str, Tensor]],
    output_path: Path,
    cfg: Config,
) -> None:
    count = len(named_samples)
    fig, axes = plt.subplots(1, count, figsize=(6 * count, 6), squeeze=False)
    axes = axes[0]
    r = cfg.plot_range
    for ax, (title, sample) in zip(axes, named_samples):
        arr = sample.numpy()
        ax.hist2d(
            arr[:, 0],
            arr[:, 1],
            bins=cfg.plot_bins,
            range=((-r, r), (-r, r)),
        )
        ax.set_aspect("equal")
        ax.set_xlim(-r, r)
        ax.set_ylim(-r, r)
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(output_path, dpi=170)
    plt.close(fig)


def plot_reward_landscape(
    reward_model: CheckerboardDiagonalReward,
    output_path: Path,
    cfg: Config,
    device: torch.device,
) -> None:
    r = cfg.plot_range
    axis = torch.linspace(-r, r, 400)
    xx, yy = torch.meshgrid(axis, axis, indexing="xy")
    points = torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=1).to(device)
    with torch.no_grad():
        reward = reward_model(points).reshape(xx.shape).cpu().numpy()
    fig, ax = plt.subplots(figsize=(6, 6))
    im = ax.imshow(reward, origin="lower", extent=(-r, r, -r, r))
    ax.set_aspect("equal")
    ax.set_title("Checkerboard diagonal reward")
    ax.axis("off")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


# -----------------------------------------------------------------------------
# Construction helpers and stage orchestration
# -----------------------------------------------------------------------------


def make_fm(cfg: Config, device: torch.device) -> VelocityMLP:
    return VelocityMLP(
        hidden_dim=cfg.hidden_dim,
        is_pdd=False,
        grid_size=cfg.grid_size,
    ).to(device)


def make_pdd(cfg: Config, device: torch.device) -> VelocityMLP:
    model = VelocityMLP(
        hidden_dim=cfg.hidden_dim,
        is_pdd=True,
        grid_size=cfg.grid_size,
    ).to(device)
    model.block_length_max = min(cfg.pdd_block_length_max, cfg.grid_size)
    return model


def validate_config(cfg: Config) -> None:
    if cfg.grid_size <= 0:
        raise ValueError("grid_size must be positive")
    if cfg.hidden_dim <= 0:
        raise ValueError("hidden_dim must be positive")
    if cfg.group_size <= 0:
        raise ValueError("group_size must be positive")
    if cfg.rollout_batch_size % cfg.group_size != 0:
        raise ValueError("rollout_batch_size must be divisible by group_size")
    if cfg.updates_per_rollout <= 0:
        raise ValueError("updates_per_rollout must be positive")
    if cfg.rollout_block_size <= 0:
        raise ValueError("rollout_block_size must be positive")
    if not (0 <= cfg.s_min <= cfg.s_max <= 1):
        raise ValueError("require 0 <= s_min <= s_max <= 1")


def load_or_train_fm(cfg: Config, device: torch.device, output_dir: Path) -> VelocityMLP:
    path = output_dir / "fm_teacher.pt"
    model = make_fm(cfg, device)
    if path.exists() and not cfg.force:
        load_checkpoint(path, model, device)
        return model
    history = train_fm(model, cfg, device, output_dir)
    save_checkpoint(path, model, cfg, stage="fm")
    plot_history(history, output_dir / "fm_loss.png", "Flow-matching teacher loss")
    return model


def load_or_train_pdd(
    cfg: Config,
    device: torch.device,
    output_dir: Path,
    teacher: VelocityMLP,
) -> VelocityMLP:
    path = output_dir / "pdd_student.pt"
    model = make_pdd(cfg, device)
    if path.exists() and not cfg.force:
        load_checkpoint(path, model, device)
        return model
    initialize_pdd_from_fm(model, teacher)
    history = train_pdd(model, teacher, cfg, device, output_dir)
    save_checkpoint(path, model, cfg, stage="pdd")
    plot_history(history, output_dir / "pdd_loss.png", "PDD distillation loss")
    return model


def load_required_models(
    cfg: Config,
    device: torch.device,
    output_dir: Path,
) -> Tuple[VelocityMLP, VelocityMLP]:
    fm_path = output_dir / "fm_teacher.pt"
    pdd_path = output_dir / "pdd_student.pt"
    teacher = make_fm(cfg, device)
    student = make_pdd(cfg, device)
    load_checkpoint(fm_path, teacher, device)
    load_checkpoint(pdd_path, student, device)
    return teacher, student


def run_alignment_stage(
    cfg: Config,
    device: torch.device,
    output_dir: Path,
    teacher: VelocityMLP,
    base_pdd: VelocityMLP,
    reward_model: CheckerboardDiagonalReward,
) -> VelocityMLP:
    aligned_path = output_dir / "pdd_glass_aligned.pt"
    aligned = make_pdd(cfg, device)

    if cfg.resume_align and aligned_path.exists():
        load_checkpoint(aligned_path, aligned, device)
    else:
        aligned.load_state_dict(copy.deepcopy(base_pdd.state_dict()))

    history = train_alignment(aligned, teacher, reward_model, cfg, device, output_dir)
    save_checkpoint(aligned_path, aligned, cfg, stage="align")
    plot_history(history, output_dir / "align_loss.png", "Reward-dependent GLASS regression loss")
    return aligned


def run_evaluation_bundle(
    cfg: Config,
    device: torch.device,
    output_dir: Path,
    reward_model: CheckerboardDiagonalReward,
    base_pdd: VelocityMLP,
    aligned: Optional[VelocityMLP],
) -> None:
    named: List[Tuple[str, Tensor]] = []

    before_metrics, before_samples = evaluate_model(base_pdd, reward_model, cfg, device)
    write_json(output_dir / "metrics_before.json", before_metrics)
    named.append((f"PDD before\nreward={before_metrics['reward_mean']:.3f}", before_samples))
    print(f"[eval before] {json.dumps(before_metrics, sort_keys=True)}")

    if aligned is not None:
        after_metrics, after_samples = evaluate_model(aligned, reward_model, cfg, device)
        write_json(output_dir / "metrics_after.json", after_metrics)
        named.append((f"GLASS aligned\nreward={after_metrics['reward_mean']:.3f}", after_samples))
        print(f"[eval after]  {json.dumps(after_metrics, sort_keys=True)}")

    plot_sample_comparison(named, output_dir / "sample_comparison.png", cfg)


# -----------------------------------------------------------------------------
# Built-in hyperparameter sweep
# -----------------------------------------------------------------------------


def run_sweep(
    cfg: Config,
    device: torch.device,
    output_dir: Path,
    teacher: VelocityMLP,
    base_pdd: VelocityMLP,
    reward_model: CheckerboardDiagonalReward,
) -> None:
    group_sizes = parse_csv_ints(cfg.sweep_group_sizes)
    gammas = parse_csv_floats(cfg.sweep_gammas)
    families = parse_csv_strings(cfg.sweep_families)
    directions = parse_csv_strings(cfg.sweep_directions)
    s_mins = parse_csv_floats(cfg.sweep_s_mins)
    s_maxs = parse_csv_floats(cfg.sweep_s_maxs)

    combinations = list(itertools.product(group_sizes, gammas, families, directions, s_mins, s_maxs))
    if cfg.sweep_max_trials > 0:
        combinations = combinations[: cfg.sweep_max_trials]
    if not combinations:
        raise ValueError("sweep grid is empty")

    sweep_dir = ensure_dir(output_dir / "sweep")
    results_path = sweep_dir / "results.csv"
    if results_path.exists():
        results_path.unlink()

    base_state = copy.deepcopy(base_pdd.state_dict())
    records: List[Dict[str, object]] = []
    best_reward = -float("inf")
    best_state: Optional[Dict[str, Tensor]] = None
    best_cfg: Optional[Config] = None

    print(f"[sweep] running {len(combinations)} trials")
    for trial_index, (group_size, gamma, family, direction, s_min, s_max) in enumerate(combinations, start=1):
        if cfg.rollout_batch_size % group_size != 0:
            print(
                f"[sweep] skip group_size={group_size}: rollout_batch_size "
                f"{cfg.rollout_batch_size} is not divisible"
            )
            continue
        if not (0 <= s_min <= s_max <= 1):
            print(f"[sweep] skip invalid s range [{s_min}, {s_max}]")
            continue

        trial_cfg = replace(
            cfg,
            stage="align",
            seed=cfg.seed + trial_index,
            group_size=group_size,
            renoise_gamma=gamma,
            renoise_family=family,
            renoise_direction=direction,
            s_min=s_min,
            s_max=s_max,
            align_iterations=cfg.sweep_iterations,
            eval_samples=cfg.sweep_eval_samples,
            checkpoint_every=0,
        )
        seed_everything(trial_cfg.seed)
        trial_name = (
            f"trial_{trial_index:03d}_g{group_size}_gam{gamma:g}_"
            f"{family}_{direction}_s{s_min:g}-{s_max:g}"
        )
        trial_dir = ensure_dir(sweep_dir / trial_name)
        write_json(trial_dir / "config.json", asdict(trial_cfg))

        student = make_pdd(trial_cfg, device)
        student.load_state_dict(copy.deepcopy(base_state))
        train_alignment(
            student,
            teacher,
            reward_model,
            trial_cfg,
            device,
            trial_dir,
            save_intermediate=False,
        )
        metrics, _ = evaluate_model(
            student,
            reward_model,
            trial_cfg,
            device,
            total=trial_cfg.eval_samples,
        )

        record: Dict[str, object] = {
            "trial": trial_index,
            "group_size": group_size,
            "gamma": gamma,
            "family": family,
            "direction": direction,
            "s_min": s_min,
            "s_max": s_max,
            **metrics,
        }
        records.append(record)
        append_csv(results_path, record)
        write_json(trial_dir / "metrics.json", metrics)
        print(f"[sweep {trial_index:03d}] reward_mean={metrics['reward_mean']:.5f} {trial_name}")

        if cfg.sweep_save_all:
            save_checkpoint(trial_dir / "aligned.pt", student, trial_cfg, stage="sweep")

        if metrics["reward_mean"] > best_reward:
            best_reward = metrics["reward_mean"]
            best_state = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
            best_cfg = trial_cfg

        del student
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if not records or best_state is None or best_cfg is None:
        raise RuntimeError("no valid sweep trials were run")

    records.sort(key=lambda x: float(x["reward_mean"]), reverse=True)
    write_json(sweep_dir / "results_sorted.json", records)
    write_json(sweep_dir / "best_config.json", asdict(best_cfg))

    best_model = make_pdd(best_cfg, device)
    best_model.load_state_dict(best_state)
    save_checkpoint(sweep_dir / "best_aligned.pt", best_model, best_cfg, stage="sweep_best")
    print(f"[sweep] best reward_mean={best_reward:.6f}")


# -----------------------------------------------------------------------------
# Internal checks
# -----------------------------------------------------------------------------


def run_internal_checks() -> None:
    """Cheap mathematical checks for endpoint identities and selected heads."""
    print("[test] running internal checks")
    device = torch.device("cpu")
    torch.manual_seed(123)

    teacher = VelocityMLP(hidden_dim=32, is_pdd=False, grid_size=8).to(device).eval()
    pdd = VelocityMLP(hidden_dim=32, is_pdd=True, grid_size=8).to(device).eval()

    batch = 16
    x_1 = torch.randn(batch, 2)
    t = torch.randint(0, 8, (batch,)).float() / 8.0
    eps_t = torch.randn_like(x_1)
    x_t = t[:, None] * x_1 + (1.0 - t)[:, None] * eps_t

    # s=0 must reduce to the pretrained field exactly (up to floating-point error).
    s0 = torch.zeros(batch)
    bar0 = torch.randn_like(x_1)
    glass0, _ = glass_velocity_independent_condot(
        teacher, x_t, t, bar0, s0, x_1, precision=torch.float64
    )
    base = teacher(x_t, t)
    torch.testing.assert_close(glass0, base, atol=2e-5, rtol=2e-5)

    # s=1 must be the ordinary conditional FM target.
    s1 = torch.ones(batch)
    glass1, _ = glass_velocity_independent_condot(
        teacher, x_t, t, x_1, s1, x_1, precision=torch.float64
    )
    conditional = (x_1 - x_t) / (1.0 - t)[:, None]
    torch.testing.assert_close(glass1, conditional, atol=2e-5, rtol=2e-5)

    # Intermediate-s check against a fully analytic Gaussian posterior.  This
    # validates the sufficient-statistic coefficients, not only the endpoints.
    class IsotropicGaussianTeacher(nn.Module):
        def __init__(self, mean: Tensor, variance: float):
            super().__init__()
            self.register_buffer("mean", mean)
            self.variance = float(variance)
            # A zero-sized parameter gives the generic GLASS helper a model dtype.
            self.dtype_anchor = nn.Parameter(torch.empty(0), requires_grad=False)

        def forward(self, x: Tensor, a: Tensor) -> Tensor:
            a = a.reshape(-1)
            sigma = (1.0 - a).clamp_min(1e-8)
            precision = 1.0 / self.variance + (a / sigma).square()
            numerator = self.mean[None, :] / self.variance + (a / sigma.square())[:, None] * x
            denoiser = numerator / precision[:, None]
            return (denoiser - x) / sigma[:, None]

    gaussian_teacher = IsotropicGaussianTeacher(torch.tensor([0.3, -0.2]), variance=1.7)
    t_mid = torch.rand(batch) * 0.8 + 0.05
    s_mid = torch.rand(batch) * 0.8 + 0.05
    z_mid = torch.randn(batch, 2) * math.sqrt(1.7) + torch.tensor([0.3, -0.2])
    xt_mid = t_mid[:, None] * z_mid + (1.0 - t_mid)[:, None] * torch.randn_like(z_mid)
    xs_mid = s_mid[:, None] * z_mid + (1.0 - s_mid)[:, None] * torch.randn_like(z_mid)
    glass_d, _, _ = glass_denoiser_independent_condot(
        gaussian_teacher, xt_mid, t_mid, xs_mid, s_mid, z_mid, precision=torch.float64
    )
    prior_var = 1.7
    prior_mean = torch.tensor([0.3, -0.2])
    sigma_t_mid = 1.0 - t_mid
    sigma_s_mid = 1.0 - s_mid
    posterior_precision = (
        1.0 / prior_var
        + (t_mid / sigma_t_mid).square()
        + (s_mid / sigma_s_mid).square()
    )
    posterior_numerator = (
        prior_mean[None, :] / prior_var
        + (t_mid / sigma_t_mid.square())[:, None] * xt_mid
        + (s_mid / sigma_s_mid.square())[:, None] * xs_mid
    )
    analytic_d = posterior_numerator / posterior_precision[:, None]
    torch.testing.assert_close(glass_d, analytic_d, atol=3e-5, rtol=3e-5)

    # Efficient selected-head evaluation must equal indexing the full output.
    n = torch.randint(0, 8, (batch,))
    full = pdd(x_t, t)
    selected = pdd.velocity_at(x_t, t, n)
    rows = torch.arange(batch)
    torch.testing.assert_close(selected, full[rows, n], atol=1e-6, rtol=1e-6)

    # Check schedule directions explicitly.
    score = torch.tensor([0.0, 1.0])
    low_s_cfg = Config(renoise_direction="high_reward_low_s", s_min=0.0, s_max=1.0)
    high_s_cfg = Config(renoise_direction="high_reward_high_s", s_min=0.0, s_max=1.0)
    s_low = score_to_outer_time(score, low_s_cfg)
    s_high = score_to_outer_time(score, high_s_cfg)
    assert s_low[1] < s_low[0], "high_reward_low_s must decrease s with reward"
    assert s_high[1] > s_high[0], "high_reward_high_s must increase s with reward"

    # One complete alignment loss should be finite and backpropagate.
    cfg = make_preset_config("smoke")
    reward_model = CheckerboardDiagonalReward().to(device)
    batch_obj = collect_rewarded_rollouts(pdd, reward_model, cfg, device)
    pdd.train()
    loss, stats = glass_alignment_loss(pdd, teacher, batch_obj, cfg)
    assert torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None for p in pdd.parameters())
    print(f"[test] all checks passed; example loss={loss.item():.6g}, s_mean={stats['s_mean']:.3f}")


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------


def main() -> None:
    cfg = parse_config()
    validate_config(cfg)

    if cfg.num_threads > 0:
        torch.set_num_threads(cfg.num_threads)
    seed_everything(cfg.seed)
    device = resolve_device(cfg.device)
    output_dir = ensure_dir(Path(cfg.output_dir))
    write_json(output_dir / "config.json", asdict(cfg))

    print(f"[setup] device={device}, torch={torch.__version__}, preset={cfg.preset}, stage={cfg.stage}")
    print(
        f"[setup] hidden={cfg.hidden_dim}, grid={cfg.grid_size}, "
        f"rollout_batch={cfg.rollout_batch_size}, group={cfg.group_size}"
    )

    if cfg.stage == "test":
        run_internal_checks()
        return

    reward_model = CheckerboardDiagonalReward(
        sigma=cfg.reward_sigma,
        restrict_to_checkerboard=cfg.restrict_reward_to_checkerboard,
    ).to(device)
    plot_reward_landscape(reward_model, output_dir / "reward_landscape.png", cfg, device)
    plot_renoise_curve(cfg, output_dir / "renoise_curve.png")

    fm_path = output_dir / "fm_teacher.pt"
    pdd_path = output_dir / "pdd_student.pt"
    aligned_path = output_dir / "pdd_glass_aligned.pt"

    if cfg.stage == "fm":
        model = make_fm(cfg, device)
        history = train_fm(model, cfg, device, output_dir)
        save_checkpoint(fm_path, model, cfg, stage="fm")
        plot_history(history, output_dir / "fm_loss.png", "Flow-matching teacher loss")
        return

    if cfg.stage == "pdd":
        teacher = make_fm(cfg, device)
        load_checkpoint(fm_path, teacher, device)
        student = make_pdd(cfg, device)
        initialize_pdd_from_fm(student, teacher)
        history = train_pdd(student, teacher, cfg, device, output_dir)
        save_checkpoint(pdd_path, student, cfg, stage="pdd")
        plot_history(history, output_dir / "pdd_loss.png", "PDD distillation loss")
        return

    if cfg.stage == "all":
        teacher = load_or_train_fm(cfg, device, output_dir)
        base_pdd = load_or_train_pdd(cfg, device, output_dir, teacher)
        aligned = run_alignment_stage(
            cfg, device, output_dir, teacher, base_pdd, reward_model
        )
        run_evaluation_bundle(cfg, device, output_dir, reward_model, base_pdd, aligned)
        return

    # Remaining stages require existing FM and PDD checkpoints.
    teacher, base_pdd = load_required_models(cfg, device, output_dir)

    if cfg.stage == "align":
        aligned = run_alignment_stage(
            cfg, device, output_dir, teacher, base_pdd, reward_model
        )
        run_evaluation_bundle(cfg, device, output_dir, reward_model, base_pdd, aligned)
        return

    if cfg.stage == "eval":
        aligned: Optional[VelocityMLP] = None
        if aligned_path.exists():
            aligned = make_pdd(cfg, device)
            load_checkpoint(aligned_path, aligned, device)
        run_evaluation_bundle(cfg, device, output_dir, reward_model, base_pdd, aligned)
        return

    if cfg.stage == "sweep":
        run_sweep(cfg, device, output_dir, teacher, base_pdd, reward_model)
        return

    raise RuntimeError(f"unhandled stage: {cfg.stage}")


if __name__ == "__main__":
    main()
