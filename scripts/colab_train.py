#!/usr/bin/env python3
"""
Poker Arena — Modular Google Colab GPU Training & Promotion Pipeline

Stages (runnable via --stage):
  1. preflop : Exact 169-class HU + 6-Max DCFR+ table (checkpoints/preflop_mccfr.json)
  2. river   : ReBeL RiverValueNet (16 -> 64 -> 32 -> 1) via C++ DCFR + PyTorch GPU
  3. turn    : ReBeL TurnValueNet  (16 -> 64 -> 32 -> 1) via recursive C++ Turn DCFR + PyTorch GPU
  4. range   : ActionLikelihoodNet (18 -> 64 -> 32 -> 5) with temperature calibration on GPU
  5. psro    : Scaled PSRO Twin-Q Portfolio (64 -> 128 -> 64 -> 6) with preflop KL regularization
  6. gates   : Backup Phase-4, run npm test/lint/build, latency, HU dup, 6-max arena, 12-adv gauntlet
  all        : Runs stages 1 -> 6 in dependency order (with Drive caching & resume)
"""

from __future__ import annotations

import argparse
from datetime import datetime
import gc
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
from torch.utils.data import DataLoader as _OrigDataLoader, TensorDataset

sys.stdout.reconfigure(line_buffering=True)


class DataLoader:
    def __init__(self, dataset, batch_size=4096, shuffle=True, drop_last=False, **kwargs):
        if not isinstance(dataset, TensorDataset):
            self._fallback = _OrigDataLoader(
                dataset, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last, **kwargs
            )
            return
        self._fallback = None
        tensors = dataset.tensors
        total_bytes = sum(t.numel() * t.element_size() for t in tensors)
        use_gpu = False
        if torch.cuda.is_available():
            free_bytes, _ = torch.cuda.mem_get_info()
            use_gpu = total_bytes < int(free_bytes * 0.65)
        if use_gpu:
            dev = torch.device("cuda")
            self.tensors = tuple(t.to(dev, non_blocking=True) for t in tensors)
            self.idx_device = dev
        else:
            self.tensors = tuple(tensors)
            self.idx_device = torch.device("cpu")
        self.n = self.tensors[0].shape[0]
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last

    def __len__(self):
        if self._fallback is not None:
            return len(self._fallback)
        if self.drop_last:
            return self.n // self.batch_size
        return (self.n + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        if self._fallback is not None:
            yield from self._fallback
            return
        limit = (self.n // self.batch_size) * self.batch_size if self.drop_last else self.n
        if self.shuffle:
            perm = torch.randperm(self.n, device=self.idx_device)
            for start in range(0, limit, self.batch_size):
                idx = perm[start : start + self.batch_size]
                yield tuple(t[idx] for t in self.tensors)
        else:
            for start in range(0, limit, self.batch_size):
                yield tuple(t[start : start + self.batch_size] for t in self.tensors)


PRESETS: dict[str, dict[str, Any]] = {
    "smoke": {
        "preflop_iters": 400,
        "preflop_rollouts": 40,
        "river_subgames": 800,
        "river_iters": 50,
        "river_epochs": 12,
        "turn_subgames": 300,
        "turn_iters": 12,
        "turn_epochs": 14,
        "range_samples": 40_000,
        "range_epochs": 12,
        "psro_gens": 2,
        "psro_hands_per_gen": 4_000,
        "psro_oracle_hands": 800,
        "psro_eval_hands": 400,
        "psro_epochs": 10,
        "gate_hu_hands": 400,
        "gate_arena_hands": 600,
        "gate_adv_hands": 300,
        "gate_sweep_hands": 400,
    },
    "balanced": {
        "preflop_iters": 5_000,
        "preflop_rollouts": 400,
        "river_subgames": 25_000,
        "river_iters": 90,
        "river_epochs": 28,
        "turn_subgames": 10_000,
        "turn_iters": 16,
        "turn_epochs": 30,
        "range_samples": 500_000,
        "range_epochs": 24,
        "psro_gens": 5,
        "psro_hands_per_gen": 36_000,
        "psro_oracle_hands": 3_000,
        "psro_eval_hands": 1_400,
        "psro_epochs": 22,
        "gate_hu_hands": 2_000,
        "gate_arena_hands": 2_400,
        "gate_adv_hands": 1_000,
        "gate_sweep_hands": 1_200,
    },
    "max": {
        "preflop_iters": 12_000,
        "preflop_rollouts": 1_500,
        "river_subgames": 100_000,
        "river_iters": 110,
        "river_epochs": 32,
        "turn_subgames": 30_000,
        "turn_iters": 18,
        "turn_epochs": 36,
        "range_samples": 2_000_000,
        "range_epochs": 28,
        "psro_gens": 6,
        "psro_hands_per_gen": 80_000,
        "psro_oracle_hands": 5_000,
        "psro_eval_hands": 1_800,
        "psro_epochs": 24,
        "gate_hu_hands": 3_000,
        "gate_arena_hands": 3_600,
        "gate_adv_hands": 1_200,
        "gate_sweep_hands": 1_600,
    },
    "overnight": {
        "preflop_iters": 6_000,
        "preflop_rollouts": 500,
        "river_subgames": 12_000,
        "river_iters": 80,
        "river_epochs": 22,
        "turn_subgames": 5_500,
        "turn_iters": 14,
        "turn_epochs": 24,
        "range_samples": 600_000,
        "range_epochs": 24,
        "psro_gens": 5,
        "psro_hands_per_gen": 24_000,
        "psro_oracle_hands": 2_000,
        "psro_eval_hands": 1_200,
        "psro_epochs": 22,
        "gate_hu_hands": 4_000,
        "gate_arena_hands": 3_000,
        "gate_adv_hands": 1_000,
        "gate_sweep_hands": 1_000,
    },
}


class RuntimeBudgetExceeded(Exception):
    pass


def check_runtime_budget(start_time: float | None, max_runtime_min: float) -> None:
    if start_time is None or max_runtime_min <= 0:
        return
    elapsed_min = (time.time() - start_time) / 60.0
    if elapsed_min >= max_runtime_min:
        raise RuntimeBudgetExceeded(
            f"Elapsed {elapsed_min:.1f} min reached --max-runtime-min={max_runtime_min:.1f}"
        )


def run_cmd(
    cmd: list[str],
    cwd: Path,
    check: bool = True,
    env: dict[str, str | None] | None = None,
    timeout_sec: int = 3600,
) -> subprocess.CompletedProcess:
    exe = shutil.which(cmd[0]) or cmd[0]
    merged_env = os.environ.copy()
    merged_env.pop("POKER_CHECKPOINT_DIR", None)
    if env:
        for k, v in env.items():
            if v is None:
                merged_env.pop(k, None)
            else:
                merged_env[k] = v
    print(f"\n$ {' '.join(cmd)}")
    return subprocess.run(
        [exe, *cmd[1:]],
        cwd=str(cwd),
        check=check,
        env=merged_env,
        timeout=timeout_sec,
    )


def atomic_write_bytes(dst: Path, data: bytes) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f"{dst.name}.tmp.{os.getpid()}"
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, dst)


def atomic_write_text(dst: Path, text: str) -> None:
    atomic_write_bytes(dst, text.encode("utf-8"))


def atomic_copy_json(src: Path, dst: Path) -> None:
    atomic_write_bytes(dst, src.read_bytes())


def close_memmap(mm: np.memmap | None) -> None:
    if mm is not None:
        try:
            if getattr(mm, "_mmap", None) is not None:
                mm._mmap.close()
        finally:
            del mm
    gc.collect()


def build_block_split(n: int, seed: int) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Partition [0, n) into contiguous subgame-safe blocks for train/val split."""
    if n < 2:
        raise ValueError(f"Dataset too small to split (n={n} < 2)")
    target_block = min(65536, max(4096, n // 128))
    block_rows = max(1, min(target_block, n // 16 if n >= 32 else max(1, n // 2)))
    blocks = [(s, min(s + block_rows, n)) for s in range(0, n, block_rows)]

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(blocks))
    val_budget = min(int(n * 0.08), 300_000)
    val_indices: list[int] = []
    val_n = 0
    if len(blocks) > 1:
        first_idx = int(perm[0])
        val_indices.append(first_idx)
        val_n += blocks[first_idx][1] - blocks[first_idx][0]
        for idx in perm[1:]:
            b_idx = int(idx)
            b_len = blocks[b_idx][1] - blocks[b_idx][0]
            if val_n + b_len <= val_budget and len(val_indices) < len(blocks) - 1:
                val_indices.append(b_idx)
                val_n += b_len

    val_set = set(val_indices)
    val_blocks = [blocks[i] for i in range(len(blocks)) if i in val_set]
    train_blocks = [blocks[i] for i in range(len(blocks)) if i not in val_set]
    return train_blocks, val_blocks


def round_list(arr: np.ndarray, decimals: int = 5) -> list[float]:
    return [round(float(v), decimals) for v in arr.reshape(-1)]


def load_status(status_path: Path) -> dict[str, Any]:
    if status_path.exists():
        return json.loads(status_path.read_text(encoding="utf-8"))
    return {"completed_evals": {}, "decisions": {}, "metrics": {}, "psro_completed": {}}


def save_status(status_path: Path, status: dict[str, Any]) -> None:
    atomic_write_text(status_path, json.dumps(status, indent=2))


def ensure_native_addon(repo_dir: Path) -> None:
    native_dir = repo_dir / "server" / "bot" / "native"
    addon_src = native_dir / "dcfr_addon.cc"

    if sys.platform == "win32":
        import platform
        arch = "arm64" if platform.machine().lower() in ("arm64", "aarch64") else "x64"
        win_addon = native_dir / f"dcfr_addon.win32-{arch}.node"
        if win_addon.exists():
            return
        print(f"Building Windows native C++ DCFR addon -> {win_addon.name} ...")
        run_cmd(
            ["powershell", "-ExecutionPolicy", "Bypass", "-File", str(repo_dir / "scripts" / "build_native.ps1")],
            cwd=repo_dir,
        )
        if not win_addon.exists():
            raise RuntimeError(f"Expected Windows native addon not produced at {win_addon}")
        return

    if sys.platform != "linux":
        print(f"Unsupported OS ({sys.platform}) for native addon build; keeping existing dcfr_addon.node")
        return

    import platform
    arch = "arm64" if platform.machine().lower() in ("arm64", "aarch64") else "x64"
    addon_arch_out = native_dir / f"dcfr_addon.linux-{arch}.node"
    addon_out = native_dir / "dcfr_addon.node"

    node_inc = subprocess.check_output(
        [
            "node",
            "-e",
            "const p=require('path'),fs=require('fs');"
            "const c=[p.join(process.execPath,'../../include/node'),'/usr/include/node','/usr/local/include/node'];"
            "console.log(c.find(d=>fs.existsSync(p.join(d,'node_api.h')))||c[0]);",
        ],
        text=True,
    ).strip()

    if not Path(node_inc, "node_api.h").exists():
        raise RuntimeError(
            f"node_api.h not found in {node_inc}. Install Node.js headers or use Node 20/22 official binary."
        )

    print(f"Compiling Linux native C++ DCFR addon using headers at {node_inc} ...")
    run_cmd(
        [
            "g++",
            "-O3",
            "-march=native",
            "-fno-math-errno",
            "-funroll-loops",
            "-shared",
            "-fPIC",
            "-std=c++17",
            f"-I{node_inc}",
            str(addon_src),
            "-o",
            str(addon_arch_out),
        ],
        cwd=repo_dir,
    )
    shutil.copy2(addon_arch_out, addon_out)


class ValueMLP(nn.Module):
    def __init__(self, in_dim: int = 16, h1: int = 64, h2: int = 32):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, h1)
        self.fc2 = nn.Linear(h1, h2)
        self.fc3 = nn.Linear(h2, 1)
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.xavier_uniform_(self.fc3.weight, gain=0.2)
        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.fc2.bias)
        nn.init.zeros_(self.fc3.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.tanh(self.fc1(x))
        h = torch.tanh(self.fc2(h))
        return self.fc3(h).squeeze(-1)


class RangeMLP(nn.Module):
    def __init__(self, in_dim: int = 18, h1: int = 64, h2: int = 32, out_dim: int = 5):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, h1)
        self.fc2 = nn.Linear(h1, h2)
        self.fc3 = nn.Linear(h2, out_dim)
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.xavier_uniform_(self.fc3.weight, gain=0.5)
        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.fc2.bias)
        nn.init.zeros_(self.fc3.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.tanh(self.fc1(x))
        h = torch.tanh(self.fc2(h))
        return self.fc3(h)


class PolicyQMLP(nn.Module):
    def __init__(self, in_dim: int = 64, h1: int = 128, h2: int = 64, act_dim: int = 6):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, h1)
        self.fc2 = nn.Linear(h1, h2)
        self.fcQ = nn.Linear(h2, act_dim)
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.xavier_uniform_(self.fcQ.weight, gain=0.4)
        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.fc2.bias)
        nn.init.zeros_(self.fcQ.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.tanh(self.fc1(x))
        h = torch.tanh(self.fc2(h))
        return self.fcQ(h)


def train_value_net(
    bin_path: Path,
    out_json: Path,
    subgames: int,
    h1: int,
    h2: int,
    epochs: int,
    device: torch.device,
    batch_size: int = 4096,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
    seed: int = 211,
) -> dict[str, float]:
    assert h1 <= 64 and h2 <= 64, "FlatValueNet C++ stack buffers require h1 <= 64 and h2 <= 64"
    cols = 18
    n = bin_path.stat().st_size // (cols * 4)
    if n < 2:
        raise ValueError(f"ValueNet dataset too small: {bin_path} (n={n})")

    mm: np.memmap | None = None
    try:
        mm = np.memmap(bin_path, dtype=np.float32, mode="r", shape=(n, cols))
        train_blocks, val_blocks = build_block_split(n, seed)

        x_val = torch.from_numpy(np.concatenate([np.array(mm[s:e, :16], copy=True) for s, e in val_blocks], axis=0)).to(device)
        y_val = torch.from_numpy(np.concatenate([np.array(mm[s:e, 16], copy=True) for s, e in val_blocks], axis=0)).to(device)
        w_val = torch.from_numpy(np.concatenate([np.array(mm[s:e, 17], copy=True) for s, e in val_blocks], axis=0)).to(device)

        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        model = ValueMLP(16, h1, h2).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.08)

        base_mae = float((w_val * torch.abs(y_val)).sum() / torch.clamp(w_val.sum(), min=1e-6))
        best_mae = float("inf")
        best_state: dict[str, torch.Tensor] | None = None
        max_chunk_rows = 1_500_000

        for ep in range(1, epochs + 1):
            model.train()
            block_perm = rng.permutation(len(train_blocks))
            chunk_blocks: list[tuple[int, int]] = []
            chunk_rows = 0

            def run_super_chunk(c_blocks: list[tuple[int, int]]) -> None:
                if not c_blocks:
                    return
                x_c = torch.from_numpy(np.concatenate([np.array(mm[s:e, :16], copy=True) for s, e in c_blocks], axis=0))
                y_c = torch.from_numpy(np.concatenate([np.array(mm[s:e, 16], copy=True) for s, e in c_blocks], axis=0))
                w_c = torch.from_numpy(np.concatenate([np.array(mm[s:e, 17], copy=True) for s, e in c_blocks], axis=0))
                c_perm = torch.randperm(x_c.shape[0])
                for start in range(0, x_c.shape[0], batch_size):
                    idx = c_perm[start : start + batch_size]
                    xb = x_c[idx].to(device, non_blocking=True)
                    yb = y_c[idx].to(device, non_blocking=True)
                    wb = w_c[idx].to(device, non_blocking=True)
                    pred = model(xb)
                    loss_vec = F.smooth_l1_loss(pred, yb, beta=0.18, reduction="none")
                    loss = (loss_vec * wb).sum() / torch.clamp(wb.sum(), min=1e-6)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                del x_c, y_c, w_c, c_perm
                gc.collect()

            for b_idx in block_perm:
                blk = train_blocks[int(b_idx)]
                b_len = blk[1] - blk[0]
                if chunk_blocks and chunk_rows + b_len > max_chunk_rows:
                    run_super_chunk(chunk_blocks)
                    chunk_blocks = []
                    chunk_rows = 0
                chunk_blocks.append(blk)
                chunk_rows += b_len
            run_super_chunk(chunk_blocks)
            sched.step()

            model.eval()
            with torch.no_grad():
                vpred = torch.clamp(model(x_val), -0.85, 0.85)
                vmae = float((w_val * torch.abs(vpred - y_val)).sum() / torch.clamp(w_val.sum(), min=1e-6))
            if vmae < best_mae:
                best_mae = vmae
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if ep == 1 or ep % 5 == 0 or ep == epochs:
                print(f"  epoch {ep:02d}/{epochs} | val_mae={vmae:.5f} pot (baseline={base_mae:.5f})")
    finally:
        close_memmap(mm)

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    payload = {
        "version": 1,
        "inDim": 16,
        "h1Dim": h1,
        "h2Dim": h2,
        "w1": round_list(model.fc1.weight.detach().cpu().numpy()),
        "b1": round_list(model.fc1.bias.detach().cpu().numpy()),
        "w2": round_list(model.fc2.weight.detach().cpu().numpy()),
        "b2": round_list(model.fc2.bias.detach().cpu().numpy()),
        "w3": round_list(model.fc3.weight.detach().cpu().numpy()),
        "b3": round(float(model.fc3.bias.detach().cpu().item()), 5),
        "meta": {
            "subgames": int(subgames),
            "samples": int(n),
            "valMaePot": round(best_mae, 5),
            "baselineShowdownMaePot": round(base_mae, 5),
        },
    }
    atomic_write_text(out_json, json.dumps(payload))
    print(f"Exported ValueNet ({h1}->{h2}) -> {out_json} | best val MAE={best_mae:.5f}")
    return {"samples": float(n), "valMaePot": best_mae, "baselineMaePot": base_mae}


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    confs = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    accs = (preds == labels).astype(np.float64)
    ece = 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    for b in range(n_bins):
        mask = (confs > bins[b]) & (confs <= bins[b + 1])
        if mask.any():
            ece += (mask.mean()) * abs(accs[mask].mean() - confs[mask].mean())
    return float(ece)


def train_range_model(
    bin_path: Path,
    out_json: Path,
    h1: int,
    h2: int,
    epochs: int,
    device: torch.device,
    batch_size: int = 4096,
    lr: float = 3.5e-3,
    seed: int = 77,
) -> dict[str, float]:
    cols = 19
    n = bin_path.stat().st_size // (cols * 4)
    if n < 2:
        raise ValueError(f"Range dataset too small: {bin_path} (n={n})")

    mm: np.memmap | None = None
    try:
        mm = np.memmap(bin_path, dtype=np.float32, mode="r", shape=(n, cols))
        train_blocks, val_blocks = build_block_split(n, seed)

        x_val = torch.from_numpy(np.concatenate([np.array(mm[s:e, :18], copy=True) for s, e in val_blocks], axis=0)).to(device)
        y_val = torch.from_numpy(np.concatenate([np.array(mm[s:e, 18], copy=True).astype(np.int64) for s, e in val_blocks], axis=0)).to(device)

        counts = np.zeros(5, dtype=np.float64)
        for s, e in train_blocks:
            counts += np.bincount(mm[s:e, 18].astype(np.int64), minlength=5)
        inv_sqrt = np.sqrt(counts.sum() / np.maximum(1.0, counts))
        inv_sqrt = np.clip(inv_sqrt / inv_sqrt.mean(), 0.5, 2.5)
        cls_weights = torch.tensor(inv_sqrt, dtype=torch.float32, device=device)

        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        model = RangeMLP(18, h1, h2, 5).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.08)

        best_ce = float("inf")
        best_state: dict[str, torch.Tensor] | None = None
        max_chunk_rows = 1_500_000

        for ep in range(1, epochs + 1):
            model.train()
            block_perm = rng.permutation(len(train_blocks))
            chunk_blocks: list[tuple[int, int]] = []
            chunk_rows = 0

            def run_super_chunk(c_blocks: list[tuple[int, int]]) -> None:
                if not c_blocks:
                    return
                x_c = torch.from_numpy(np.concatenate([np.array(mm[s:e, :18], copy=True) for s, e in c_blocks], axis=0))
                y_c = torch.from_numpy(np.concatenate([np.array(mm[s:e, 18], copy=True).astype(np.int64) for s, e in c_blocks], axis=0))
                c_perm = torch.randperm(x_c.shape[0])
                for start in range(0, x_c.shape[0], batch_size):
                    idx = c_perm[start : start + batch_size]
                    xb = x_c[idx].to(device, non_blocking=True)
                    yb = y_c[idx].to(device, non_blocking=True)
                    logits = model(xb)
                    loss = F.cross_entropy(logits, yb, weight=cls_weights, label_smoothing=0.015)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                del x_c, y_c, c_perm
                gc.collect()

            for b_idx in block_perm:
                blk = train_blocks[int(b_idx)]
                b_len = blk[1] - blk[0]
                if chunk_blocks and chunk_rows + b_len > max_chunk_rows:
                    run_super_chunk(chunk_blocks)
                    chunk_blocks = []
                    chunk_rows = 0
                chunk_blocks.append(blk)
                chunk_rows += b_len
            run_super_chunk(chunk_blocks)
            sched.step()

            model.eval()
            with torch.no_grad():
                vlogits = model(x_val)
                vce = float(F.cross_entropy(vlogits, y_val))
                vacc = float((vlogits.argmax(dim=-1) == y_val).float().mean())
            if vce < best_ce:
                best_ce = vce
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if ep == 1 or ep % 5 == 0 or ep == epochs:
                print(f"  epoch {ep:02d}/{epochs} | val_CE={vce:.4f} | val_acc={vacc * 100:.2f}%")
    finally:
        close_memmap(mm)

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        val_logits = model(x_val)
        best_temp = 1.0
        best_nll = float(F.cross_entropy(val_logits, y_val))
        for t in np.linspace(0.75, 2.0, 51):
            nll = float(F.cross_entropy(val_logits / float(t), y_val))
            if nll < best_nll:
                best_nll = nll
                best_temp = float(t)
        cal_probs = torch.softmax(val_logits / best_temp, dim=-1).cpu().numpy()
        val_acc = float((cal_probs.argmax(axis=1) == y_val.cpu().numpy()).mean())
        val_ece = compute_ece(cal_probs, y_val.cpu().numpy())

    with torch.no_grad():
        model.fc3.weight.div_(best_temp)
        model.fc3.bias.div_(best_temp)

    payload = {
        "version": 1,
        "inDim": 18,
        "h1Dim": h1,
        "h2Dim": h2,
        "outDim": 5,
        "w1": round_list(model.fc1.weight.detach().cpu().numpy()),
        "b1": round_list(model.fc1.bias.detach().cpu().numpy()),
        "w2": round_list(model.fc2.weight.detach().cpu().numpy()),
        "b2": round_list(model.fc2.bias.detach().cpu().numpy()),
        "w3": round_list(model.fc3.weight.detach().cpu().numpy()),
        "b3": round_list(model.fc3.bias.detach().cpu().numpy()),
        "meta": {
            "samples": int(n),
            "valCrossEntropy": round(best_nll, 5),
            "valAccuracy": round(val_acc, 5),
            "valEce": round(val_ece, 5),
            "temperature": round(best_temp, 4),
        },
    }
    atomic_write_text(out_json, json.dumps(payload))
    print(
        f"Exported RangeModel -> {out_json} | CE={best_nll:.4f} | acc={val_acc * 100:.2f}% | ECE={val_ece:.4f} | T={best_temp:.3f}"
    )
    return {"samples": float(n), "valCrossEntropy": best_nll, "valAccuracy": val_acc, "valEce": val_ece}


def train_psro_single_q(
    data: np.ndarray,
    h1: int,
    h2: int,
    epochs: int,
    device: torch.device,
    seed: int,
    batch_size: int = 2048,
    lr_start: float = 2.4e-3,
    kl_weight: float = 0.25,
    kl_tau: float = 0.28,
) -> tuple[dict[str, Any], float]:
    x_np = data[:, :64]
    mask_np = data[:, 64:70]
    targ_np = data[:, 70:76]
    w_np = data[:, 76]
    has_pf_np = data[:, 77]
    pf_np = data[:, 78:84]

    ds = TensorDataset(
        torch.from_numpy(x_np.copy()),
        torch.from_numpy(mask_np.copy()),
        torch.from_numpy(targ_np.copy()),
        torch.from_numpy(w_np.copy()),
        torch.from_numpy(has_pf_np.copy()),
        torch.from_numpy(pf_np.copy()),
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)

    torch.manual_seed(seed)
    model = PolicyQMLP(64, h1, h2, 6).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr_start, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=1.5e-4)

    last_loss = 0.0
    for ep in range(1, epochs + 1):
        model.train()
        ep_loss = 0.0
        steps = 0
        for xb, mb, tb, wb, hpf, pfb in loader:
            xb = xb.to(device, non_blocking=True)
            mb = mb.to(device, non_blocking=True)
            tb = tb.to(device, non_blocking=True)
            wb = wb.to(device, non_blocking=True)
            hpf = hpf.to(device, non_blocking=True)
            pfb = pfb.to(device, non_blocking=True)

            q = model(xb)
            act_mask = mb[:, 1:]
            active_cnt = torch.clamp(act_mask.sum(dim=-1, keepdim=True), min=1.0)
            huber = F.smooth_l1_loss(q[:, 1:], tb[:, 1:], beta=4.0, reduction="none") * act_mask
            q_loss = ((huber.sum(dim=-1, keepdim=True) / active_cnt).squeeze(-1) * wb).mean()
            fold_anchor = 0.05 * (q[:, 0] ** 2 * mb[:, 0]).mean()

            loss = q_loss + fold_anchor
            if kl_weight > 0 and hpf.sum() > 0:
                pf_mask = hpf > 0.5
                q_pf = q[pf_mask]
                m_pf = mb[pf_mask]
                p_tgt = pfb[pf_mask]
                masked_logits = (q_pf / kl_tau).masked_fill(m_pf < 0.5, -1e9)
                log_p = F.log_softmax(masked_logits, dim=-1)
                p_tgt_norm = p_tgt * m_pf
                p_tgt_norm = p_tgt_norm / torch.clamp(p_tgt_norm.sum(dim=-1, keepdim=True), min=1e-8)
                kl = -(p_tgt_norm * torch.where(m_pf > 0.5, log_p, torch.zeros_like(log_p))).sum(dim=-1)
                loss = loss + kl_weight * kl.mean()

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

            ep_loss += float(loss.item())
            steps += 1
        sched.step()
        last_loss = ep_loss / max(1, steps)

    model.eval()
    weights = {
        "w1": round_list(model.fc1.weight.detach().cpu().numpy()),
        "b1": round_list(model.fc1.bias.detach().cpu().numpy()),
        "w2": round_list(model.fc2.weight.detach().cpu().numpy()),
        "b2": round_list(model.fc2.bias.detach().cpu().numpy()),
        "wQ": round_list(model.fcQ.weight.detach().cpu().numpy()),
        "bQ": round_list(model.fcQ.bias.detach().cpu().numpy()),
    }
    return weights, last_loss


def load_psro_bin_slice(bin_path: Path, cols: int = 84, max_tail: int | None = None) -> tuple[np.ndarray, int]:
    fn = bin_path.stat().st_size // (cols * 4)
    if fn <= 0:
        return np.empty((0, cols), dtype=np.float32), 0
    mm: np.memmap | None = None
    try:
        mm = np.memmap(bin_path, dtype=np.float32, mode="r", shape=(fn, cols))
        if max_tail is not None and max_tail < fn:
            arr = np.array(mm[-max_tail:], copy=True)
        else:
            arr = np.array(mm, copy=True)
        return arr, fn
    finally:
        close_memmap(mm)


def run_psro_pipeline(
    repo_dir: Path,
    run_dir: Path,
    cand_dir: Path,
    cfg: dict[str, Any],
    workers: int,
    device: torch.device,
    seed: int,
    psro_target: str = "6max",
    resume: bool = False,
    keep_data: bool = False,
    start_time: float | None = None,
    max_runtime_min: float = 0.0,
) -> dict[str, Any]:
    psro_dir = run_dir / f"psro_{psro_target}"
    if not resume:
        shutil.rmtree(psro_dir, ignore_errors=True)
    psro_dir.mkdir(parents=True, exist_ok=True)
    candidates_file = psro_dir / "candidates.json"
    oracles_file = psro_dir / "oracles.json"
    cur_portfolio_file = psro_dir / "current_portfolio.json"
    psro_state_file = psro_dir / "psro_state.json"
    preflop_path = repo_dir / "checkpoints" / "preflop_mccfr.json"

    candidates: list[dict[str, Any]] = []
    oracles: list[dict[str, Any]] = []
    replay: np.ndarray | None = None
    total_states = 0
    gens = int(cfg["psro_gens"])
    h1, h2 = 128, 64
    cols = 84

    expected_psro_cfg = {
        "psro_target": psro_target,
        "psro_gens": gens,
        "psro_hands_per_gen": int(cfg["psro_hands_per_gen"]),
        "psro_eval_hands": int(cfg["psro_eval_hands"]),
        "psro_epochs": int(cfg["psro_epochs"]),
        "seed": int(seed),
    }

    def run_psro_eval_step(eval_gen: int) -> None:
        eval_hands = (
            int(cfg["psro_eval_hands"])
            if eval_gen >= gens
            else max(600, int(cfg["psro_eval_hands"] * 0.6))
        )
        eval_cmd = [
            "npx",
            "tsx",
            "server/bot/colabDataGen.ts",
            "--task",
            "psro-eval",
            "--psro-target",
            psro_target,
            "--candidates",
            str(candidates_file),
            "--hands",
            str(eval_hands),
            "--states",
            str(total_states),
            "--seed",
            str(seed + eval_gen * 13),
            "--out",
            str(cur_portfolio_file),
        ]
        if oracles_file.exists():
            eval_cmd += ["--oracles", str(oracles_file)]
        run_cmd(eval_cmd, cwd=repo_dir)
        atomic_write_text(
            psro_state_file,
            json.dumps({**expected_psro_cfg, "completed_eval_gen": eval_gen}, indent=2),
        )

    start_gen = 1
    if resume and candidates_file.exists():
        completed_eval_gen = 0
        if psro_state_file.exists():
            saved_state = json.loads(psro_state_file.read_text(encoding="utf-8"))
            for k, v in expected_psro_cfg.items():
                if saved_state.get(k) != v:
                    raise ValueError(
                        f"PSRO resume config mismatch for '{k}': saved={saved_state.get(k)!r} != active={v!r}"
                    )
            completed_eval_gen = int(saved_state.get("completed_eval_gen", 0))
        candidates = json.loads(candidates_file.read_text(encoding="utf-8"))
        if oracles_file.exists():
            oracles = json.loads(oracles_file.read_text(encoding="utf-8"))
        for g in range(1, len(candidates) + 1):
            g_bin = psro_dir / f"psro_gen{g}.bin"
            if g_bin.exists():
                fr, fn = load_psro_bin_slice(g_bin, cols)
                total_states += fn
                replay = fr if replay is None else np.concatenate([replay[-min(len(replay), int(fn * 0.35)):], fr], axis=0)
        n_cands = len(candidates)
        cur_port_gens = 0
        if cur_portfolio_file.exists():
            try:
                cur_port_gens = int(
                    json.loads(cur_portfolio_file.read_text(encoding="utf-8")).get("meta", {}).get("generations", 0)
                )
            except Exception:
                cur_port_gens = 0
        if n_cands > 0 and (completed_eval_gen < n_cands or cur_port_gens < n_cands):
            print(f"Resuming incomplete psro-eval for {n_cands} candidates...")
            run_psro_eval_step(n_cands)
        start_gen = n_cands + 1
        print(f"Resuming PSRO ({psro_target}) from generation {start_gen}/{gens} (loaded {n_cands} candidates)")

    for gen in range(start_gen, gens + 1):
        check_runtime_budget(start_time, max_runtime_min)
        t0 = time.time()
        if gen >= 2 and cur_portfolio_file.exists():
            oracle_out = psro_dir / f"oracle_gen{gen}.json"
            if not (resume and oracle_out.exists()):
                run_cmd(
                    [
                        "npx",
                        "tsx",
                        "server/bot/colabDataGen.ts",
                        "--task",
                        "psro-oracle",
                        "--psro-target",
                        psro_target,
                        "--portfolio",
                        str(cur_portfolio_file),
                        "--hands",
                        str(cfg["psro_oracle_hands"]),
                        "--seed",
                        str(seed + gen * 197),
                        "--out",
                        str(oracle_out),
                    ],
                    cwd=repo_dir,
                )
            oracles.append(json.loads(oracle_out.read_text(encoding="utf-8")))
            if len(oracles) > 5:
                oracles.pop(0)
            atomic_write_text(oracles_file, json.dumps(oracles))

        gen_bin = psro_dir / f"psro_gen{gen}.bin"
        if not (resume and gen_bin.exists() and (psro_dir / f"psro_gen{gen}.bin.meta.json").exists()):
            collect_cmd = [
                "npx",
                "tsx",
                "server/bot/colabDataGen.ts",
                "--task",
                "psro-collect",
                "--psro-target",
                psro_target,
                "--gen",
                str(gen),
                "--hands",
                str(cfg["psro_hands_per_gen"]),
                "--workers",
                str(workers),
                "--preflop",
                str(preflop_path),
                "--seed",
                str(seed + gen * 409),
                "--out",
                str(gen_bin),
            ]
            if cur_portfolio_file.exists():
                collect_cmd += ["--portfolio", str(cur_portfolio_file)]
            if oracles_file.exists():
                collect_cmd += ["--oracles", str(oracles_file)]
            run_cmd(collect_cmd, cwd=repo_dir)

        fresh, fresh_n = load_psro_bin_slice(gen_bin, cols)
        total_states += fresh_n

        if replay is None:
            replay = fresh
        else:
            keep_old = min(len(replay), int(fresh_n * 0.35))
            replay = np.concatenate([replay[-keep_old:], fresh], axis=0)

        split_a = replay[0::2]
        split_b = replay[1::2]
        kl_weight = max(0.08, 0.25 - 0.04 * (gen - 1))
        net_a, loss_a = train_psro_single_q(
            split_a, h1, h2, int(cfg["psro_epochs"]), device, seed + gen * 31, kl_weight=kl_weight
        )
        net_b, loss_b = train_psro_single_q(
            split_b, h1, h2, int(cfg["psro_epochs"]), device, seed + 700 + gen * 37, kl_weight=kl_weight
        )
        twin = {
            "version": 3,
            "inDim": 64,
            "h1Dim": h1,
            "h2Dim": h2,
            "actDim": 6,
            "netA": net_a,
            "netB": net_b,
        }
        candidates.append(twin)
        atomic_write_text(candidates_file, json.dumps(candidates))
        run_psro_eval_step(gen)

        dt = time.time() - t0
        print(
            f"[PSRO-{psro_target} Gen {gen}/{gens}] fresh={fresh_n} replay={len(replay)} "
            f"loss={0.5 * (loss_a + loss_b):.4f} elapsed={dt:.1f}s"
        )

    out_name = "neural_policy_hu.json" if psro_target == "hu" else "neural_policy.json"
    out_policy = cand_dir / out_name
    atomic_copy_json(cur_portfolio_file, out_policy)
    if not keep_data:
        for b in psro_dir.glob("psro_gen*.bin"):
            b.unlink(missing_ok=True)
        for m in psro_dir.glob("psro_gen*.bin.meta.json"):
            m.unlink(missing_ok=True)
    final_meta = json.loads(out_policy.read_text(encoding="utf-8")).get("meta", {})
    print(f"Saved final PSRO-{psro_target} portfolio -> {out_policy}: {final_meta}")
    return final_meta


def check_offline_requirement(stage_key: str, candidate_path: Path, prod_dir: Path) -> tuple[bool, str]:
    cand = json.loads(candidate_path.read_text(encoding="utf-8"))
    meta = cand.get("meta", {})
    base_path = prod_dir / candidate_path.name
    base_meta = json.loads(base_path.read_text(encoding="utf-8")).get("meta", {}) if base_path.exists() else {}

    if stage_key == "preflop":
        spots = int(meta.get("spotCount", 0))
        iters = int(meta.get("iterations", 0))
        ok = spots >= 65 and iters >= 5000 and len(cand.get("spots", {})) >= 65
        return ok, f"spotCount={spots} (>=65), iterations={iters} (>=5000)"
    if stage_key == "river":
        mae = float(meta.get("valMaePot", 1.0))
        base_mae = float(base_meta.get("valMaePot", 0.03479))
        ok = mae < base_mae and mae < 0.025
        return ok, f"valMaePot={mae:.5f} (<{base_mae:.5f} and <0.025)"
    if stage_key == "turn":
        mae = float(meta.get("valMaePot", 1.0))
        base_mae = float(base_meta.get("valMaePot", 0.15559))
        ok = mae < base_mae and mae < 0.120
        return ok, f"valMaePot={mae:.5f} (<{base_mae:.5f} and <0.120)"
    if stage_key == "range":
        ce = float(meta.get("valCrossEntropy", 99.0))
        ece = float(meta.get("valEce", 1.0))
        base_ce = float(base_meta.get("valCrossEntropy", 0.64596))
        ok = ce < base_ce and ece < 0.020
        return ok, f"valCE={ce:.5f} (<{base_ce:.5f}), valEce={ece:.5f} (<0.020)"
    if stage_key in ("psro_6max", "psro_hu"):
        psize = int(meta.get("portfolioSize", len(cand.get("policies", []))))
        ok = psize >= 1
        return ok, f"portfolioSize={psize} (>=1)"
    return False, f"unknown stage_key={stage_key}"


def evaluate_and_promote_stage(
    stage_key: str,
    artifact_name: str,
    gate_mode: str,
    repo_dir: Path,
    work_dir: Path,
    run_dir: Path,
    cand_dir: Path,
    cfg: dict[str, Any],
    run_state: dict[str, Any],
    run_state_path: Path,
    args: argparse.Namespace,
    bin_paths: list[Path] | None = None,
) -> str:
    prod_dir = repo_dir / "checkpoints"
    cand_file = cand_dir / artifact_name
    eval_dir = work_dir / f"eval_stage_{stage_key}"
    shutil.rmtree(eval_dir, ignore_errors=True)
    eval_dir.mkdir(parents=True, exist_ok=True)
    for f in prod_dir.glob("*.json"):
        shutil.copy2(f, eval_dir / f.name)
    shutil.copy2(cand_file, eval_dir / artifact_name)

    offline_ok, offline_detail = check_offline_requirement(stage_key, cand_file, prod_dir)
    stage_gates_json = eval_dir / "stage_gates.json"
    tests_ok = False
    gates_ok = False
    cand_meta = json.loads(cand_file.read_text(encoding="utf-8")).get("meta", {})

    if offline_ok:
        iso_env = {"POKER_CHECKPOINT_DIR": str(eval_dir)}
        t_res = run_cmd(["npm", "test"], cwd=repo_dir, check=False, env=iso_env)
        l_res = run_cmd(["npm", "run", "lint"], cwd=repo_dir, check=False, env=iso_env)
        b_res = run_cmd(["npm", "run", "build"], cwd=repo_dir, check=False, env=iso_env)
        tests_ok = (t_res.returncode == 0) and (l_res.returncode == 0) and (b_res.returncode == 0)

        if tests_ok:
            gate_cmd = [
                "npx",
                "tsx",
                "server/bot/colabGates.ts",
                "--candidate",
                str(eval_dir),
                "--baseline",
                str(prod_dir),
                "--mode",
                gate_mode,
                "--hu-hands",
                str(cfg["gate_hu_hands"]),
                "--arena-hands",
                str(cfg["gate_arena_hands"]),
                "--adv-hands",
                str(cfg["gate_adv_hands"]),
                "--sweep-hands",
                str(cfg["gate_sweep_hands"]),
                "--calibrate-latency",
                "--out-json",
                str(stage_gates_json),
            ]
            if stage_key == "turn" and float(cand_meta.get("valMaePot", 1.0)) < 0.070:
                gate_cmd.append("--flop-sweep")
                if args.apply_flop_winner:
                    gate_cmd.append("--apply-flop-winner")
            if args.apply_latency_winner:
                gate_cmd.append("--apply-latency-winner")
            g_res = run_cmd(gate_cmd, cwd=repo_dir, check=False, env={"POKER_CHECKPOINT_DIR": None})
            gates_ok = g_res.returncode == 0

    if args.no_promote:
        decision = "NO_PROMOTE"
        dst_dir = run_dir / "no_promote" / stage_key
        dst_dir.mkdir(parents=True, exist_ok=True)
        shutil.move(str(cand_file), str(dst_dir / artifact_name))
        if stage_gates_json.exists():
            shutil.move(str(stage_gates_json), str(dst_dir / "stage_gates.json"))
    elif offline_ok and tests_ok and gates_ok:
        decision = "PROMOTED"
        backup_dir = run_dir / "backups"
        backup_dir.mkdir(parents=True, exist_ok=True)
        prod_target = prod_dir / artifact_name
        if prod_target.exists() and not (backup_dir / artifact_name).exists():
            shutil.copy2(prod_target, backup_dir / artifact_name)
        atomic_copy_json(cand_file, prod_target)
        cand_file.unlink(missing_ok=True)
        if stage_gates_json.exists():
            promoted_dir = run_dir / "promoted" / stage_key
            promoted_dir.mkdir(parents=True, exist_ok=True)
            shutil.move(str(stage_gates_json), str(promoted_dir / "stage_gates.json"))
    else:
        decision = "REJECTED"
        dst_dir = run_dir / "rejected" / stage_key
        dst_dir.mkdir(parents=True, exist_ok=True)
        shutil.move(str(cand_file), str(dst_dir / artifact_name))
        if stage_gates_json.exists():
            shutil.move(str(stage_gates_json), str(dst_dir / "stage_gates.json"))

    if bin_paths and not args.keep_data:
        for bp in bin_paths:
            bp.unlink(missing_ok=True)
            meta_bp = bp.parent / f"{bp.name}.meta.json"
            meta_bp.unlink(missing_ok=True)

    run_state["completed_evals"][stage_key] = True
    run_state["decisions"][stage_key] = decision
    run_state["metrics"][stage_key] = {
        "offlinePassed": offline_ok,
        "offlineDetail": offline_detail,
        "testsPassed": tests_ok,
        "gatesPassed": gates_ok,
        "meta": cand_meta,
    }
    save_status(run_state_path, run_state)
    print(f"[{stage_key}] Evaluation decision: {decision} ({offline_detail} | tests={tests_ok} | gates={gates_ok})")
    return decision


def write_run_summary(run_dir: Path, run_id: str, run_state: dict[str, Any], status: str) -> None:
    summary = {
        "run_id": run_id,
        "status": status,
        "finished_at": datetime.now().isoformat(),
        "decisions": run_state.get("decisions", {}),
        "metrics": run_state.get("metrics", {}),
    }
    atomic_write_text(run_dir / "run_summary.json", json.dumps(summary, indent=2))
    lines = [
        f"# Training Run Summary: {run_id}",
        f"- Status: **{status}**",
        f"- Finished: {summary['finished_at']}",
        "",
        "## Stage Decisions",
        "| Stage | Decision | Offline | Tests | Gates | Detail |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for st, dec in summary["decisions"].items():
        m = summary["metrics"].get(st, {})
        lines.append(
            f"| {st} | {dec} | {m.get('offlinePassed')} | {m.get('testsPassed')} | {m.get('gatesPassed')} | {m.get('offlineDetail', '')} |"
        )
    atomic_write_text(run_dir / "run_summary.md", "\n".join(lines) + "\n")


def main() -> None:
    valid_stages = ["preflop", "river", "turn", "range", "psro", "gates"]
    parser = argparse.ArgumentParser(description="Poker Arena Training & Selective-Promotion Pipeline")
    parser.add_argument("--stage", default="all", choices=["all", *valid_stages])
    parser.add_argument("--stages", default=None, help="Comma-separated stages or 'all'")
    parser.add_argument("--scale", default="balanced", choices=["smoke", "balanced", "max", "overnight"])
    parser.add_argument("--repo-dir", default=".")
    parser.add_argument("--work-dir", default="./.train_work")
    parser.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 2))
    parser.add_argument("--torch-threads", type=int, default=4)
    parser.add_argument("--psro-target", default="6max", choices=["6max", "hu", "both"])
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--keep-data", action="store_true")
    parser.add_argument("--no-promote", action="store_true")
    parser.add_argument("--apply-flop-winner", action="store_true")
    parser.add_argument("--apply-latency-winner", action="store_true")
    parser.add_argument("--seed", type=int, default=202608)
    parser.add_argument("--max-runtime-min", type=float, default=150.0)
    args = parser.parse_args()

    torch.set_num_threads(max(1, args.torch_threads))
    torch.set_num_interop_threads(1)

    stage_spec = args.stages if args.stages is not None else args.stage
    if stage_spec == "all":
        stages = list(valid_stages)
    else:
        stages = [s.strip() for s in stage_spec.split(",") if s.strip()]
        invalid = [s for s in stages if s not in valid_stages]
        if not stages or invalid:
            raise ValueError(f"Invalid --stages tokens: {invalid}. Valid: {valid_stages}")

    repo_dir = Path(args.repo_dir).resolve()
    work_dir = Path(args.work_dir).resolve()
    data_dir = work_dir / "data"
    cand_dir = work_dir / "candidates"
    active_run_path = work_dir / "active_run.json"
    data_dir.mkdir(parents=True, exist_ok=True)
    cand_dir.mkdir(parents=True, exist_ok=True)

    run_id = args.run_id
    if args.resume and not run_id and active_run_path.exists():
        try:
            run_id = json.loads(active_run_path.read_text(encoding="utf-8")).get("run_id")
        except Exception:
            run_id = None
    if not run_id:
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

    run_dir = work_dir / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    run_state_path = run_dir / "run_state.json"
    baseline_snap_dir = run_dir / "baseline_snapshot"

    if args.resume and run_state_path.exists():
        run_state = load_status(run_state_path)
    else:
        run_state = {"completed_evals": {}, "decisions": {}, "metrics": {}, "psro_completed": {}}
        save_status(run_state_path, run_state)

    if not baseline_snap_dir.exists():
        baseline_snap_dir.mkdir(parents=True, exist_ok=True)
        for f in (repo_dir / "checkpoints").glob("*.json"):
            shutil.copy2(f, baseline_snap_dir / f.name)

    atomic_write_text(
        active_run_path,
        json.dumps(
            {
                "run_id": run_id,
                "status": "running",
                "scale": args.scale,
                "psro_target": args.psro_target,
                "started_at": datetime.now().isoformat(),
            },
            indent=2,
        ),
    )

    cfg = PRESETS[args.scale]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | Workers: {args.workers} | Scale: {args.scale} | RunID: {run_id} | WorkDir: {work_dir}")

    ensure_native_addon(repo_dir)
    final_status = "completed"
    pipeline_start = time.time()

    try:
        for st in stages:
            if args.resume and st not in ("psro", "gates") and run_state["completed_evals"].get(st):
                print(f"\n=== Skipping completed stage '{st}' (--resume) ===")
                continue
            check_runtime_budget(pipeline_start, args.max_runtime_min)

            if st == "preflop":
                print("\n=== Stage 1: PreflopTable DCFR+ ===")
                out_pf = cand_dir / "preflop_mccfr.json"
                run_cmd(
                    [
                        "npx",
                        "tsx",
                        "server/bot/colabDataGen.ts",
                        "--task",
                        "preflop",
                        "--iters",
                        str(cfg["preflop_iters"]),
                        "--rollouts",
                        str(cfg["preflop_rollouts"]),
                        "--seed",
                        str(args.seed),
                        "--out",
                        str(out_pf),
                    ],
                    cwd=repo_dir,
                )
                evaluate_and_promote_stage(
                    "preflop", "preflop_mccfr.json", "artifact",
                    repo_dir, work_dir, run_dir, cand_dir, cfg, run_state, run_state_path, args,
                )

            elif st == "river":
                print("\n=== Stage 2: RiverValueNet (16->48->24->1) ===")
                bin_path = data_dir / "river_data.bin"
                if not (args.resume and bin_path.exists() and (data_dir / "river_data.bin.meta.json").exists()):
                    run_cmd(
                        [
                            "npx",
                            "tsx",
                            "server/bot/colabDataGen.ts",
                            "--task",
                            "river",
                            "--subgames",
                            str(cfg["river_subgames"]),
                            "--iters",
                            str(cfg["river_iters"]),
                            "--workers",
                            str(args.workers),
                            "--seed",
                            str(args.seed + 11),
                            "--out",
                            str(bin_path),
                        ],
                        cwd=repo_dir,
                    )
                train_value_net(
                    bin_path,
                    cand_dir / "river_value_net.json",
                    int(cfg["river_subgames"]),
                    48,
                    24,
                    int(cfg["river_epochs"]),
                    device,
                    seed=args.seed + 101,
                )
                evaluate_and_promote_stage(
                    "river", "river_value_net.json", "artifact",
                    repo_dir, work_dir, run_dir, cand_dir, cfg, run_state, run_state_path, args,
                    bin_paths=[bin_path],
                )

            elif st == "turn":
                print("\n=== Stage 3: TurnValueNet (16->48->24->1) ===")
                river_ckpt = repo_dir / "checkpoints" / "river_value_net.json"
                bin_path = data_dir / "turn_data.bin"
                if not (args.resume and bin_path.exists() and (data_dir / "turn_data.bin.meta.json").exists()):
                    run_cmd(
                        [
                            "npx",
                            "tsx",
                            "server/bot/colabDataGen.ts",
                            "--task",
                            "turn",
                            "--subgames",
                            str(cfg["turn_subgames"]),
                            "--iters",
                            str(cfg["turn_iters"]),
                            "--river-net",
                            str(river_ckpt),
                            "--workers",
                            str(args.workers),
                            "--seed",
                            str(args.seed + 22),
                            "--out",
                            str(bin_path),
                        ],
                        cwd=repo_dir,
                    )
                train_value_net(
                    bin_path,
                    cand_dir / "turn_value_net.json",
                    int(cfg["turn_subgames"]),
                    48,
                    24,
                    int(cfg["turn_epochs"]),
                    device,
                    seed=args.seed + 202,
                )
                evaluate_and_promote_stage(
                    "turn", "turn_value_net.json", "artifact",
                    repo_dir, work_dir, run_dir, cand_dir, cfg, run_state, run_state_path, args,
                    bin_paths=[bin_path],
                )

            elif st == "range":
                print("\n=== Stage 4: ActionLikelihoodNet (RangeModel + Temperature Calibration) ===")
                bin_path = data_dir / "range_data.bin"
                policy_ckpt = repo_dir / "checkpoints" / "neural_policy.json"
                if not (args.resume and bin_path.exists() and (data_dir / "range_data.bin.meta.json").exists()):
                    run_cmd(
                        [
                            "npx",
                            "tsx",
                            "server/bot/colabDataGen.ts",
                            "--task",
                            "range",
                            "--samples",
                            str(cfg["range_samples"]),
                            "--policy",
                            str(policy_ckpt),
                            "--workers",
                            str(args.workers),
                            "--seed",
                            str(args.seed + 33),
                            "--out",
                            str(bin_path),
                        ],
                        cwd=repo_dir,
                    )
                train_range_model(
                    bin_path,
                    cand_dir / "range_model.json",
                    64,
                    32,
                    int(cfg["range_epochs"]),
                    device,
                    seed=args.seed + 303,
                )
                evaluate_and_promote_stage(
                    "range", "range_model.json", "artifact",
                    repo_dir, work_dir, run_dir, cand_dir, cfg, run_state, run_state_path, args,
                    bin_paths=[bin_path],
                )

            elif st == "psro":
                targets = ["6max", "hu"] if args.psro_target == "both" else [args.psro_target]
                for pt in targets:
                    stage_key = f"psro_{pt}"
                    if args.resume and run_state["completed_evals"].get(stage_key):
                        print(f"\n=== Skipping completed stage '{stage_key}' (--resume) ===")
                        continue
                    print(f"\n=== Stage 5 ({pt}): PSRO Twin-Q Portfolio ===")
                    run_psro_pipeline(
                        repo_dir,
                        run_dir,
                        cand_dir,
                        cfg,
                        args.workers,
                        device,
                        args.seed + (44 if pt == "6max" else 144),
                        psro_target=pt,
                        resume=args.resume,
                        keep_data=args.keep_data,
                        start_time=pipeline_start,
                        max_runtime_min=args.max_runtime_min,
                    )
                    artifact_name = "neural_policy_hu.json" if pt == "hu" else "neural_policy.json"
                    evaluate_and_promote_stage(
                        stage_key, artifact_name, pt,
                        repo_dir, work_dir, run_dir, cand_dir, cfg, run_state, run_state_path, args,
                    )

            elif st == "gates":
                print("\n=== Stage 6: Read-Only Verification Gates ===")
                gate_modes = ["6max", "hu"] if args.psro_target == "both" else [args.psro_target]
                base_dir = baseline_snap_dir if baseline_snap_dir.exists() else (repo_dir / "checkpoints")
                for gm in gate_modes:
                    final_gate_cmd = [
                        "npx",
                        "tsx",
                        "server/bot/colabGates.ts",
                        "--candidate",
                        str(repo_dir / "checkpoints"),
                        "--baseline",
                        str(base_dir),
                        "--mode",
                        gm,
                        "--hu-hands",
                        str(cfg["gate_hu_hands"]),
                        "--arena-hands",
                        str(cfg["gate_arena_hands"]),
                        "--adv-hands",
                        str(cfg["gate_adv_hands"]),
                        "--sweep-hands",
                        str(cfg["gate_sweep_hands"]),
                        "--calibrate-latency",
                        "--out-json",
                        str(run_dir / f"final_gates_{gm}.json"),
                    ]
                    if args.apply_latency_winner:
                        final_gate_cmd.append("--apply-latency-winner")
                    g_res = run_cmd(
                        final_gate_cmd,
                        cwd=repo_dir,
                        check=False,
                        env={"POKER_CHECKPOINT_DIR": None},
                    )
                    run_state["decisions"][f"gates_{gm}"] = "PASS" if g_res.returncode == 0 else "FAIL"
                    save_status(run_state_path, run_state)
    except RuntimeBudgetExceeded as exc:
        print(f"\n[Budget Stop] {exc}. Saving state for --resume and exiting 0.")
        final_status = "budget_stopped"
    except Exception:
        final_status = "failed"
        raise
    finally:
        write_run_summary(run_dir, run_id, run_state, final_status)
        atomic_write_text(
            active_run_path,
            json.dumps(
                {
                    "run_id": run_id,
                    "status": final_status,
                    "scale": args.scale,
                    "psro_target": args.psro_target,
                    "finished_at": datetime.now().isoformat(),
                },
                indent=2,
            ),
        )


if __name__ == "__main__":
    main()
