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
}


def run_cmd(cmd: list[str], cwd: Path, check: bool = True) -> subprocess.CompletedProcess:
    print(f"\n$ {' '.join(cmd)}")
    return subprocess.run(cmd, cwd=str(cwd), check=check)


def round_list(arr: np.ndarray, decimals: int = 5) -> list[float]:
    return [round(float(v), decimals) for v in arr.reshape(-1)]


def load_status(status_path: Path) -> dict[str, Any]:
    if status_path.exists():
        return json.loads(status_path.read_text(encoding="utf-8"))
    return {"completed": {}, "metrics": {}}


def save_status(status_path: Path, status: dict[str, Any]) -> None:
    status_path.parent.mkdir(parents=True, exist_ok=True)
    status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")


def ensure_native_addon(repo_dir: Path) -> None:
    addon_out = repo_dir / "server" / "bot" / "native" / "dcfr_addon.node"
    addon_src = repo_dir / "server" / "bot" / "native" / "dcfr_addon.cc"
    if sys.platform != "linux":
        print("Non-Linux OS detected; keeping existing dcfr_addon.node")
        return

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
            str(addon_out),
        ],
        cwd=repo_dir,
    )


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
    raw = np.fromfile(bin_path, dtype=np.float32)
    cols = 18
    n = raw.size // cols
    arr = raw[: n * cols].reshape(n, cols)

    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    val_n = max(1, int(n * 0.1))
    val_idx = perm[:val_n]
    tr_idx = perm[val_n:]

    x_tr = torch.from_numpy(arr[tr_idx, :16].copy())
    y_tr = torch.from_numpy(arr[tr_idx, 16].copy())
    w_tr = torch.from_numpy(arr[tr_idx, 17].copy())

    x_val = torch.from_numpy(arr[val_idx, :16].copy()).to(device)
    y_val = torch.from_numpy(arr[val_idx, 16].copy()).to(device)
    w_val = torch.from_numpy(arr[val_idx, 17].copy()).to(device)

    loader = DataLoader(TensorDataset(x_tr, y_tr, w_tr), batch_size=batch_size, shuffle=True)

    torch.manual_seed(seed)
    model = ValueMLP(16, h1, h2).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.08)

    base_mae = float((w_val * torch.abs(y_val)).sum() / torch.clamp(w_val.sum(), min=1e-6))
    best_mae = float("inf")
    best_state: dict[str, torch.Tensor] | None = None

    for ep in range(1, epochs + 1):
        model.train()
        for xb, yb, wb in loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            wb = wb.to(device, non_blocking=True)
            pred = model(xb)
            loss_vec = F.smooth_l1_loss(pred, yb, beta=0.18, reduction="none")
            loss = (loss_vec * wb).sum() / torch.clamp(wb.sum(), min=1e-6)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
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
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload), encoding="utf-8")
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
    raw = np.fromfile(bin_path, dtype=np.float32)
    cols = 19
    n = raw.size // cols
    arr = raw[: n * cols].reshape(n, cols)

    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    val_n = max(1, int(n * 0.1))
    val_idx = perm[:val_n]
    tr_idx = perm[val_n:]

    x_tr = torch.from_numpy(arr[tr_idx, :18].copy())
    y_tr = torch.from_numpy(arr[tr_idx, 18].astype(np.int64))
    x_val = torch.from_numpy(arr[val_idx, :18].copy()).to(device)
    y_val = torch.from_numpy(arr[val_idx, 18].astype(np.int64)).to(device)

    counts = np.bincount(y_tr.numpy(), minlength=5).astype(np.float64)
    inv_sqrt = np.sqrt(counts.sum() / np.maximum(1.0, counts))
    inv_sqrt = np.clip(inv_sqrt / inv_sqrt.mean(), 0.5, 2.5)
    cls_weights = torch.tensor(inv_sqrt, dtype=torch.float32, device=device)

    loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=batch_size, shuffle=True)

    torch.manual_seed(seed)
    model = RangeMLP(18, h1, h2, 5).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.08)

    best_ce = float("inf")
    best_state: dict[str, torch.Tensor] | None = None

    for ep in range(1, epochs + 1):
        model.train()
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            logits = model(xb)
            loss = F.cross_entropy(logits, yb, weight=cls_weights, label_smoothing=0.015)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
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
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload), encoding="utf-8")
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


def run_psro_pipeline(
    repo_dir: Path,
    work_dir: Path,
    cand_dir: Path,
    cfg: dict[str, Any],
    workers: int,
    device: torch.device,
    seed: int,
    resume: bool = False,
) -> dict[str, Any]:
    psro_dir = work_dir / "psro"
    psro_dir.mkdir(parents=True, exist_ok=True)
    candidates_file = psro_dir / "candidates.json"
    oracles_file = psro_dir / "oracles.json"
    cur_portfolio_file = psro_dir / "current_portfolio.json"
    preflop_path = cand_dir / "preflop_mccfr.json"
    if not preflop_path.exists():
        preflop_path = repo_dir / "checkpoints" / "preflop_mccfr.json"

    candidates: list[dict[str, Any]] = []
    oracles: list[dict[str, Any]] = []
    replay: np.ndarray | None = None
    total_states = 0
    gens = int(cfg["psro_gens"])
    h1, h2 = 128, 64
    cols = 84

    start_gen = 1
    if resume and candidates_file.exists():
        candidates = json.loads(candidates_file.read_text(encoding="utf-8"))
        if oracles_file.exists():
            oracles = json.loads(oracles_file.read_text(encoding="utf-8"))
        for g in range(1, len(candidates) + 1):
            g_bin = psro_dir / f"psro_gen{g}.bin"
            if g_bin.exists():
                raw = np.fromfile(g_bin, dtype=np.float32)
                fn = raw.size // cols
                fr = raw[: fn * cols].reshape(fn, cols)
                total_states += fn
                replay = fr if replay is None else np.concatenate([replay[-min(len(replay), int(fn * 0.35)):], fr], axis=0)
        start_gen = len(candidates) + 1
        print(f"Resuming PSRO from generation {start_gen}/{gens} (loaded {len(candidates)} candidates)")

    for gen in range(start_gen, gens + 1):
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
            oracles_file.write_text(json.dumps(oracles), encoding="utf-8")

        gen_bin = psro_dir / f"psro_gen{gen}.bin"
        if not (resume and gen_bin.exists() and (psro_dir / f"psro_gen{gen}.bin.meta.json").exists()):
            collect_cmd = [
                "npx",
                "tsx",
                "server/bot/colabDataGen.ts",
                "--task",
                "psro-collect",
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

        raw = np.fromfile(gen_bin, dtype=np.float32)
        fresh_n = raw.size // cols
        fresh = raw[: fresh_n * cols].reshape(fresh_n, cols)
        total_states += fresh_n

        if replay is None:
            replay = fresh
        else:
            keep_old = min(len(replay), int(fresh_n * 0.35))
            replay = np.concatenate([replay[-keep_old:], fresh], axis=0)

        split_a = replay[0::2]
        split_b = replay[1::2]
        net_a, loss_a = train_psro_single_q(
            split_a, h1, h2, int(cfg["psro_epochs"]), device, seed + gen * 31
        )
        net_b, loss_b = train_psro_single_q(
            split_b, h1, h2, int(cfg["psro_epochs"]), device, seed + 700 + gen * 37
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
        candidates_file.write_text(json.dumps(candidates), encoding="utf-8")

        eval_cmd = [
            "npx",
            "tsx",
            "server/bot/colabDataGen.ts",
            "--task",
            "psro-eval",
            "--candidates",
            str(candidates_file),
            "--hands",
            str(cfg["psro_eval_hands"]),
            "--states",
            str(total_states),
            "--seed",
            str(seed + gen * 13),
            "--out",
            str(cur_portfolio_file),
        ]
        if oracles_file.exists():
            eval_cmd += ["--oracles", str(oracles_file)]
        run_cmd(eval_cmd, cwd=repo_dir)

        dt = time.time() - t0
        print(
            f"[PSRO Gen {gen}/{gens}] fresh={fresh_n} replay={len(replay)} "
            f"loss={0.5 * (loss_a + loss_b):.4f} elapsed={dt:.1f}s"
        )

    out_policy = cand_dir / "neural_policy.json"
    shutil.copy2(cur_portfolio_file, out_policy)
    final_meta = json.loads(out_policy.read_text(encoding="utf-8")).get("meta", {})
    print(f"Saved final PSRO portfolio -> {out_policy}: {final_meta}")
    return final_meta


def backup_and_stage_checkpoints(repo_dir: Path, backup_dir: Path, cand_dir: Path) -> None:
    prod_dir = repo_dir / "checkpoints"
    backup_dir.mkdir(parents=True, exist_ok=True)
    for f in prod_dir.glob("*.json"):
        dst = backup_dir / f.name
        if not dst.exists():
            shutil.copy2(f, dst)
    for f in cand_dir.glob("*.json"):
        shutil.copy2(f, prod_dir / f.name)


def restore_checkpoints(repo_dir: Path, backup_dir: Path) -> None:
    prod_dir = repo_dir / "checkpoints"
    for f in backup_dir.glob("*.json"):
        shutil.copy2(f, prod_dir / f.name)


def main() -> None:
    parser = argparse.ArgumentParser(description="Poker Arena Google Colab GPU Training Pipeline")
    parser.add_argument(
        "--stage",
        default="all",
        choices=["all", "preflop", "river", "turn", "range", "psro", "gates"],
    )
    parser.add_argument("--scale", default="balanced", choices=["smoke", "balanced", "max"])
    parser.add_argument("--repo-dir", default=".")
    parser.add_argument("--work-dir", default="./colab_work")
    parser.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 2))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--apply-flop-winner", action="store_true")
    parser.add_argument("--seed", type=int, default=202608)
    args = parser.parse_args()

    repo_dir = Path(args.repo_dir).resolve()
    work_dir = Path(args.work_dir).resolve()
    data_dir = work_dir / "data"
    cand_dir = work_dir / "candidates"
    backup_dir = work_dir / "checkpoints_backup"
    status_path = work_dir / "stage_status.json"
    data_dir.mkdir(parents=True, exist_ok=True)
    cand_dir.mkdir(parents=True, exist_ok=True)

    cfg = PRESETS[args.scale]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | Workers: {args.workers} | Scale: {args.scale} | WorkDir: {work_dir}")

    ensure_native_addon(repo_dir)
    status = load_status(status_path)
    stages = (
        ["preflop", "river", "turn", "range", "psro", "gates"]
        if args.stage == "all"
        else [args.stage]
    )

    for st in stages:
        if args.resume and st != "gates" and status["completed"].get(st):
            print(f"\n=== Skipping completed stage '{st}' (--resume) ===")
            continue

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
            status["completed"]["preflop"] = True
            save_status(status_path, status)

        elif st == "river":
            print("\n=== Stage 2: RiverValueNet (C++ DCFR + PyTorch GPU) ===")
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
            metrics = train_value_net(
                bin_path,
                cand_dir / "river_value_net.json",
                int(cfg["river_subgames"]),
                64,
                32,
                int(cfg["river_epochs"]),
                device,
                seed=args.seed + 101,
            )
            status["metrics"]["river"] = metrics
            status["completed"]["river"] = True
            save_status(status_path, status)

        elif st == "turn":
            print("\n=== Stage 3: TurnValueNet (Recursive C++ Turn DCFR + PyTorch GPU) ===")
            river_ckpt = cand_dir / "river_value_net.json"
            if not river_ckpt.exists():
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
            metrics = train_value_net(
                bin_path,
                cand_dir / "turn_value_net.json",
                int(cfg["turn_subgames"]),
                64,
                32,
                int(cfg["turn_epochs"]),
                device,
                seed=args.seed + 202,
            )
            status["metrics"]["turn"] = metrics
            status["completed"]["turn"] = True
            save_status(status_path, status)

        elif st == "range":
            print("\n=== Stage 4: ActionLikelihoodNet (RangeModel + Temperature Calibration) ===")
            bin_path = data_dir / "range_data.bin"
            policy_ckpt = cand_dir / "neural_policy.json"
            if not policy_ckpt.exists():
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
            metrics = train_range_model(
                bin_path,
                cand_dir / "range_model.json",
                64,
                32,
                int(cfg["range_epochs"]),
                device,
                seed=args.seed + 303,
            )
            status["metrics"]["range"] = metrics
            status["completed"]["range"] = True
            save_status(status_path, status)

        elif st == "psro":
            print("\n=== Stage 5: PSRO Twin-Q Portfolio (64 -> 128 -> 64 -> 6) ===")
            meta = run_psro_pipeline(
                repo_dir, work_dir, cand_dir, cfg, args.workers, device, args.seed + 44, resume=args.resume
            )
            status["metrics"]["psro"] = meta
            status["completed"]["psro"] = True
            save_status(status_path, status)

        elif st == "gates":
            print("\n=== Stage 6: Mandatory Verification & Promotion Gates ===")
            backup_and_stage_checkpoints(repo_dir, backup_dir, cand_dir)
            try:
                run_cmd(["npm", "test"], cwd=repo_dir)
                run_cmd(["npm", "run", "lint"], cwd=repo_dir)
                run_cmd(["npm", "run", "build"], cwd=repo_dir)

                turn_mae = status.get("metrics", {}).get("turn", {}).get("valMaePot", 1.0)
                gate_cmd = [
                    "npx",
                    "tsx",
                    "server/bot/colabGates.ts",
                    "--candidate",
                    str(repo_dir / "checkpoints"),
                    "--baseline",
                    str(backup_dir),
                    "--hu-hands",
                    str(cfg["gate_hu_hands"]),
                    "--arena-hands",
                    str(cfg["gate_arena_hands"]),
                    "--adv-hands",
                    str(cfg["gate_adv_hands"]),
                    "--sweep-hands",
                    str(cfg["gate_sweep_hands"]),
                    "--out-json",
                    str(work_dir / "gates_report.json"),
                ]
                if turn_mae < 0.070:
                    print(f"TurnValueNet val MAE {turn_mae:.5f} < 0.070: enabling Flop blend sweep!")
                    gate_cmd.append("--flop-sweep")
                    if args.apply_flop_winner:
                        gate_cmd.append("--apply-flop-winner")
                run_cmd(gate_cmd, cwd=repo_dir)

                status["completed"]["gates"] = True
                save_status(status_path, status)
                print("\nALL PROMOTION GATES PASSED! Updated checkpoints are in checkpoints/.")
            except Exception:
                print("\nGate failed — restoring baseline checkpoints from backup!")
                restore_checkpoints(repo_dir, backup_dir)
                raise


if __name__ == "__main__":
    main()
