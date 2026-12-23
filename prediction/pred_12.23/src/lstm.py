"""LSTM 残差模型：序列数据集 + 训练循环。"""
from __future__ import annotations

import copy
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from . import config
from .metrics import within_segment


class SeqDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray, base: np.ndarray,
                 ends: np.ndarray, seq_len: int, residual: bool = True,
                 y_mu: float = 0.0, y_sd: float = 1.0,
                 clip_sigma: float = 5.0):
        self.X = torch.from_numpy(X.astype(np.float32))
        self.y = y.astype(np.float32)
        self.base = base.astype(np.float32)
        self.ends = ends.astype(np.int64)
        self.K = int(seq_len)
        self.residual = residual
        self.y_mu, self.y_sd = float(y_mu), float(y_sd)
        self.clip_sigma = float(clip_sigma)

    def __len__(self):
        return len(self.ends)

    def __getitem__(self, i):
        e = int(self.ends[i])
        seq = self.X[e - self.K + 1:e + 1]
        target = self.y[e] - (self.base[e] if self.residual else 0.0)
        target = (target - self.y_mu) / self.y_sd
        target = float(np.clip(target, -self.clip_sigma, self.clip_sigma))
        return seq, torch.tensor(target, dtype=torch.float32), torch.tensor(e)


class LSTMRegressor(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 128, layers: int = 2,
                 dropout: float = 0.3):
        super().__init__()
        self.lstm = nn.LSTM(in_dim, hidden, num_layers=layers,
                            batch_first=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.norm = nn.LayerNorm(hidden)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        h = out[:, -1]
        return self.head(self.drop(self.norm(h))).squeeze(-1)


def _predict(model, ds, batch_size=2048, device="cuda"):
    model.eval()
    preds = np.zeros(len(ds), dtype=np.float64)
    idxs = np.zeros(len(ds), dtype=np.int64)
    with torch.no_grad():
        for b, (seq, _, e) in enumerate(
                DataLoader(ds, batch_size=batch_size, shuffle=False)):
            seq = seq.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", enabled=(device == "cuda")):
                p = model(seq).float().cpu().numpy()
            sl = slice(b * batch_size, b * batch_size + len(p))
            preds[sl] = p
            idxs[sl] = e.numpy()
    return preds, idxs


def evaluate(model, ds, y_all, base_all, seg_all, device="cuda"):
    preds, idx = _predict(model, ds, device=device)
    target = y_all[idx]
    pred = preds * ds.y_sd + ds.y_mu + (
        base_all[idx] if ds.residual else 0.0)
    micro, macro = within_segment(target, pred, seg_all[idx])
    return {"seg_micro_r2": micro, "seg_macro_r2": macro}, pred, idx


def _dataset_loss(model, ds, crit, device="cuda", batch_size=2048):
    model.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for seq, tgt, _ in DataLoader(ds, batch_size=batch_size, shuffle=False):
            seq, tgt = seq.to(device), tgt.to(device)
            with torch.autocast(device_type="cuda", enabled=(device == "cuda")):
                loss = crit(model(seq), tgt)
            tot += float(loss.detach()) * len(tgt)
            n += len(tgt)
    return tot / max(n, 1)


def train_model(train_ds, val_ds, y_all, base_all, seg_all, params,
                epochs: int = 60, patience: int = 10, device: str | None = None,
                verbose: bool = False, train_eval_pack=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = LSTMRegressor(train_ds.X.shape[1], params["hidden"],
                          params["layers"], params["dropout"]).to(device)
    crit = nn.MSELoss() if params.get("loss", "mse") == "mse" else nn.HuberLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=params["lr"],
                            weight_decay=params["weight_decay"])
    sched = torch.optim.lr_scheduler.ExponentialLR(
        opt, gamma=float(params.get("lr_gamma", config.LR_GAMMA)))
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))
    loader = DataLoader(train_ds, batch_size=params["batch_size"],
                        shuffle=True, num_workers=0, drop_last=True)

    best, best_state, wait = -1e18, None, 0
    hist = []
    for ep in range(epochs):
        model.train()
        t0 = time.time()
        tot_loss, n_seen = 0.0, 0
        for seq, tgt, _ in loader:
            seq = seq.to(device, non_blocking=True)
            tgt = tgt.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=(device == "cuda")):
                loss = crit(model(seq), tgt)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_CLIP)
            scaler.step(opt)
            scaler.update()
            tot_loss += float(loss.detach()) * len(tgt)
            n_seen += len(tgt)
        sched.step()

        metrics, _, _ = evaluate(model, val_ds, y_all, base_all, seg_all, device)
        val_loss = _dataset_loss(model, val_ds, crit, device)
        rec = {
            "epoch": ep,
            "train_loss": tot_loss / max(n_seen, 1),
            "val_loss": val_loss,
            "val_seg_r2": metrics["seg_micro_r2"],
            "val_macro_r2": metrics["seg_macro_r2"],
            "lr": opt.param_groups[0]["lr"],
            "seconds": round(time.time() - t0, 1),
        }
        if train_eval_pack is not None:
            tr_ds, tr_y, tr_base, tr_seg = train_eval_pack
            tr_m, _, _ = evaluate(model, tr_ds, tr_y, tr_base, tr_seg, device)
            rec["train_seg_r2"] = tr_m["seg_micro_r2"]
        hist.append(rec)
        if verbose:
            print(f"ep {ep:02d} loss={rec['train_loss']:.5f} "
                  f"val_seg_r2={rec['val_seg_r2']:.4f} "
                  f"lr={rec['lr']:.2e} ({rec['seconds']}s)", flush=True)

        score = rec["val_seg_r2"]
        key = score if np.isfinite(score) else -val_loss
        if key > best:
            best, best_state, wait = key, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, float(best), hist
