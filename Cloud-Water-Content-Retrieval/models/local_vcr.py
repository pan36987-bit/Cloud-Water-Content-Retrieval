"""Optional CNN residual model; import only when PyTorch is installed."""

import os

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .local_settings import (
    SEED,
    VCR_BATCH,
    VCR_CHANNELS,
    VCR_DROPOUT,
    VCR_EPOCHS,
    VCR_GRAD_CLIP,
    VCR_HUBER_BETA,
    VCR_LR,
    VCR_SMOOTH_LAMBDA,
)

DEVICE = "cpu"

# Source: original ggggg.py:1072-1082


def build_profile_index(df):
    keys = df["datetime"].astype(str).values
    h = df["Height_km"].to_numpy(np.float64)
    prof = {}
    for i, k in enumerate(keys):
        prof.setdefault(k, []).append(i)
    for k in list(prof.keys()):
        ids = np.asarray(prof[k], dtype=int)
        order = np.argsort(h[ids])
        prof[k] = ids[order]
    return prof


# Source: original ggggg.py:1084-1099


class ProfileSeqDataset(Dataset):
    def __init__(self, profiles, X_seq_all, y_log_all, idx_mask_set):
        self.profiles = profiles
        self.X_all = X_seq_all
        self.y_all = y_log_all
        self.idx_mask_set = idx_mask_set

    def __len__(self):
        return len(self.profiles)

    def __getitem__(self, i):
        ids = self.profiles[i]
        m = np.array(
            [1.0 if int(r) in self.idx_mask_set else 0.0 for r in ids], dtype=np.float32
        )
        x = self.X_all[ids].astype(np.float32)
        y = self.y_all[ids].astype(np.float32)
        return x, y, m


# Source: original ggggg.py:1101-1115


def collate_pad(batch):
    lens = [b[0].shape[0] for b in batch]
    maxL = max(lens)
    D = batch[0][0].shape[1]
    B = len(batch)

    Xp = np.zeros((B, maxL, D), dtype=np.float32)
    Yp = np.zeros((B, maxL), dtype=np.float32)
    Mp = np.zeros((B, maxL), dtype=np.float32)
    for i, (x, y, m) in enumerate(batch):
        L = x.shape[0]
        Xp[i, :L, :] = x
        Yp[i, :L] = y
        Mp[i, :L] = m
    return (
        torch.from_numpy(Xp),
        torch.from_numpy(Yp),
        torch.from_numpy(Mp),
        torch.tensor(lens, dtype=torch.long),
    )


# Source: original ggggg.py:1117-1131


class DepthwiseSeparableConv1D(nn.Module):
    def __init__(self, cin, cout, k=5, dropout=0.1):
        super().__init__()
        pad = k // 2
        self.dw = nn.Conv1d(cin, cin, kernel_size=k, padding=pad, groups=cin)
        self.pw = nn.Conv1d(cin, cout, kernel_size=1)
        self.act = nn.GELU()
        self.dp = nn.Dropout(dropout)

    def forward(self, x):
        x = self.dw(x)
        x = self.pw(x)
        x = self.act(x)
        x = self.dp(x)
        return x


# Source: original ggggg.py:1133-1152


class VCRNet(nn.Module):
    def __init__(self, in_dim, ch=64, dropout=0.1):
        super().__init__()
        self.proj = nn.Conv1d(in_dim, ch, kernel_size=1)
        self.block1 = DepthwiseSeparableConv1D(ch, ch, k=5, dropout=dropout)
        self.block2 = DepthwiseSeparableConv1D(ch, ch, k=7, dropout=dropout)
        self.head = nn.Sequential(
            nn.Conv1d(ch, ch, kernel_size=1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(ch, 1, kernel_size=1),
        )

    def forward(self, x, lengths):
        x = x.transpose(1, 2)  # [B,D,L]
        x = self.proj(x)
        x = self.block1(x)
        x = self.block2(x)
        y = self.head(x).squeeze(1)  # [B,L]
        return y


# Source: original ggggg.py:1154-1159


def masked_smoothl1(pred, target, mask, beta=0.03):
    diff = pred - target
    absd = diff.abs()
    loss = torch.where(absd < beta, 0.5 * diff * diff / beta, absd - 0.5 * beta)
    loss = loss * mask
    return loss.sum() / (mask.sum() + 1e-6)


# Source: original ggggg.py:1161-1164


def smoothness_penalty(pred, mask):
    dp = pred[:, 1:] - pred[:, :-1]
    m = mask[:, 1:] * mask[:, :-1]
    return (dp.abs() * m).sum() / (m.sum() + 1e-6)


# Source: original ggggg.py:1166-1236


def train_vcr(df, X_seq, y_log, train_idx, model_dir):
    if torch is None:
        print("[VCR] torch not installed -> skip.")
        return None

    prof = build_profile_index(df)
    train_set = set(map(int, train_idx.tolist()))
    train_profiles = [ids for ids in prof.values() if int(ids[0]) in train_set]

    rng = np.random.RandomState(SEED)
    rng.shuffle(train_profiles)
    n_val = max(1, int(0.12 * len(train_profiles)))
    val_profiles = train_profiles[:n_val]
    tr_profiles = train_profiles[n_val:]

    ds_tr = ProfileSeqDataset(tr_profiles, X_seq, y_log, idx_mask_set=train_set)
    ds_va = ProfileSeqDataset(val_profiles, X_seq, y_log, idx_mask_set=train_set)
    dl_tr = DataLoader(
        ds_tr, batch_size=VCR_BATCH, shuffle=True, collate_fn=collate_pad
    )
    dl_va = DataLoader(
        ds_va, batch_size=VCR_BATCH, shuffle=False, collate_fn=collate_pad
    )

    model = VCRNet(in_dim=X_seq.shape[1], ch=VCR_CHANNELS, dropout=VCR_DROPOUT).to(
        DEVICE
    )
    opt = torch.optim.AdamW(model.parameters(), lr=VCR_LR, weight_decay=1e-4)

    best = 1e18
    best_path = os.path.join(model_dir, "vcr_best.pt")

    for ep in range(1, VCR_EPOCHS + 1):
        model.train()
        tr_losses = []
        for Xb, Yb, Mb, lengths in dl_tr:
            Xb = Xb.to(DEVICE)
            Yb = Yb.to(DEVICE)
            Mb = Mb.to(DEVICE)
            lengths = lengths.to(DEVICE)
            pred_res = model(Xb, lengths)
            base_pred = Xb[:, :, 0]
            tgt_res = Yb - base_pred
            loss_main = masked_smoothl1(pred_res, tgt_res, Mb, beta=VCR_HUBER_BETA)
            loss_s = smoothness_penalty(pred_res, Mb)
            loss = loss_main + VCR_SMOOTH_LAMBDA * loss_s

            opt.zero_grad()
            loss.backward()
            if VCR_GRAD_CLIP and VCR_GRAD_CLIP > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), VCR_GRAD_CLIP)
            opt.step()
            tr_losses.append(loss.item())

        model.eval()
        va_losses = []
        with torch.no_grad():
            for Xb, Yb, Mb, lengths in dl_va:
                Xb = Xb.to(DEVICE)
                Yb = Yb.to(DEVICE)
                Mb = Mb.to(DEVICE)
                lengths = lengths.to(DEVICE)
                pred_res = model(Xb, lengths)
                base_pred = Xb[:, :, 0]
                tgt_res = Yb - base_pred
                loss_main = masked_smoothl1(pred_res, tgt_res, Mb, beta=VCR_HUBER_BETA)
                loss_s = smoothness_penalty(pred_res, Mb)
                loss = loss_main + VCR_SMOOTH_LAMBDA * loss_s
                va_losses.append(loss.item())

        tr_m = float(np.mean(tr_losses)) if tr_losses else 0.0
        va_m = float(np.mean(va_losses)) if va_losses else 0.0
        print(f"[VCR] Epoch {ep:02d}/{VCR_EPOCHS} | train={tr_m:.5f} | val={va_m:.5f}")

        if va_m < best:
            best = va_m
            torch.save({"state_dict": model.state_dict()}, best_path)

    ckpt = torch.load(best_path, map_location="cpu")
    model.load_state_dict(ckpt["state_dict"])
    model.to(DEVICE).eval()
    print(f"[VCR] best val={best:.5f} saved -> {best_path}")
    return model


# Source: original ggggg.py:1238-1259


def predict_vcr(df, model, X_seq, base_pred_log_all, subset_idx):
    if model is None:
        return None
    prof = build_profile_index(df)
    subset = set(map(int, subset_idx.tolist()))
    out = base_pred_log_all.copy()

    for ids in prof.values():
        ids = np.asarray(ids, dtype=int)
        hit = [i for i in ids if int(i) in subset]
        if not hit:
            continue
        x = X_seq[ids].astype(np.float32)
        Xb = torch.from_numpy(x[None, :, :]).to(DEVICE)
        lengths = torch.tensor([x.shape[0]], dtype=torch.long).to(DEVICE)
        with torch.no_grad():
            res = model(Xb, lengths).detach().cpu().numpy()[0]
        pred_log = base_pred_log_all[ids] + res.astype(np.float64)
        for j, rid in enumerate(ids):
            if int(rid) in subset:
                out[rid] = float(pred_log[j])
    return out
